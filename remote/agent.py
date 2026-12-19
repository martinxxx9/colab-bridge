"""Agente remoto de Colab Bridge (multimotor). Se ejecuta en el kernel de Colab con:

    colab exec -s SESION --timeout 0 -f <archivo>

El orquestador local antepone una linea `PARAMS = json.loads(...)`. Acciones:
bootstrap, cloudflared, status, logs y stop.

Solo usa la biblioteca estandar; instala `huggingface_hub[hf_xet]` si falta.
Los motores Safetensors (vLLM / fork Mistral) se instalan solo en esta VM y
solo cuando el modelo elegido los necesita. Nunca trust_remote_code.
"""

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

WORK = Path("/content/colab-t3")
MODELS = Path("/content/models")
DOWNLOADS = WORK / "downloads"
STATE_PATH = WORK / "server.json"
SERVER_LOG = WORK / "llama-server.log"
TUNNEL_STATE = WORK / "tunnel.json"
TUNNEL_LOG = WORK / "cloudflared.log"
CLOUDFLARED_BIN = WORK / "cloudflared"
RESULT_PREFIX = "COLAT3_RESULT="
HF_STALL_TIMEOUT = 300.0
HF_DOWNLOAD_DEADLINE = 6 * 3600.0
REUSE_READY_TIMEOUT = 30
LOG_MAX_BYTES = 8 * 1024 * 1024
LOG_ROTATE_INTERVAL = 15
STATUS_GPU_TIMEOUT = 12
STATUS_HEALTH_TIMEOUT = 3
STATUS_MODELS_TIMEOUT = 5
STATUS_PROPS_TIMEOUT = 4

# --- Multimotor (espejo de backends.py; test de paridad) ---------------------
MISTRAL_FORK_REPO = "https://github.com/mistral/Mistral5-NemoChonk-Preview.git"
MISTRAL_FORK_WHEEL_COMMIT = "5443de9e975463966b139b7d0432f074b3f0cfc2"
BACKEND_COMPUTE_CAPABILITIES = {"vllm-mistral-fork": ((9, 0), (10, 0), (10, 3))}
BACKEND_MIN_VRAM_GIB = {"vllm-mistral-fork": 70.0}
KNOWN_GPU_CC = {"T4": (7, 5), "L4": (8, 9), "A100": (8, 0), "H100": (9, 0),
                "H200": (9, 0), "G4": (12, 0), "B200": (10, 0), "GB200": (10, 0)}
SAFE_MODEL_FILE_RE = re.compile(
    r"[\w.+/-]+\.(safetensors|json|txt|model|jinja)$", re.I)

CUDA_FLAVOR = "ubuntu-cuda-12.8-x64"
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/"
    "cloudflared-linux-amd64"
)

# Debe fijarse antes de importar huggingface_hub para que no llene la salida de
# `colab exec` con barras de progreso (miles de lineas con \r).
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# En Colab, huggingface_hub intenta leer HF_TOKEN del vault de la UI (y espera
# hasta agotar el timeout). El repo es publico: no hace falta token implicito.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def redact(text, secrets=()):
    out = str(text or "")
    for secret in secrets:
        if secret:
            out = out.replace(str(secret), "***")
    out = re.sub(r"hf_[A-Za-z0-9]{8,}", "***", out)
    return re.sub(r"(?i)(--api-key[= ]|api[_-]?key[\"'=:\s]+|Bearer\s+)[^\s\"',}]+",
                  r"\1***", out)


def log(message=""):
    print(f"[colab-t3] {redact(message)}", flush=True)


def emit_result(payload, ok=True):
    data = dict(payload)
    data["ok"] = bool(ok)
    print(RESULT_PREFIX + json.dumps(data, ensure_ascii=True, separators=(",", ":")), flush=True)


class Heartbeat:
    """Imprime una linea cada `interval` segundos mientras dura una operacion larga."""

    def __init__(self, label, interval=20):
        self.label = label
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self._started = 0.0

    def _run(self):
        while not self._stop.wait(self.interval):
            log(f"{self.label}... ({int(time.time() - self._started)} s)")

    def __enter__(self):
        self._started = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        return False


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
    os.replace(str(tmp), str(path))


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def tail_file(path, lines=40):
    if lines <= 0:
        return "\n".join(read_text(path).splitlines()[-lines:]) or "(sin salida)"
    # Read backwards until the first retained line is complete.
    try:
        with Path(path).open("rb") as stream:
            pos = stream.seek(0, 2)
            chunks = []
            remaining = lines + 1
            while pos and remaining > 0:
                size = min(pos, 16384)
                pos -= size
                stream.seek(pos)
                chunk = stream.read(size)
                chunks.append(chunk)
                remaining -= chunk.count(b"\n")
        text = b"".join(reversed(chunks)).decode("utf-8", errors="replace")
    except OSError:
        return "(sin salida)"
    if not text:
        return "(sin salida)"
    return "\n".join(text.splitlines()[-lines:])


def prepare_log(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb"):
        pass
    return path


def start_log_pump(proc, path, max_bytes=LOG_MAX_BYTES):
    """Lee la salida del hijo y la escribe en un log acotado con rotacion propia.

    Al ser este hilo el unico escritor del archivo, la rotacion no compite con
    el proceso servidor (que escribe en su pipe, no en el log).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def pump():
        stream = getattr(proc, "stdout", None)
        current = None
        size = 0
        try:
            current = open(path, "wb")
            while stream is not None:
                try:
                    try:
                        chunk = os.read(stream.fileno(), 4096)
                    except (AttributeError, OSError, ValueError):
                        read1 = getattr(stream, "read1", None)
                        chunk = read1(4096) if read1 is not None else stream.read(4096)
                except Exception:
                    break
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", "replace")
                if size + len(chunk) > max_bytes:
                    try:
                        current.close()
                        backup = Path(str(path) + ".1")
                        try:
                            os.replace(str(path), str(backup))
                        except OSError:
                            pass
                        current = open(path, "wb")
                        size = 0
                    except OSError:
                        pass
                if len(chunk) > max_bytes:
                    chunk = chunk[-max_bytes:]
                try:
                    current.write(chunk)
                    current.flush()
                    size += len(chunk)
                except OSError:
                    break
        except Exception:
            pass
        finally:
            try:
                if current is not None:
                    current.close()
            except Exception:
                pass
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    threading.Thread(target=pump, daemon=True).start()


def reap_async(proc):
    """Recoge el codigo de salida del hijo en segundo plano (evita zombies)."""
    def wait():
        try:
            proc.wait()
        except Exception:
            pass

    try:
        threading.Thread(target=wait, daemon=True).start()
    except Exception:
        pass


HF_DOWNLOAD_WORKER = r"""
import json, sys
import huggingface_hub as hub
try:
    hub.utils.disable_progress_bars()
except Exception:
    pass
params = json.loads(sys.stdin.read())
if params["mode"] == "snapshot":
    hub.snapshot_download(repo_id=params["repo_id"], local_dir=params["local_dir"],
                          allow_patterns=params["allow_patterns"])
else:
    hub.hf_hub_download(repo_id=params["repo_id"], filename=params["filename"],
                        local_dir=params["local_dir"])
"""


def _download_progress_bytes(folder):
    """Bytes en destino y caches HF/Xet, deduplicando raices anidadas."""
    raw_roots = [Path(folder)]
    for var in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "XDG_CACHE_HOME"):
        value = os.environ.get(var)
        if value:
            raw_roots.append(Path(value))
            if var == "XDG_CACHE_HOME":
                raw_roots.append(Path(value) / "huggingface")
    try:
        raw_roots.append(Path.home() / ".cache" / "huggingface")
    except Exception:
        pass
    raw_roots.append(Path("/root/.cache/huggingface"))
    resolved = []
    for root in raw_roots:
        try:
            p = root.resolve()
        except Exception:
            p = root
        if not p.is_dir():
            continue
        if any(p == q or q in p.parents for q in resolved):
            continue
        resolved.append(p)
    roots = []
    for p in sorted(resolved, key=lambda item: len(str(item))):
        # Un ancestro ya incluido cubre a sus descendientes.
        if any(p == q or q in p.parents for q in roots):
            continue
        roots.append(p)
    total = 0
    for root in roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, name))
                except OSError:
                    pass
    return total


def _run_hf_download_worker(label, payload, bytes_fn, progress=None, interval=5.0,
                            worker_code=None):
    """Descarga HF en un subproceso matable y lo vigila por bytes y deadline.

    Al vencer el stall/deadline se mata el grupo del subproceso: no queda una
    descarga en segundo plano compitiendo con el siguiente reintento.
    """
    stall_timeout = float(HF_STALL_TIMEOUT)
    deadline_seconds = float(HF_DOWNLOAD_DEADLINE)
    code = worker_code or HF_DOWNLOAD_WORKER
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    popen_kwargs = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                         | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        **popen_kwargs,
    )
    output_parts = []
    output_size = [0]
    output_lock = threading.Lock()

    def drain():
        stream = proc.stdout
        try:
            while stream is not None:
                try:
                    data = os.read(stream.fileno(), 4096)
                except Exception:
                    break
                if not data:
                    break
                text = data.decode("utf-8", "replace")
                with output_lock:
                    output_parts.append(text)
                    output_size[0] += len(text)
                    while output_size[0] > 32768 and len(output_parts) > 1:
                        output_size[0] -= len(output_parts.pop(0))
                    while output_size[0] > 32768 and output_parts:
                        excess = output_size[0] - 32768
                        output_parts[0] = output_parts[0][excess:]
                        output_size[0] = 32768
        except Exception:
            pass
        finally:
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    drain_thread = threading.Thread(target=drain, daemon=True)
    drain_thread.start()
    try:
        try:
            proc.stdin.write(json.dumps(payload).encode("utf-8"))
            proc.stdin.close()
        except Exception:
            pass
        started = time.monotonic()
        last_change = started
        last_bytes = bytes_fn()
        last_report = started
        failure = None
        while True:
            try:
                proc.wait(timeout=min(0.25, max(0.05, interval)))
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            current = bytes_fn()
            if current != last_bytes:
                last_bytes = current
                last_change = now
            if now - started >= deadline_seconds:
                failure = (f"La descarga de {label} supero el plazo maximo de "
                           f"{int(deadline_seconds)} s sin completarse.")
                break
            if now - last_change >= stall_timeout:
                failure = (f"La descarga de {label} esta estancada sin progreso durante "
                           f"{int(stall_timeout)} s.")
                break
            if progress is not None and now - last_report >= interval:
                last_report = now
                progress(now, current, started)
        if failure is not None:
            _terminate_process_tree(proc)
        drain_thread.join(timeout=2)
        with output_lock:
            out = "".join(output_parts)
        if failure is not None:
            raise RuntimeError(failure)
        if proc.returncode != 0:
            detail = redact(tail_file_text(out, 12))
            raise RuntimeError(
                f"La descarga de {label} fallo (codigo {proc.returncode})"
                + (f":\n{detail}" if detail else "")
            )
        return out
    finally:
        if proc.poll() is None:
            _terminate_process_tree(proc)


def _terminate_process_tree(proc, grace=4.0):
    """Mata el grupo/sesion del proceso y espera a que termine antes de re-lanzar."""
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except OSError:
            return
        if proc.poll() is not None:
            # El lider puede haber muerto; el grupo sigue vivo si quedan hijos.
            try:
                os.killpg(proc.pid, 0)
            except OSError:
                return
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def run(cmd, env=None, cwd=None, check=True, quiet=False, timeout=None):
    popen_kwargs = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                         | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        env=env,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        **popen_kwargs,
    )
    try:
        stdout, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_process_tree(proc)
        raise
    result = subprocess.CompletedProcess([str(c) for c in cmd], proc.returncode, stdout or "", None)
    if not quiet and (result.stdout or "").strip():
        print(result.stdout.rstrip(), flush=True)
    if check and result.returncode != 0:
        tail = "\n".join((result.stdout or "").strip().splitlines()[-8:])
        raise RuntimeError(
            f"fallo `{Path(str(cmd[0])).name}` (codigo {result.returncode})"
            + (f":\n{tail}" if tail else "")
        )
    return result


def http_json(url, api_key=None, timeout=6, method="GET", payload=None):
    """Peticion HTTP local. Devuelve (status|None, body|None, raw)."""
    headers = {}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    if api_key:
        # La clave pertenece al endpoint original, nunca al destino de una redirección.
        req.add_unredirected_header("Authorization", "Bearer " + api_key)
    opener = LOCAL_OPENER if ("127.0.0.1" in url or "localhost" in url) else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            try:
                body = json.loads(raw) if raw.strip() else None
            except ValueError:
                body = None
            return resp.status, body, raw
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", "replace")
        except Exception:
            raw = ""
        try:
            body = json.loads(raw) if raw.strip() else None
        except ValueError:
            body = None
        return exc.code, body, raw
    except Exception as exc:
        return None, None, str(exc)


def server_health(port, timeout=4):
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/health", timeout=timeout)
    return status == 200, status, body


def served_model_ids(port, api_key, timeout=8):
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/v1/models", api_key, timeout=timeout)
    ids = []
    if status == 200 and isinstance(body, dict):
        for item in body.get("data") or []:
            if isinstance(item, dict) and item.get("id"):
                ids.append(str(item["id"]))
    return ids


def _served_context_value(port, api_key, timeout=8):
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/props", api_key, timeout=timeout)
    if status == 200 and isinstance(body, dict):
        dgs = body.get("default_generation_settings")
        if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), int) and dgs["n_ctx"] > 0:
            return dgs["n_ctx"]
        if isinstance(body.get("n_ctx"), int) and body["n_ctx"] > 0:
            return body["n_ctx"]
    return None


def _model_context_value(port, api_key, timeout=8):
    """Contexto desde /v1/models (vLLM expone max_model_len; llama puede omitirlo)."""
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/v1/models", api_key, timeout=timeout)
    if status == 200 and isinstance(body, dict):
        for item in body.get("data") or []:
            if not isinstance(item, dict):
                continue
            for key in ("max_model_len", "context_length", "n_ctx"):
                value = item.get(key)
                if isinstance(value, int) and value > 0:
                    return value
    return None


def served_context(port, api_key, fallback, timeout=8):
    value = _served_context_value(port, api_key, timeout=timeout)
    if value is None:
        value = _model_context_value(port, api_key, timeout=min(timeout, 5))
    return fallback if value is None else value


def pid_alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            stat = stat_path.read_text(encoding="utf-8", errors="replace")
            state_char = stat.rsplit(")", 1)[1].split()[0]
            if state_char == "Z":
                return False
        except (OSError, IndexError):
            return False
    return True


def terminate_pid(pid, label, grace=15):
    if not pid_alive(pid):
        return
    log(f"Deteniendo {label} (PID {pid})...")
    try:
        os.killpg(int(pid), signal.SIGTERM)
    except OSError:
        try:
            os.kill(int(pid), signal.SIGTERM)
        except OSError:
            return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return
        time.sleep(0.3)
    for fn in (lambda: os.killpg(int(pid), signal.SIGKILL), lambda: os.kill(int(pid), signal.SIGKILL)):
        try:
            fn()
        except OSError:
            pass


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", int(port))) == 0


# ---------------------------------------------------------------------------
# GPU y contexto
# ---------------------------------------------------------------------------

def detect_gpu(timeout=30):
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi no existe: la sesion de Colab no tiene GPU.")
    try:
        proc = run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"],
            quiet=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"nvidia-smi no respondio en {int(timeout)} s.")
    rows = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not rows:
        raise RuntimeError("nvidia-smi no devolvio ninguna GPU.")
    parts = [p.strip() for p in rows[0].split(",")]
    if len(parts) < 3:
        raise RuntimeError(f"Salida inesperada de nvidia-smi: {rows[0]!r}")
    return {
        "name": parts[0],
        "vram_mib": int(float(parts[1])),
        "vram_free_mib": int(float(parts[2])),
        "driver": parts[3] if len(parts) > 3 else "?",
        "compute_capability": parts[4] if len(parts) > 4 else "",
        "temperature": parts[5] if len(parts)>5 else "—",
        "utilization": parts[6] if len(parts)>6 else "—",
    }


def parse_compute_capability(value, gpu_name=""):
    text = str(value or "").strip().lower().removeprefix("sm")
    if "." in text:
        major, _, minor = text.partition(".")
        if major.isdigit() and minor.isdigit():
            return int(major), int(minor)
    if text.isdigit() and len(text) >= 2:
        return int(text[:-1]), int(text[-1])
    name = str(gpu_name or "").upper()
    for key in sorted(KNOWN_GPU_CC, key=len, reverse=True):
        if key in name:
            return KNOWN_GPU_CC[key]
    return None


def estimate_memory_gib(size_gib, kv_kib, context, backend="llamacpp"):
    size = float(size_gib or 0)
    overhead = (max(2.4, size * .12) if backend == "llamacpp" else
                max(4.0, size * .07) if backend == "vllm-mistral-fork" else
                max(3.0, size * .08))
    return size + overhead + max(0, int(context or 0)) * max(0, int(kv_kib or 0)) / 1048576


def gpu_compatibility(params, gpu, context=0):
    """(estado, motivo): compatible|limited|incompatible. Sin descargar nada."""
    backend = str(params.get("backend") or "llamacpp")
    vram = int(gpu.get("vram_mib") or 0) / 1024
    allowed = BACKEND_COMPUTE_CAPABILITIES.get(backend)
    if allowed:
        cc = parse_compute_capability(gpu.get("compute_capability"), gpu.get("name"))
        if cc is None:
            return "incompatible", "gpu-unverified"
        if cc not in allowed:
            return "incompatible", "gpu-architecture"
    if vram and vram < BACKEND_MIN_VRAM_GIB.get(backend, 0):
        return "incompatible", "vram"
    size = float(params.get("size_gib") or 0)
    if vram and size:
        needed = estimate_memory_gib(size, params.get("kv_kib") or 128, context, backend)
        if needed > vram:
            floor = estimate_memory_gib(size, params.get("kv_kib") or 128, 4096, backend)
            return ("limited", "reduce-context") if floor <= vram else ("incompatible", "vram")
        if needed > vram * .92:
            return "limited", "tight-vram"
    return "compatible", ""


def incompatible_message(params, gpu, reason):
    backend = str(params.get("backend") or "llamacpp")
    name = gpu.get("name") or "GPU desconocida"
    if backend == "vllm-mistral-fork" and reason in ("gpu-architecture", "gpu-unverified"):
        return (f"{name} no es compatible con NemoChonk/Mistral 5: el fork oficial "
                "de vLLM de Mistral declara Hopper SM90 (H100/H200) y Blackwell "
                "SM100/103. A100 (SM80), L4, T4 y G4 (SM120, no validada) no "
                "pueden ejecutarlo. No se ha descargado el modelo; libera esta "
                "GPU y busca una H100.")
    return (f"{name} no puede ejecutar este modelo con el motor {backend} "
            f"({reason}). No se ha descargado el modelo.")



def resolve_context(params, gpu):
    """Contexto pedido o automatico segun VRAM (A100 40GB -> 32768; 80GB -> 131072)."""
    model_file = str(params.get("model_file") or "")
    vram_mib = int(gpu["vram_mib"])
    if "qwen4-35b-a3b-cyber" in model_file.lower() and vram_mib < 30000:
        raise RuntimeError(
            f"VRAM insuficiente ({vram_mib} MiB) para {model_file}. "
            "Se necesita una A100 de 40 GB u 80 GB."
        )
    requested = int(params.get("context") or 0)
    if str(params.get("format") or "gguf") == "safetensors":
        # Gating ANTES de instalar/descargar: una GPU incompatible no debe
        # provocar la descarga de decenas de GB.
        state, reason = gpu_compatibility(params, gpu, requested or 4096)
        if state == "incompatible":
            raise RuntimeError(incompatible_message(params, gpu, reason))
        limit = int(params.get("context_limit") or 32768)
        ladder = [1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096]
        options = ([requested] + [n for n in ladder if n < requested]) if requested else ladder
        for option in options:
            if option <= limit and (not requested or option <= requested) and estimate_memory_gib(
                    params.get("size_gib"), params.get("kv_kib") or 128,
                    option, str(params.get("backend") or "vllm")) <= vram_mib / 1024 * .95:
                if requested and option != requested:
                    pass
                log(f"Contexto Safetensors: {option} (limite {limit}, "
                    f"VRAM {vram_mib / 1024:.1f} GiB, estimacion "
                    f"{estimate_memory_gib(params.get('size_gib'), params.get('kv_kib') or 128, option, str(params.get('backend') or 'vllm')):.1f} GiB)")
                return option
        raise RuntimeError(incompatible_message(params, gpu, "vram"))
    if requested > 0:
        log(f"Contexto solicitado: {requested}")
        return requested
    if vram_mib >= 70000:
        context = 131072
    elif vram_mib >= 35000:
        context = 32768
    elif vram_mib >= 20000:
        context = 16384
    else:
        context = 8192
    log(f"Contexto automatico para {vram_mib / 1024:.1f} GiB de VRAM: {context}")
    return context


def resolve_output(requested_output, context):
    output = int(requested_output or 16384)
    if context > 0 and output > context:
        output = max(1024, context // 2)
        log(f"Aviso: salida maxima ajustada a {output} para caber en el contexto {context}.")
    return output


# ---------------------------------------------------------------------------
# llama.cpp precompilado
# ---------------------------------------------------------------------------

def find_llama_server(root):
    root = Path(root)
    if not root.exists():
        return None
    matches = sorted((p for p in root.rglob("llama-server") if p.is_file()),
                     key=lambda p: (len(p.parts), str(p)))
    return matches[0] if matches else None


def llama_assets(tag):
    return [
        (f"llama-{tag}-bin-{CUDA_FLAVOR}.tar.gz", "llama.cpp + CUDA"),
        (f"cudart-llama-{tag}-bin-{CUDA_FLAVOR}.tar.gz", "runtime CUDA 12.8"),
    ]


def build_runtime_env(tag_dir):
    lib_dirs = []
    root = Path(tag_dir)
    for item in [root] + sorted(root.rglob("*.so*")):
        folder = item if item.is_dir() else item.parent
        key = str(folder)
        if key not in lib_dirs:
            lib_dirs.append(key)
    env = os.environ.copy()
    previous = env.get("LD_LIBRARY_PATH", "")
    if previous:
        lib_dirs.append(previous)
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
    return env


def validate_llama(server, env):
    log("Comprobando llama.cpp y dispositivos CUDA...")
    try:
        dev = run([server, "--list-devices"], env=env, check=False, quiet=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise RuntimeError("llama-server --list-devices no respondio en 180 s.")
    output = dev.stdout or ""
    for line in output.splitlines():
        if line.strip():
            log("  " + line.strip()[:200])
    if dev.returncode != 0 or "CUDA" not in output.upper():
        raise RuntimeError(
            "llama.cpp no detecta el dispositivo CUDA en esta VM. "
            "Prueba con otro --llama-tag o revisa el driver.\n" + tail_file_text(output, 10)
        )


def tail_file_text(text, lines=10):
    rows = [r for r in (text or "").splitlines() if r.strip()]
    return "\n".join(rows[-lines:])


def ensure_llama(tag):
    tag = str(tag or "b13335")
    tag_dir = WORK / f"llama-{tag}"
    server = find_llama_server(tag_dir)
    # llama-server alone can be left behind when the CUDA download fails.
    for filename, label in llama_assets(tag):
        complete = tag_dir / f".{filename}.complete"
        if complete.is_file() and server is not None:
            continue
        complete.unlink(missing_ok=True)
        DOWNLOADS.mkdir(parents=True, exist_ok=True)
        tag_dir.mkdir(parents=True, exist_ok=True)
        archive = DOWNLOADS / filename
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{filename}"
        log(f"Descargando {label} ({filename})...")
        try:
            with Heartbeat(f"Descargando {filename}"):
                run(["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "3",
                     "--connect-timeout", "20", "-sS", "-o", archive, url],
                    quiet=True, timeout=900)
        except Exception as exc:
            raise RuntimeError(
                f"No se pudo descargar {filename} del release {tag} de llama.cpp: {exc}"
            )
        log(f"Extrayendo {filename}...")
        run(["tar", "-xzf", archive, "-C", tag_dir], timeout=300)
        try:
            archive.unlink()
        except OSError:
            pass
        complete.touch()
    server = find_llama_server(tag_dir)
    if server is None:
        raise RuntimeError(f"No se encontro llama-server tras extraer el release {tag}.")
    try:
        server.chmod(server.stat().st_mode | 0o111)
    except OSError:
        pass
    env = build_runtime_env(tag_dir)
    if not env.get("_COLAT3_VALIDATED"):
        validate_llama(server, env)
    return server, tag_dir, env


# ---------------------------------------------------------------------------
# GGUF (Hugging Face Hub)
# ---------------------------------------------------------------------------

def ensure_hf_hub():
    try:
        import huggingface_hub
        import hf_xet  # noqa: F401
        if hasattr(huggingface_hub, "hf_hub_download"):
            return huggingface_hub
    except Exception:
        pass
    log("Instalando huggingface_hub[hf_xet] (para descargar el GGUF)...")
    with Heartbeat("Instalando huggingface_hub"):
        run([sys.executable, "-m", "pip", "install", "-q", "-U",
             "--disable-pip-version-check", "huggingface_hub[hf_xet]>=0.36"], timeout=600)
    import importlib
    importlib.invalidate_caches()
    import huggingface_hub
    return huggingface_hub


def ensure_model(repo, filename):
    filename = str(filename)
    hub = ensure_hf_hub()
    try:
        hub.utils.disable_progress_bars()
    except Exception:
        pass
    folder = MODELS / repo
    cached=folder/filename
    if str(MODELS).startswith("/content/drive/") and cached.is_file() and cached.stat().st_size>1048576:
        with cached.open("rb") as stream:
            if stream.read(4)==b"GGUF":
                log("Reutilizando GGUF de Google Drive.")
                return cached
    folder.mkdir(parents=True, exist_ok=True)

    baseline_bytes = _download_progress_bytes(folder)

    def progress(now, current, started):
        log(f"TRANSFER_GIB={current / 1024**3:.2f}")
        log(f"Descargando {filename}... ({int(now - started)} s)")

    log(f"Descargando {repo} :: {filename} (se reanuda si ya existe)...")
    payload = {"mode": "gguf", "repo_id": str(repo), "filename": filename,
               "local_dir": str(folder)}
    _run_hf_download_worker(
        filename, payload,
        lambda: max(0, _download_progress_bytes(folder) - baseline_bytes),
        progress=progress, interval=2.0,
    )
    path = folder / filename
    if not path.is_file() or path.stat().st_size < 1024 * 1024:
        raise RuntimeError(f"La descarga de {filename} no produjo un archivo valido.")
    log(f"Listo: {filename} ({path.stat().st_size / 1024**3:.2f} GiB)")
    return path



# ---------------------------------------------------------------------------
# Safetensors (vLLM / fork Mistral): descarga en la VM e instalacion remota
# ---------------------------------------------------------------------------

def validate_model_files(files):
    files = [str(f) for f in files or []]
    if not files:
        raise RuntimeError("Sin archivos Safetensors que descargar.")
    for filename in files:
        if (not SAFE_MODEL_FILE_RE.fullmatch(filename)
                or filename.startswith(("/", "-", ".")) or ".." in filename):
            raise RuntimeError(
                f"Archivo no permitido: {filename!r}. Solo pesos Safetensors y "
                "configuracion/tokenizador; nunca codigo de un repositorio.")
    if not any(f.lower().endswith(".safetensors") for f in files):
        raise RuntimeError("El repositorio no aporta pesos .safetensors.")
    return files


def safetensors_cached(folder, files):
    folder = Path(folder)
    for filename in files:
        path = folder / filename
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        if filename.lower().endswith(".safetensors") and path.stat().st_size < 1024 * 1024:
            return False
    return True


def ensure_safetensors(repo, files, download_gib=0):
    """Descarga HF -> VM (nunca via PC local), con reanudacion y progreso.

    Solo los archivos necesarios (allow_patterns); si ya estan completos en
    la VM o en Drive se reutilizan sin descargar duplicados.
    """
    files = validate_model_files(files)
    folder = MODELS / str(repo)
    if safetensors_cached(folder, files):
        log(f"Reutilizando modelo Safetensors ya descargado: {repo}")
        return folder
    hub = ensure_hf_hub()
    try:
        hub.utils.disable_progress_bars()
    except Exception:
        pass
    folder.mkdir(parents=True, exist_ok=True)
    total = float(download_gib or 0) * 1024**3
    last = [0, 0.0]

    def downloaded_bytes():
        try:
            return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
        except OSError:
            return 0

    def progress(now, done, started):
        speed = max(0.0, (done - last[0]) / max(1.0, now - last[1]))
        last[0], last[1] = done, now
        log(f"TRANSFER_GIB={done / 1024**3:.2f}")
        percent = f" · {min(99, int(100 * done / total))}%" if total else ""
        log(f"Descargando {repo} en la VM: {done / 1024**3:.2f} GiB{percent} · "
            f"{speed / 1024**2:.1f} MiB/s · {int(now - started)} s")

    baseline_bytes = _download_progress_bytes(folder)
    started_at = time.monotonic()
    last[1] = started_at
    log(f"Descargando {repo} directamente de Hugging Face a la VM "
        f"({len(files)} archivos, se reanuda si ya existe)...")
    payload = {"mode": "snapshot", "repo_id": str(repo), "local_dir": str(folder),
               "allow_patterns": files}
    _run_hf_download_worker(
        repo, payload,
        lambda: max(0, _download_progress_bytes(folder) - baseline_bytes),
        progress=progress, interval=5.0,
    )
    if not safetensors_cached(folder, files):
        raise RuntimeError("La descarga Safetensors no produjo todos los archivos "
                           "necesarios; reintenta para reanudarla.")
    log(f"Listo: {repo} ({downloaded_bytes() / 1024**3:.2f} GiB, "
        f"{int(time.monotonic() - started_at)} s)")
    return folder


def check_backend_env(backend):
    """Requisitos del motor en la VM, comprobados antes de descargar pesos."""
    if backend != "vllm-mistral-fork":
        return
    if not (3, 11) <= sys.version_info[:2] < (3, 15):
        raise RuntimeError(
            f"El fork de Mistral exige Python >=3.11,<3.15 y la VM tiene "
            f"{sys.version_info.major}.{sys.version_info.minor}. No se ha "
            "descargado el modelo.")
    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            out = run([nvcc, "--version"], quiet=True, timeout=30).stdout or ""
        except Exception:
            out = ""
        match = re.search(r"release (\d+)\.", out)
        if match and int(match.group(1)) != 13:
            raise RuntimeError(
                f"El fork de Mistral exige CUDA 13.x y la VM anuncia CUDA "
                f"{match.group(1)}.x. No se ha descargado el modelo.")


def mistral_fork_install_commands(workdir):
    target = str(workdir).rstrip("/") + "/mistral5-vllm"
    return [
        ["git", "clone", "--depth", "1", MISTRAL_FORK_REPO, target],
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
         "setuptools>=78.1.1,<81.0.0", "setuptools-rust>=1.9.0,<1.14",
         "mistral-common>=2.0.0rc1"],
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
         "-e", target, "--no-build-isolation"],
    ]


def _git_clone_valid(target):
    target = Path(target)
    if not (target / ".git").is_dir():
        return False
    try:
        head = run(["git", "-C", str(target), "rev-parse", "--verify", "HEAD"],
                   quiet=True, check=False, timeout=30)
        if head.returncode != 0 or (head.stdout or "").strip() != MISTRAL_FORK_WHEEL_COMMIT:
            return False
        remote = run(["git", "-C", str(target), "remote", "get-url", "origin"],
                     quiet=True, check=False, timeout=30)
        url = (remote.stdout or "").strip().rstrip("/")
        if remote.returncode != 0 or url != MISTRAL_FORK_REPO.rstrip("/"):
            return False
        files = run(["git", "-C", str(target), "ls-files"],
                    quiet=True, check=False, timeout=30)
        if files.returncode != 0 or not (files.stdout or "").strip():
            return False
        clean = run(["git", "-C", str(target), "diff-index", "--quiet", "HEAD", "--"],
                    quiet=True, check=False, timeout=30)
        return clean.returncode == 0
    except Exception:
        return False


def _vllm_version_status(timeout=30):
    """('ok'|'error'|'timeout'|'missing', salida de vllm --version)."""
    exe = shutil.which("vllm")
    if not exe:
        return "missing", ""
    try:
        proc = run([exe, "--version"], quiet=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", ""
    except Exception:
        return "error", ""
    output = (proc.stdout or "").strip()
    return ("ok" if proc.returncode == 0 else "error"), output


def _vllm_works():
    status, _ = _vllm_version_status(timeout=30)
    return status == "ok"


def ensure_vllm(backend):
    """Instala el motor solo en la VM y solo cuando hace falta."""
    marker = WORK / f".backend-{backend}.json"
    marker_data = read_json(marker)
    if (shutil.which("vllm") and isinstance(marker_data, dict)
            and marker_data.get("backend") == backend):
        status, current = _vllm_version_status(timeout=30)
        stored = marker_data.get("version_output")
        if status == "ok" and (not stored or stored == current):
            log(f"Motor {backend} ya instalado en la VM; se reutiliza.")
            return
        if status == "timeout":
            # Un timeout de --version no demuestra que la instalacion este rota;
            # no reinstalar en bucle ni duplicar el trabajo pesado.
            log(f"Aviso: `vllm --version` no respondio a tiempo; se conserva {backend}.")
            return
    # Cualquier instalacion previa de otro backend comparte el binario `vllm`:
    # se invalidan todos los markers antes de reinstalar.
    for old_marker in Path(WORK).glob(".backend-*.json"):
        try:
            old_marker.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        pass
    WORK.mkdir(parents=True, exist_ok=True)
    if backend == "vllm-mistral-fork":
        log("Instalando el fork oficial de vLLM de Mistral en la VM "
            "(referencia fijada, puede tardar varios minutos)...")
        commands = mistral_fork_install_commands(WORK)
        env = dict(os.environ, VLLM_USE_PRECOMPILED="1",
                   VLLM_PRECOMPILED_WHEEL_COMMIT=MISTRAL_FORK_WHEEL_COMMIT)
        target = Path(commands[0][-1])
        if not _git_clone_valid(target):
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            elif target.exists():
                target.unlink(missing_ok=True)
            tmp = target.with_name(target.name + f".tmp-{os.getpid()}")
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            clone_cmd = [str(part) for part in commands[0]]
            clone_cmd[-1] = str(tmp)
            try:
                with Heartbeat("Instalando vLLM (fork Mistral)"):
                    run(clone_cmd, env=env, timeout=3600)
                if not _git_clone_valid(tmp):
                    run(["git", "-C", str(tmp), "fetch", "--depth", "1", "origin",
                         MISTRAL_FORK_WHEEL_COMMIT], env=env, check=False,
                        quiet=True, timeout=600)
                    run(["git", "-C", str(tmp), "checkout", "--detach",
                         MISTRAL_FORK_WHEEL_COMMIT], env=env, timeout=300)
                if not _git_clone_valid(tmp):
                    raise RuntimeError("El clon del fork de Mistral quedo incompleto; se reintentara.")
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                os.replace(str(tmp), str(target))
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        for command in commands[1:]:
            with Heartbeat("Instalando vLLM (fork Mistral)"):
                run(command, env=env, timeout=3600)
    elif backend == "vllm":
        log("Instalando vLLM en la VM (puede tardar varios minutos)...")
        with Heartbeat("Instalando vLLM"):
            run([sys.executable, "-m", "pip", "install", "-q",
                 "--disable-pip-version-check", "vllm"], timeout=3600)
    else:
        raise RuntimeError(f"Motor Safetensors desconocido: {backend!r}")
    status, version_output = _vllm_version_status(timeout=120)
    if status != "ok":
        raise RuntimeError(f"La instalacion de {backend} no dejo un comando vllm funcional.")
    write_json(marker, {"backend": backend,
                        "version_output": version_output,
                        "wheel_commit": MISTRAL_FORK_WHEEL_COMMIT
                        if backend == "vllm-mistral-fork" else "",
                        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def serve_command(backend, model, alias, port, api_key, context):
    """Servidor OpenAI-compatible. Sin trust_remote_code en ningun caso."""
    base = ["vllm", "serve", str(model), "--host", "127.0.0.1",
            "--port", str(int(port)), "--api-key", api_key,
            "--served-model-name", alias,
            "--gpu-memory-utilization", "0.92",
            "--max-model-len", str(int(context))]
    if backend == "vllm-mistral-fork":
        return base + ["--tokenizer-mode", "mistral", "--config-format", "mistral",
                       "--load-format", "mistral",
                       "--speculative-config",
                       '{"method":"mtp","num_speculative_tokens":3}',
                       "--reasoning-parser", "mistral",
                       "--tool-call-parser", "mistral",
                       "--enable-auto-tool-choice"]
    if backend == "vllm":
        return base + ["--enable-auto-tool-choice"]
    raise RuntimeError(f"Sin comando de servidor para el motor {backend!r}")


# ---------------------------------------------------------------------------
# llama-server
# ---------------------------------------------------------------------------

def gguf_command(server, model_paths, mmproj_path, context, port, api_key, alias):
    cmd = [str(server), "-m", str(model_paths[0])]
    for shard in model_paths[1:]:
        cmd += ["--shard", str(shard)]
    if mmproj_path is not None:
        cmd += ["--mmproj", str(mmproj_path)]
    return cmd + [
        "-ngl", "99", "-c", str(context), "--parallel", "1", "--jinja",
        "--no-webui", "--host", "127.0.0.1", "--port", str(port),
        "--alias", alias, "--api-key", api_key,
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
    ]


def expected_config(params, context):
    cfg = {
        "repo": params.get("repo", ""),
        "alias": str(params["alias"]),
        "model_file": str(params["model_file"]),
        "mmproj_file": str(params.get("mmproj_file") or ""),
        "context": int(context),
        "port": int(params["port"]),
        "api_key": str(params["api_key"]),
        "llama_tag": str(params.get("llama_tag") or "b13335"),
    }
    if str(params.get("format") or "gguf") == "safetensors":
        cfg.update({
            "backend": str(params.get("backend") or "vllm"),
            "format": "safetensors",
            "architecture": str(params.get("architecture") or ""),
            "model_files": [str(f) for f in params.get("model_files") or []],
        })
    elif params.get("model_files"):
        cfg["model_files"] = [str(f) for f in params["model_files"]]
    return cfg


def bootstrap_result(state, served, context, output, reused):
    cfg = state.get("config", {})
    return {
        "action": "bootstrap",
        "reused": bool(reused),
        "gpu_name": state.get("gpu", "?"),
        "vram_mib": state.get("vram_mib"),
        "vram_gib": round((state.get("vram_mib") or 0) / 1024.0, 1),
        "driver": state.get("driver", "?"),
        "context": int(context),
        "output": int(output),
        "alias": cfg.get("alias"),
        "served_model_id": served,
        "port": cfg.get("port"),
        "server_pid": state.get("pid"),
        "model_file": cfg.get("model_file"),
        "mmproj_file": cfg.get("mmproj_file") or "",
        "llama_tag": cfg.get("llama_tag"),
        "backend": cfg.get("backend", "llamacpp"),
        "format": cfg.get("format", "gguf"),
        "compute_capability": state.get("compute_capability", ""),
        "model_path": state.get("model_path"),
        "model_size_gb": state.get("model_size_gb"),
        "uptime_seconds": state.get("uptime_seconds"),
    }


def wait_ready(pid, port, api_key, alias, timeout, describe=False):
    started = time.monotonic()
    last_note = 0.0
    while time.monotonic() - started < timeout:
        if not pid_alive(pid):
            raise RuntimeError("El servidor del modelo termino durante el arranque.\n" + redact(tail_file(SERVER_LOG, 40), [api_key]))
        alive, _status, _body = server_health(port)
        if alive:
            ids = served_model_ids(port, api_key)
            if ids:
                served = alias if alias in ids else ids[0]
                if served != alias:
                    log(f"Aviso: el servidor sirve el modelo como {served!r} (alias pedido {alias!r}).")
                return served
        now = time.monotonic()
        if now - last_note >= 15:
            log(f"  esperando a que el servidor cargue el modelo... ({int(now - started)} s)")
            last_note = now
            if describe:
                last = [ln for ln in tail_file(SERVER_LOG, 4).splitlines() if ln.strip()]
                if last and last[-1] != "(sin salida)":
                    log("  log: " + last[-1][:180])
        time.sleep(2)
    raise RuntimeError(f"El servidor no estuvo listo tras {timeout} s.\n" + redact(tail_file(SERVER_LOG, 40), [api_key]))


def stop_server(state=None):
    state = state if state is not None else read_json(STATE_PATH)
    if isinstance(state, dict):
        cf_pid = state.get("cloudflared_pid")
        if cf_pid and pid_alive(cf_pid):
            terminate_pid(cf_pid, "cloudflared")
        pid = state.get("pid")
        if pid and pid_alive(pid):
            terminate_pid(pid, "servidor del modelo")
    try:
        STATE_PATH.unlink(missing_ok=True)
    except OSError:
        pass


def find_listener_pid(port):
    """PID del proceso que escucha en `port` en Linux (/proc; mejor esfuerzo)."""
    try:
        port = int(port)
    except (TypeError, ValueError):
        return None
    inodes = set()
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(name).read_text(encoding="utf-8", errors="replace").splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            parts = row.split()
            if len(parts) < 10 or parts[3].upper() != "0A":
                continue
            if parts[1].rsplit(":", 1)[-1].upper() == f"{port:04X}":
                inodes.add(parts[9])
    if not inodes:
        return None
    proc = Path("/proc")
    try:
        entries = [entry for entry in proc.iterdir() if entry.name.isdigit()]
    except OSError:
        return None
    for entry in entries:
        try:
            for fd in (entry / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if any(target == f"socket:[{inode}]" for inode in inodes):
                    return int(entry.name)
        except OSError:
            continue
    return None


def _server_cmdline_tokens(pid):
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except (OSError, TypeError, ValueError):
        return []
    return [part.decode("utf-8", "replace") for part in raw.split(b"\x00") if part]


def _server_cmdline(pid):
    return " ".join(_server_cmdline_tokens(pid))


def _flag_value(tokens, flag):
    for index, token in enumerate(tokens):
        if token == flag and index + 1 < len(tokens):
            return tokens[index + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def _looks_like_expected_server(pid, cfg, any_port=False):
    if not pid:
        return False
    tokens = _server_cmdline_tokens(pid)
    if not tokens:
        return False
    first = Path(tokens[0]).name.lower()
    joined = " ".join(tokens[:4]).lower()
    if not ("llama-server" in first or "vllm" in first or "vllm" in joined):
        return False
    port_value = _flag_value(tokens, "--port")
    port_ok = port_value is not None if any_port else port_value == str(cfg["port"])
    if not port_ok:
        return False
    alias = str(cfg.get("alias") or "")
    identity = False
    for flag in ("--alias", "--served-model-name"):
        if alias and _flag_value(tokens, flag) == alias:
            identity = True
    model_file = str(cfg.get("model_file") or "")
    if model_file and any(Path(token).name == model_file for token in tokens):
        identity = True
    return bool(identity)


def find_other_bridge_server_pids(cfg):
    """PIDs de servidores del bridge con la misma identidad/config en otro puerto."""
    pids = []
    proc = Path("/proc")
    try:
        entries = [entry for entry in proc.iterdir() if entry.name.isdigit()]
    except OSError:
        return []
    for entry in entries:
        try:
            pid = int(entry.name)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        if _looks_like_expected_server(pid, cfg, any_port=True):
            pids.append(pid)
    return pids


def adopt_running_server(cfg, context, output, gpu):
    """Adopta un servidor sano si clave, alias y contexto coinciden."""
    port = int(cfg["port"])
    api_key = str(cfg["api_key"])
    alias = str(cfg["alias"])
    alive, _status, _body = server_health(port, timeout=STATUS_HEALTH_TIMEOUT)
    if not alive:
        return None
    ids = served_model_ids(port, api_key, timeout=STATUS_MODELS_TIMEOUT)
    if not ids:
        return None
    served = alias if alias in ids else ids[0]
    if served != alias:
        return None
    ctx_now = _served_context_value(port, api_key, timeout=STATUS_PROPS_TIMEOUT)
    if ctx_now is None:
        # vLLM no implementa /props de llama.cpp: exponer max_model_len en /v1/models.
        ctx_now = _model_context_value(port, api_key, timeout=STATUS_MODELS_TIMEOUT)
    if ctx_now is None:
        log(f"No se pudo verificar el contexto del servidor en {port}; no se adopta.")
        return None
    if context and ctx_now != context:
        log(f"El servidor escuchando en {port} tiene contexto {ctx_now} y se pidio {context}; no se adopta.")
        return None
    pid = find_listener_pid(port)
    state = {
        "pid": pid,
        "ready": True,
        "config": cfg,
        "gpu": gpu.get("name", "?"),
        "vram_mib": int(gpu.get("vram_mib") or 0),
        "driver": gpu.get("driver", "?"),
        "compute_capability": gpu.get("compute_capability", ""),
        "model_path": None,
        "mmproj_path": None,
        "model_size_gb": None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cloudflared_pid": None,
        "tunnel_url": None,
    }
    write_json(STATE_PATH, state)
    out_now = resolve_output(output, ctx_now)
    log(f"Servidor sano ya en marcha en 127.0.0.1:{port}; se adopta tras verificar clave, modelo y contexto.")
    return bootstrap_result(state, served, ctx_now, out_now, reused=True)


def _wait_port_free(port, timeout=5.0):
    deadline = time.monotonic() + timeout
    while port_in_use(port):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


def action_bootstrap(params):
    global MODELS
    if params.get("drive"):
        drive = Path("/content/drive/MyDrive")
        if not drive.is_dir() or not os.path.ismount("/content/drive"):
            raise RuntimeError("Monta Google Drive en esta VM desde Colab o desactiva la caché de Drive.")
        MODELS = drive / "ColabBridge" / "models"
        MODELS.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    gpu = detect_gpu()
    try:
        uptime_seconds = vm_resources().get("uptime_seconds")
    except Exception:
        uptime_seconds = None
    log(f"GPU: {gpu['name']} | VRAM: {gpu['vram_mib'] / 1024:.1f} GiB "
        f"(libre {gpu.get('vram_free_mib', 0) / 1024:.1f}) | driver {gpu['driver']} "
        f"| CC {gpu.get('compute_capability') or '?'}")
    backend = str(params.get("backend") or "llamacpp")
    safetensors = str(params.get("format") or "gguf") == "safetensors"
    context = resolve_context(params, gpu)  # gating GPU antes de descargar
    if safetensors:
        check_backend_env(backend)
    output = resolve_output(params.get("output"), context)
    cfg = expected_config(params, context)
    port = cfg["port"]
    api_key = cfg["api_key"]
    alias = cfg["alias"]

    # 1) Reutilizar un servidor ya levantado con esta misma configuracion.
    old = read_json(STATE_PATH)
    old_alive = isinstance(old, dict) and bool(old.get("pid")) and pid_alive(old.get("pid"))
    if not params.get("restart") and isinstance(old, dict) and old.get("config") == cfg and old_alive:
        log("El servidor ya esta configurado con estos parametros; comprobando salud...")
        try:
            if old.get("ready") is True:
                # Ya estaba listo: si ahora esta colgado, reiniciar pronto.
                reuse_timeout = min(int(params.get("load_timeout") or REUSE_READY_TIMEOUT),
                                    REUSE_READY_TIMEOUT)
            else:
                # Estado de version anterior o servidor aun cargando el modelo.
                reuse_timeout = int(params.get("load_timeout") or 900)
            served = wait_ready(old["pid"], port, api_key, alias, timeout=reuse_timeout)
            ctx_now = served_context(port, api_key, context)
            out_now = resolve_output(output, ctx_now)
            if old.get("ready") is not True:
                try:
                    old["ready"] = True
                    if Path(STATE_PATH).parent.is_dir():
                        write_json(STATE_PATH, old)
                except Exception:
                    pass
            log("Servidor reutilizado; no hace falta descargar ni reiniciar nada.")
            return bootstrap_result(old, served, ctx_now, out_now, reused=True)
        except RuntimeError as exc:
            log(f"El servidor existente no esta sano ({str(exc).splitlines()[0]}); se reiniciara.")

    # 2) Comprobar el puerto ANTES de parar el servidor anterior o descargar.
    # Si server.json falta/corrupto, intentar adoptar el servidor sano por
    # clave+alias+contexto; nunca matar un proceso ajeno a ciegas.
    old_owns_port = (isinstance(old, dict) and old_alive
                     and int((old.get("config") or {}).get("port") or 0) == int(port))
    if port_in_use(port) and not old_owns_port:
        adopted = adopt_running_server(cfg, context, output, gpu)
        if adopted is not None:
            return adopted
        pid = find_listener_pid(port)
        if params.get("restart") and pid and _looks_like_expected_server(pid, cfg):
            log(f"Parando servidor previo verificado en el puerto {port} (PID {pid})...")
            terminate_pid(pid, "servidor del modelo anterior")
            if not _wait_port_free(port):
                raise RuntimeError(
                    f"El puerto remoto {port} sigue ocupado por otro proceso. Usa --remote-port."
                )
        else:
            raise RuntimeError(
                f"El puerto remoto {port} esta ocupado por un proceso que no coincide con "
                "la configuracion verificada. Usa --remote-port o, si es un servidor propio, --restart."
            )

    # 3) Cualquier servidor anterior registrado debe liberar GPU/puerto.
    if old:
        stop_server(old)
        if not _wait_port_free(port):
            raise RuntimeError(
                f"El puerto remoto {port} sigue ocupado tras parar el servidor anterior. Usa --remote-port."
            )
    # Si server.json faltaba o estaba corrupto, puede quedar un servidor del
    # bridge consumiendo GPU en otro puerto: pararlo solo si coincide identidad.
    for other_pid in find_other_bridge_server_pids(cfg):
        log(f"Parando servidor previo del bridge en otro puerto (PID {other_pid})...")
        terminate_pid(other_pid, "servidor del modelo anterior")

    # 4) Espacio en disco antes de descargar nada.
    free = shutil.disk_usage(MODELS if params.get("drive") else "/content").free
    gguf_files = [cfg["model_file"]] + [f for f in cfg.get("model_files") or []
                                       if f != cfg["model_file"]]
    if safetensors:
        model_cached = safetensors_cached(MODELS / cfg["repo"], cfg.get("model_files") or [])
        download = float(params.get("download_gib") or params.get("size_gib") or 0)
        # Motor vLLM/fork: instalacion pesada (CUDA 13) solo la primera vez.
        motor_space = 0.0 if read_json(WORK / f".backend-{backend}.json") else 12.0
        needed = motor_space + (2.0 if model_cached else download + 2.0)
    else:
        model_cached = all((MODELS / cfg["repo"] / f).is_file()
                           and (MODELS / cfg["repo"] / f).stat().st_size > 0 for f in gguf_files)
        download = float(params.get("download_gib") or params.get("size_gib") or 34)
        needed = 8.0 if model_cached else download + 8.0
    if free / 1024**3 < needed:
        raise RuntimeError(
            f"Poco espacio en disco: {free / 1024**3:.1f} GiB libres; se necesitan "
            f"~{needed:.0f} GiB. No se ha descargado el modelo."
        )
    log(f"Disco: {free / 1024**3:.1f} GiB libres; necesarios ~{needed:.0f} GiB.")

    # 4) Motor, modelo y arranque. Las dependencias Safetensors se instalan
    # solo en esta VM y solo cuando el backend se usa.
    mmproj_path = None
    if safetensors:
        ensure_vllm(backend)
        model_path = ensure_safetensors(params["repo"], cfg.get("model_files") or [],
                                        params.get("download_gib"))
        tag_dir, env = WORK, dict(os.environ)
        cmd = serve_command(backend, model_path, alias, port, api_key, context)
        start_label = "Iniciando vLLM..."
    else:
        server, tag_dir, env = ensure_llama(cfg["llama_tag"])
        model_paths = [ensure_model(params["repo"], filename) for filename in gguf_files]
        model_path = model_paths[0]
        mmproj_path = ensure_model(params["repo"], cfg["mmproj_file"]) if cfg["mmproj_file"] else None
        cmd = gguf_command(server, model_paths, mmproj_path, context, port, api_key, alias)
        start_label = "Iniciando llama-server..."

    if port_in_use(port):
        raise RuntimeError(
            f"El puerto remoto {port} esta ocupado por otro proceso. Usa --remote-port."
        )

    WORK.mkdir(parents=True, exist_ok=True)
    log(start_label)
    prepare_log(SERVER_LOG)
    proc = subprocess.Popen(
        cmd,
        cwd=str(tag_dir),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    start_log_pump(proc, SERVER_LOG)
    reap_async(proc)
    try:
        state = {
            "pid": proc.pid,
            "ready": False,
            "config": cfg,
            "gpu": gpu["name"],
            "vram_mib": int(gpu["vram_mib"]),
            "driver": gpu["driver"],
            "compute_capability": gpu.get("compute_capability", ""),
            "model_path": str(model_path),
            "mmproj_path": str(mmproj_path) if mmproj_path else None,
            "model_size_gb": round(
                (sum(f.stat().st_size for f in Path(model_path).rglob("*") if f.is_file())
                 if Path(model_path).is_dir() else Path(model_path).stat().st_size)
                / 1024**3, 2),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "uptime_seconds": uptime_seconds,
            "cloudflared_pid": None,
            "tunnel_url": None,
        }
        write_json(STATE_PATH, state)
    except BaseException:
        try:
            terminate_pid(proc.pid, "servidor del modelo")
        finally:
            try:
                STATE_PATH.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    log(f"Servidor PID {proc.pid}; esperando a que cargue el modelo (puede tardar varios minutos)...")
    try:
        served = wait_ready(proc.pid, port, api_key, alias,
                            timeout=int(params.get("load_timeout") or (1800 if safetensors else 900)),
                            describe=True)
    except Exception:
        stop_server(state)
        raise
    ctx_now = served_context(port, api_key, context)
    if ctx_now != context:
        log(f"Aviso: el servidor reporta contexto real {ctx_now} (se pidio {context}).")
    out_now = resolve_output(output, ctx_now)
    state["ready"] = True
    state["ready_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        write_json(STATE_PATH, state)
    except Exception:
        pass
    log(f"Servidor listo en 127.0.0.1:{port} (modelo: {served}, contexto: {ctx_now}, salida: {out_now})")
    return bootstrap_result(state, served, ctx_now, out_now, reused=False)


# ---------------------------------------------------------------------------
# Tunel cloudflared (alternativa cuando el tunel SSH no esta disponible)
# ---------------------------------------------------------------------------

def _cloudflared_url():
    text = read_text(TUNNEL_LOG)
    match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", text)
    return match.group(0) if match else None


def _url_works(root_url, api_key):
    status, _body, _raw = http_json(root_url.rstrip("/") + "/v1/models", api_key, timeout=12)
    return status == 200


def _cloudflared_runs(path):
    try:
        proc = run([str(path), "--version"], quiet=True, check=False, timeout=30)
    except Exception:
        return False
    return proc.returncode == 0 and "cloudflared" in (proc.stdout or "").lower()


def _cloudflared_valid(path):
    try:
        path = Path(path)
        if not path.is_file() or path.stat().st_size < 1024 * 1024:
            return False
        with path.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                return False
    except OSError:
        return False
    return _cloudflared_runs(path)


def ensure_cloudflared_bin():
    """Descarga cloudflared en temporal, valida ejecutable y renombra atomico."""
    if _cloudflared_valid(CLOUDFLARED_BIN):
        return CLOUDFLARED_BIN
    try:
        Path(CLOUDFLARED_BIN).unlink(missing_ok=True)
    except OSError:
        pass
    work = Path(CLOUDFLARED_BIN).parent
    work.mkdir(parents=True, exist_ok=True)
    tmp = Path(CLOUDFLARED_BIN).with_name(Path(CLOUDFLARED_BIN).name + f".tmp-{os.getpid()}")
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    log("Descargando cloudflared (tunel alternativo)...")
    try:
        with Heartbeat("Descargando cloudflared"):
            run(["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "3",
                 "--connect-timeout", "20", "-sS", "-o", str(tmp), CLOUDFLARED_URL],
                quiet=True, timeout=600)
        try:
            tmp.chmod(tmp.stat().st_mode | 0o111)
        except OSError:
            pass
        if not _cloudflared_valid(tmp):
            raise RuntimeError("La descarga de cloudflared no produjo un binario valido.")
        os.replace(str(tmp), str(CLOUDFLARED_BIN))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        CLOUDFLARED_BIN.chmod(CLOUDFLARED_BIN.stat().st_mode | 0o111)
    except OSError:
        pass
    return CLOUDFLARED_BIN


def action_cloudflared(params):
    state = read_json(STATE_PATH)
    if not isinstance(state, dict):
        raise RuntimeError("No hay ningun servidor remoto en marcha.")
    port = int(state["config"]["port"])
    api_key = str(state["config"].get("api_key") or "")
    cf_pid = state.get("cloudflared_pid")
    old_url = state.get("tunnel_url")
    if cf_pid and pid_alive(cf_pid) and old_url:
        for attempt in range(3):
            if _url_works(old_url, api_key):
                log(f"cloudflared ya esta en marcha: {old_url}")
                return {"action": "cloudflared", "reused": True, "tunnel_url": old_url, "port": port}
            if attempt < 2:
                time.sleep(0.5)
    if cf_pid and pid_alive(cf_pid):
        terminate_pid(cf_pid, "cloudflared")
        state["cloudflared_pid"] = None
        state["tunnel_url"] = None
        write_json(STATE_PATH, state)

    ensure_cloudflared_bin()

    log(f"Abriendo tunel Cloudflare hacia http://127.0.0.1:{port} ...")
    prepare_log(TUNNEL_LOG)
    proc = subprocess.Popen(
        [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--protocol", "http2",
         "--http-host-header", f"localhost:{port}", "--url", f"http://127.0.0.1:{port}"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    start_log_pump(proc, TUNNEL_LOG)
    reap_async(proc)
    try:
        deadline = time.monotonic() + 60
        tunnel_url = None
        last_note = 0.0
        while time.monotonic() < deadline:
            if not pid_alive(proc.pid):
                raise RuntimeError("cloudflared termino antes de publicar una URL.\n" + tail_file(TUNNEL_LOG, 25))
            tunnel_url = _cloudflared_url()
            if tunnel_url:
                break
            now = time.monotonic()
            if now - last_note >= 10:
                log(f"  esperando la URL de cloudflared... ({int(60 - (deadline - now))} s)")
                last_note = now
            time.sleep(0.7)
        if not tunnel_url:
            raise RuntimeError("cloudflared no publico una URL en 60 s.\n" + tail_file(TUNNEL_LOG, 25))
        state["cloudflared_pid"] = proc.pid
        state["tunnel_url"] = tunnel_url
        write_json(STATE_PATH, state)
    except BaseException:
        try:
            terminate_pid(proc.pid, "cloudflared")
        finally:
            state["cloudflared_pid"] = None
            state["tunnel_url"] = None
            try:
                write_json(STATE_PATH, state)
            except Exception:
                pass
        raise
    log(f"Tunel Cloudflare listo: {tunnel_url}")
    return {"action": "cloudflared", "reused": False, "tunnel_url": tunnel_url, "port": port}


# ---------------------------------------------------------------------------
# status / logs / stop
# ---------------------------------------------------------------------------

def vm_resources():
    resources = {}
    try:
        memory = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                memory[key] = int(value.split()[0])
        total = memory["MemTotal"]
        available = memory["MemAvailable"]
        resources.update(ram_total=total * 1024, ram_used=(total - available) * 1024)
    except (OSError, KeyError, ValueError, IndexError):
        pass
    try:
        disk = shutil.disk_usage("/content")
        resources.update(disk_total=disk.total, disk_used=disk.used)
    except OSError:
        pass
    try:
        uptime = Path("/proc/uptime").read_text(encoding="utf-8").split()[0]
        resources["uptime_seconds"] = int(float(uptime))
    except (OSError, ValueError, IndexError):
        pass
    return resources


def action_status(params):
    gpu = None
    gpu_error = None
    try:
        gpu = detect_gpu(timeout=STATUS_GPU_TIMEOUT)
    except Exception as exc:
        gpu_error = str(exc)
    state = read_json(STATE_PATH)
    if not isinstance(state, dict):
        state = {}
    cfg = state.get("config") or {}
    port = int(cfg.get("port") or params.get("port") or 8090)
    api_key = str(cfg.get("api_key") or params.get("api_key") or "")
    alive, health_status, _body = server_health(port, timeout=STATUS_HEALTH_TIMEOUT)
    ids = served_model_ids(port, api_key, timeout=STATUS_MODELS_TIMEOUT) if alive else []
    return {
        **vm_resources(),
        "action": "status",
        "gpu_name": gpu["name"] if gpu else None,
        "compute_capability": gpu.get("compute_capability", "") if gpu else "",
        "backend": cfg.get("backend", "llamacpp"),
        "format": cfg.get("format", "gguf"),
        "vram_gib": round(gpu["vram_mib"] / 1024.0, 1) if gpu else None,
        "gpu_error": gpu_error,
        "temperature": gpu["temperature"] if gpu else None,
        "utilization": gpu["utilization"] if gpu else None,
        "free_gib": round(gpu["vram_free_mib"] / 1024, 2) if gpu else None,
        "server_running": bool(alive and state.get("pid") and pid_alive(state.get("pid"))),
        "health_status": health_status,
        "model_ids": ids,
        "context": served_context(port, api_key, cfg.get("context"),
                                  timeout=STATUS_PROPS_TIMEOUT) if alive else None,
        "server_pid": state.get("pid"),
        "cloudflared_running": bool(state.get("cloudflared_pid") and pid_alive(state.get("cloudflared_pid"))),
        "tunnel_url": state.get("tunnel_url"),
    }


def tail_log_rotated(path, lines=40):
    """Ultimas lineas juntando el log actual y su copia rotada .1."""
    current = read_text(path).splitlines()
    if len(current) < lines:
        previous = read_text(str(path) + ".1").splitlines()
        rows = (previous + current)[-lines:]
    else:
        rows = current[-lines:]
    return "\n".join(rows) or "(sin salida)"


def action_logs(params):
    lines = int(params.get("lines") or 80)
    log(f"===== server.log (ultimas {lines} lineas) =====")
    state = read_json(STATE_PATH) or {}
    secret = (state.get("config") or {}).get("api_key", "")
    print(redact(tail_log_rotated(SERVER_LOG, lines), [secret]), flush=True)
    if Path(TUNNEL_LOG).exists() or Path(str(TUNNEL_LOG) + ".1").exists():
        log("===== cloudflared.log (ultimas 40 lineas) =====")
        print(tail_log_rotated(TUNNEL_LOG, 40), flush=True)
    return {"action": "logs", "lines": lines}


def action_stop(params):
    stop_server()
    try:
        TUNNEL_STATE.unlink(missing_ok=True)
    except OSError:
        pass
    return {"action": "stop", "stopped": True}


# ---------------------------------------------------------------------------
# Entrada
# ---------------------------------------------------------------------------

def main():
    params = globals().get("PARAMS") or {}
    action = params.get("action") or "bootstrap"
    try:
        if action == "bootstrap":
            result = action_bootstrap(params)
        elif action == "cloudflared":
            result = action_cloudflared(params)
        elif action == "status":
            result = action_status(params)
        elif action == "logs":
            result = action_logs(params)
        elif action == "stop":
            result = action_stop(params)
        else:
            raise RuntimeError(f"Accion remota desconocida: {action!r}")
        emit_result(result, ok=True)
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        message = str(exc) or exc.__class__.__name__
        # No relanzamos como SystemExit: en Jupyter/IPython eso ensucia la
        # salida con un traceback de ultratb. El orquestador detecta ok=false.
        log("ERROR: " + message.replace("\n", "\n[colab-t3] "))
        emit_result({"action": action, "error": message}, ok=False)


if __name__ == "__main__":
    main()
