"""Agente remoto de Colab Bridge (multimotor). Se ejecuta en el kernel de Colab con:

    colab exec -s SESION --timeout 0 -f <archivo>

El orquestador local antepone una linea `PARAMS = json.loads(...)`. Acciones:
bootstrap, cloudflared, status, logs y stop.

Solo usa la biblioteca estandar; instala `huggingface_hub[hf_xet]` si falta.
Los motores Safetensors (vLLM / fork Mistral) se instalan solo en esta VM y
solo cuando el modelo elegido los necesita. Nunca trust_remote_code.
"""

import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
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
API_KEY_FILE = WORK / ".api-key"
AGENT_LOCK = WORK / ".agent.lock"
RESULT_PREFIX = "COLAT3_RESULT="
MAX_HTTP_RESPONSE = 4 * 1024 * 1024
MAX_LOG_LINES = 2000
KNOWN_SECRETS = set()

# --- Multimotor (espejo de backends.py; test de paridad) ---------------------
MISTRAL_FORK_REPO = "https://github.com/mistral/Mistral5-NemoChonk-Preview.git"
MISTRAL_FORK_WHEEL_COMMIT = "5443de9e975463966b139b7d0432f074b3f0cfc2"
# vLLM 0.35.0: ultima version de PyPI que declara torch==2.14.0 y
# flashinfer-python==0.7.6.post1 (consultado 2026-12-19).
VLLM_VERSION = "0.35.0"
BACKEND_COMPUTE_CAPABILITIES = {"vllm-mistral-fork": ((9, 0), (10, 0), (10, 3))}
BACKEND_MIN_VRAM_GIB = {"vllm-mistral-fork": 70.0}
KNOWN_GPU_CC = {"T4": (7, 5), "L4": (8, 9), "A100": (8, 0), "H100": (9, 0),
                "H200": (9, 0), "G4": (12, 0), "B200": (10, 0), "GB200": (10, 0)}
SAFE_MODEL_FILE_RE = re.compile(
    r"[\w.+/-]+\.(safetensors|json|txt|model|jinja)$", re.I)
SAFE_GGUF_FILE_RE = re.compile(r"[\w.+/-]+\.gguf$", re.I)
SAFE_REPO_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
SAFE_ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
SAFE_TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")

CUDA_FLAVOR = "ubuntu-cuda-12.8-x64"
CLOUDFLARED_VERSION = "2026.12.2"
# SHA-256 publicado en el cuerpo de la release oficial de cloudflared
# (https://github.com/cloudflare/cloudflared/releases/tag/2026.12.2,
# seccion "SHA256 Checksums"), asset cloudflared-linux-amd64.
CLOUDFLARED_SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"
CLOUDFLARED_URL = (
    f"https://github.com/cloudflare/cloudflared/releases/download/"
    f"{CLOUDFLARED_VERSION}/cloudflared-linux-amd64"
)
# SHA-256 de los assets de la release b13335 de ggml-org/llama.cpp segun el
# campo "digest" de la API de releases de GitHub (consultado 2026-12-19).
LLAMA_ASSET_SHA256 = {
    "b13335": {
        "llama-b13335-bin-ubuntu-cuda-12.8-x64.tar.gz":
            "ca21ad63f9d1a5120407c9f060584abb3f1dedfee7a6ce32ee085edbe62fea99",
        "cudart-llama-b13335-bin-ubuntu-cuda-12.8-x64.tar.gz":
            "c4c6115f122d5561d489e3cbfcf36c63446d1795670d3d69a9cdc86b9ce60f3e",
    },
}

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

def remember_secrets(*values):
    for value in values:
        if value:
            KNOWN_SECRETS.add(str(value))


def redact(text, secrets=()):
    out = str(text or "")
    for secret in list(secrets) + list(KNOWN_SECRETS):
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
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                    dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        os.replace(tmp_name, str(path))
        tmp_name = None
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        if os.name != "nt":
            try:
                dir_fd = os.open(str(path.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


_LOCK_STATE = threading.local()


def _thread_locks():
    depths = getattr(_LOCK_STATE, "depths", None)
    if depths is None:
        depths = {}
        _LOCK_STATE.depths = depths
    return depths


LOCK_MAX_AGE = 24 * 3600


def _lock_snapshot(path):
    try:
        raw = Path(path).read_text(encoding="ascii", errors="ignore").strip()
        mtime = Path(path).stat().st_mtime
    except OSError:
        return None
    parts = raw.split(":")
    pid = None
    created = None
    if parts and parts[0].isdigit():
        try:
            pid = int(parts[0])
        except ValueError:
            pid = None
    if len(parts) >= 4:
        try:
            created = float(parts[3])
        except ValueError:
            created = None
    if created is None:
        created = mtime
    else:
        created = min(created, mtime)
    return raw, pid, created


def _lock_is_stale(path):
    snapshot = _lock_snapshot(path)
    if snapshot is None:
        return False
    raw, pid, created = snapshot
    if created is not None and time.time() - created > LOCK_MAX_AGE:
        return True
    if pid is None:
        return bool(raw) or (created is not None and time.time() - created > 5)
    if pid == os.getpid():
        return False
    return not pid_alive(pid)


def _try_break_stale_lock(path):
    snapshot = _lock_snapshot(path)
    if snapshot is None:
        return False
    raw, _pid, _created = snapshot
    if not _lock_is_stale(path):
        return False
    claim = path.with_name(
        f"{path.name}.stale.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}")
    try:
        os.rename(str(path), str(claim))
    except OSError:
        return False
    try:
        try:
            moved = claim.read_text(encoding="ascii", errors="ignore").strip()
        except OSError:
            return False
        if moved != raw:
            # Se renombro un lock nuevo por una carrera; restaurarlo sin pisar otro.
            try:
                if not path.exists():
                    os.rename(str(claim), str(path))
                    claim = None
            except OSError:
                pass
            return False
        try:
            claim.unlink(missing_ok=True)
            claim = None
        except OSError:
            pass
        return True
    finally:
        if claim is not None:
            if not path.exists():
                try:
                    os.rename(str(claim), str(path))
                    claim = None
                except OSError:
                    pass
            # Si no se pudo restaurar, se deja el claim en disco; borrarlo
            # destruiria el token de otro proceso.


@contextlib.contextmanager
def file_lock(path, timeout=5.0):
    """Lockfile exclusivo y reentrante por hilo dentro del mismo proceso."""
    path = Path(path)
    key = str(path.resolve(strict=False))
    depths = _thread_locks()
    if depths.get(key):
        depths[key] += 1
        try:
            yield
        finally:
            depths[key] -= 1
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}:{threading.get_ident()}:{secrets.token_hex(8)}:{time.time():.6f}"
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.write(fd, token.encode("ascii"))
            finally:
                os.close(fd)
            break
        except FileExistsError:
            if _try_break_stale_lock(path):
                continue
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Otra operacion remota en curso; reintenta cuando termine. "
                    f"Bloqueo: {path}")
            time.sleep(0.05)
    depths[key] = 1
    try:
        yield
    finally:
        depths.pop(key, None)
        try:
            if path.read_text(encoding="ascii", errors="ignore").strip() == token:
                path.unlink()
        except OSError:
            pass


def action_lock():
    return file_lock(AGENT_LOCK, timeout=1.0)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def tail_file(path, lines=40):
    try:
        lines = int(lines)
    except (TypeError, ValueError):
        lines = 40
    lines = max(1, min(lines, MAX_LOG_LINES))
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


def run(cmd, env=None, cwd=None, check=True, quiet=False, timeout=None, secrets=()):
    proc = subprocess.run(
        [str(c) for c in cmd],
        env=env,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    known = list(secrets)
    if not quiet and (proc.stdout or "").strip():
        print(redact(proc.stdout.rstrip(), known), flush=True)
    if check and proc.returncode != 0:
        tail = redact("\n".join((proc.stdout or "").strip().splitlines()[-8:]), known)
        raise RuntimeError(
            f"fallo `{Path(str(cmd[0])).name}` (codigo {proc.returncode})"
            + (f":\n{tail}" if tail else "")
        )
    return proc


def validate_repo(repo):
    value = str(repo or "")
    if (not SAFE_REPO_RE.fullmatch(value) or ".." in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise RuntimeError(
            f"Repositorio no permitido: {value!r}. Usa el formato organizacion/modelo.")
    return value


def validate_filename(filename, fmt="gguf"):
    value = str(filename or "")
    pattern = SAFE_MODEL_FILE_RE if fmt == "safetensors" else SAFE_GGUF_FILE_RE
    if (not pattern.fullmatch(value) or value.startswith(("/", "-", "."))
            or ".." in value or "\\" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise RuntimeError(f"Archivo no permitido: {value!r}.")
    return value


def validate_api_key(api_key):
    value = str(api_key or "")
    if (not value or len(value) > 512
            or any(ch.isspace() or ord(ch) < 32 for ch in value)):
        raise RuntimeError("API key vacia o no valida.")
    return value


def _http_url(url):
    try:
        parts = urllib.parse.urlsplit(str(url))
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname)


def _is_trycloudflare_url(url):
    try:
        parts = urllib.parse.urlsplit(str(url))
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return (parts.scheme == "https" and not parts.username and not parts.password
            and bool(re.fullmatch(r"[a-z0-9-]+\.trycloudflare\.com", host)))


def _trusted_url(url):
    try:
        parts = urllib.parse.urlsplit(str(url))
    except ValueError:
        return False
    if parts.username or parts.password:
        return False
    host = (parts.hostname or "").lower()
    if parts.scheme == "https" and re.fullmatch(r"[a-z0-9-]+\.trycloudflare\.com", host):
        return True
    return parts.scheme == "http" and host in ("127.0.0.1", "localhost", "::1")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _trusted_url(newurl):
            return None
        old_scheme = urllib.parse.urlsplit(req.full_url).scheme
        if old_scheme == "https" and urllib.parse.urlsplit(newurl).scheme != "https":
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_bounded(resp, deadline):
    chunks = []
    total = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("tiempo total agotado")
        try:
            sock = resp.fp.raw._sock
            sock.settimeout(max(0.05, remaining))
        except Exception:
            pass
        chunk = resp.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_HTTP_RESPONSE:
            raise ValueError("respuesta HTTP demasiado grande")
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8", "replace")


def http_json(url, api_key=None, timeout=6, method="GET", payload=None):
    """Peticion HTTP local. Devuelve (status|None, body|None, raw)."""
    if api_key and not _trusted_url(url):
        return None, None, "Endpoint no permitido para enviar la API key."
    headers = {}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    if api_key:
        # La clave pertenece al endpoint original, nunca al destino de una redirección.
        req.add_unredirected_header("Authorization", "Bearer " + api_key)
    handlers = [_SafeRedirectHandler()]
    if "127.0.0.1" in url or "localhost" in url:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    deadline = time.monotonic() + max(0.05, float(timeout))
    try:
        with opener.open(req, timeout=max(0.05, float(timeout))) as resp:
            if time.monotonic() > deadline:
                raise TimeoutError("tiempo total agotado")
            raw = _read_bounded(resp, deadline)
            try:
                body = json.loads(raw) if raw.strip() else None
            except ValueError:
                body = None
            return resp.status, body, raw
    except urllib.error.HTTPError as exc:
        if time.monotonic() > deadline:
            return None, None, "tiempo total agotado"
        try:
            raw = _read_bounded(exc, deadline)
        except Exception:
            raw = ""
        try:
            body = json.loads(raw) if raw.strip() else None
        except ValueError:
            body = None
        return exc.code, body, raw
    except Exception as exc:
        return None, None, redact(str(exc))


def server_health(port):
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/health", timeout=4)
    return status == 200, status, body


def served_model_ids(port, api_key):
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/v1/models", api_key, timeout=8)
    ids = []
    if status == 200 and isinstance(body, dict):
        for item in body.get("data") or []:
            if isinstance(item, dict) and item.get("id"):
                ids.append(str(item["id"]))
    return ids


def served_context(port, api_key, fallback):
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/props", api_key, timeout=8)
    if status == 200 and isinstance(body, dict):
        dgs = body.get("default_generation_settings")
        if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), int) and dgs["n_ctx"] > 0:
            return dgs["n_ctx"]
        if isinstance(body.get("n_ctx"), int) and body["n_ctx"] > 0:
            return body["n_ctx"]
    return fallback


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


def _proc_starttime(pid):
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
        fields = stat.rsplit(")", 1)[1].split()
        return fields[19]
    except (OSError, IndexError, ValueError):
        return None


def _proc_cmdline(pid):
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


def process_identity(pid):
    if not pid_alive(pid):
        return None
    cmdline = _proc_cmdline(pid)
    start = _proc_starttime(pid)
    if not cmdline and start is None:
        return None
    return {"pid": int(pid), "starttime": start, "cmdline": cmdline[:1000]}


def pid_matches(pid, identity=None, markers=()):
    if not pid_alive(pid):
        return False
    info = process_identity(pid)
    if info is None:
        return False
    cmdline = info.get("cmdline", "")
    if identity:
        expected_start = identity.get("starttime")
        actual_start = info.get("starttime")
        if expected_start and actual_start:
            if expected_start != actual_start:
                return False
            if markers and not any(m in cmdline for m in markers):
                return False
            return True
        # El fallback por cmdline solo vale si falta starttime en un lado.
        expected_cmd = identity.get("cmdline") or ""
        if expected_cmd and cmdline == expected_cmd:
            if markers and not any(m in cmdline for m in markers):
                return False
            return True
        return False
    if markers:
        return any(m in cmdline for m in markers)
    return False


def _signal_pid(pid, sig):
    try:
        same_group = os.getpgid(int(pid)) == int(pid)
    except OSError:
        same_group = False
    if same_group:
        try:
            os.killpg(int(pid), sig)
            return
        except OSError:
            pass
    try:
        os.kill(int(pid), sig)
    except OSError:
        pass


SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)


def terminate_pid(pid, label, identity=None, markers=(), grace=15):
    """Detiene solo el proceso verificado. True si ya no queda el proceso."""
    if not pid_alive(pid):
        return True
    if not pid_matches(pid, identity, markers):
        log(f"No se detiene {label} (PID {pid}): la identidad del proceso no coincide.")
        return True
    log(f"Deteniendo {label} (PID {pid})...")
    _signal_pid(pid, signal.SIGTERM)
    deadline = time.time() + grace
    while time.time() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.3)
    _signal_pid(pid, SIGKILL)
    deadline = time.time() + 5
    while time.time() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.2)
    return not pid_alive(pid)


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", int(port))) == 0


# ---------------------------------------------------------------------------
# GPU y contexto
# ---------------------------------------------------------------------------

def detect_gpu():
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi no existe: la sesion de Colab no tiene GPU.")
    try:
        proc = run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"],
            quiet=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("nvidia-smi no respondio en 30 s.")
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
    raw_requested = params.get("context")
    try:
        requested = int(raw_requested or 0)
    except (TypeError, ValueError):
        raise RuntimeError("context no valido.")
    if requested < 0:
        raise RuntimeError("context no puede ser negativo.")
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
    try:
        output = int(requested_output or 16384)
    except (TypeError, ValueError):
        raise RuntimeError("output no valido.")
    if output < 0:
        raise RuntimeError("output no puede ser negativo.")
    if output == 0:
        output = 16384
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
    if not SAFE_TAG_RE.fullmatch(tag):
        raise RuntimeError(f"Release de llama.cpp no valida: {tag!r}.")
    hashes = LLAMA_ASSET_SHA256.get(tag)
    if not hashes:
        raise RuntimeError(
            f"Release de llama.cpp no fijada: {tag!r}. Este cliente solo admite "
            "releases con SHA-256 conocido.")
    tag_dir = WORK / f"llama-{tag}"
    server = find_llama_server(tag_dir)
    # llama-server alone can be left behind when the CUDA download fails.
    for filename, label in llama_assets(tag):
        expected_hash = hashes.get(filename)
        if not expected_hash:
            raise RuntimeError(f"Sin SHA-256 fijado para {filename}.")
        complete = tag_dir / f".{filename}.complete"
        if complete.is_file() and server is not None:
            try:
                marker_ok = complete.read_text(encoding="ascii").strip() == expected_hash.lower()
            except OSError:
                marker_ok = False
            if marker_ok:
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
        actual_hash = sha256_file(archive).lower()
        if actual_hash != expected_hash.lower():
            try:
                archive.unlink()
            except OSError:
                pass
            raise RuntimeError(
                f"SHA-256 no coincide para {filename}: esperado {expected_hash}, "
                f"obtenido {actual_hash}.")
        log(f"Extrayendo {filename}...")
        run(["tar", "-xzf", archive, "-C", tag_dir], timeout=300)
        try:
            archive.unlink()
        except OSError:
            pass
        complete.write_text(expected_hash.lower(), encoding="ascii")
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
    repo = validate_repo(repo)
    filename = validate_filename(filename, "gguf")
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
    stop = threading.Event()
    started = time.time()

    def beat():
        while not stop.wait(2):
            try:
                partial = sum(f.stat().st_size for f in folder.rglob("*.incomplete"))
            except OSError:
                continue
            log(f"TRANSFER_GIB={partial / 1024**3:.2f}")
            log(f"Descargando {filename}... ({int(time.time() - started)} s)")

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    log(f"Descargando {repo} :: {filename} (se reanuda si ya existe)...")
    try:
        token = os.environ.get("HF_TOKEN")
        extra = {"token": token} if token else {}
        path = Path(hub.hf_hub_download(repo_id=str(repo), filename=filename,
                                        local_dir=str(folder), **extra))
    finally:
        stop.set()
    if not path.is_file() or path.stat().st_size < 1024 * 1024:
        raise RuntimeError(f"La descarga de {filename} no produjo un archivo valido.")
    log(f"Listo: {filename} ({path.stat().st_size / 1024**3:.2f} GiB, {int(time.time() - started)} s)")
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


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_expected(files, sizes, hashes):
    files = list(files or [])
    sizes = list(sizes or [])
    hashes = [str(h or "").lower() for h in (hashes or [])]
    if sizes and len(sizes) != len(files):
        raise RuntimeError("El manifiesto de tamanos Safetensors no coincide con los archivos.")
    if hashes and len(hashes) != len(files):
        raise RuntimeError("El manifiesto de hashes Safetensors no coincide con los archivos.")
    for value in sizes:
        if type(value) is not int or value <= 0:
            raise RuntimeError("Tamano esperado Safetensors no valido.")
    for value in hashes:
        if value and not re.fullmatch(r"[0-9a-f]{64}", value):
            raise RuntimeError("Hash esperado Safetensors no valido.")
    return sizes, hashes


def safetensors_cached(folder, files, sizes=None, hashes=None):
    folder = Path(folder)
    files = [str(f) for f in files or []]
    sizes, hashes = _normalize_expected(files, sizes, hashes)
    for index, filename in enumerate(files):
        path = folder / filename
        if not path.is_file():
            return False
        try:
            actual = path.stat().st_size
        except OSError:
            return False
        if actual <= 0:
            return False
        if sizes:
            if actual != sizes[index]:
                return False
        elif filename.lower().endswith(".safetensors") and actual < 1024 * 1024:
            return False
        if hashes and hashes[index]:
            try:
                if _sha256_file(path) != hashes[index]:
                    return False
            except OSError:
                return False
    return True


def ensure_safetensors(repo, files, download_gib=0, sizes=None, hashes=None, verified=False):
    """Descarga HF -> VM (nunca via PC local), con reanudacion y progreso.

    Solo los archivos necesarios (allow_patterns); si ya estan completos en
    la VM o en Drive se reutilizan sin descargar duplicados.
    """
    repo = validate_repo(repo)
    files = validate_model_files(files)
    sizes, hashes = _normalize_expected(files, sizes, hashes)
    folder = MODELS / str(repo)
    if verified and safetensors_cached(folder, files, sizes):
        log(f"Reutilizando modelo Safetensors ya descargado: {repo}")
        return folder
    if safetensors_cached(folder, files, sizes, hashes):
        log(f"Reutilizando modelo Safetensors ya descargado: {repo}")
        return folder
    hub = ensure_hf_hub()
    try:
        hub.utils.disable_progress_bars()
    except Exception:
        pass
    folder.mkdir(parents=True, exist_ok=True)
    total = float(download_gib or 0) * 1024**3
    stop = threading.Event()
    started = time.time()
    last = [0, started]

    def downloaded_bytes():
        try:
            return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
        except OSError:
            return 0

    def beat():
        while not stop.wait(5):
            done = downloaded_bytes()
            now = time.time()
            speed = max(0.0, (done - last[0]) / max(1.0, now - last[1]))
            last[0], last[1] = done, now
            log(f"TRANSFER_GIB={done / 1024**3:.2f}")
            percent = f" · {min(99, int(100 * done / total))}%" if total else ""
            log(f"Descargando {repo} en la VM: {done / 1024**3:.2f} GiB{percent} · "
                f"{speed / 1024**2:.1f} MiB/s · {int(now - started)} s")

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    log(f"Descargando {repo} directamente de Hugging Face a la VM "
        f"({len(files)} archivos, se reanuda si ya existe)...")
    try:
        token = os.environ.get("HF_TOKEN")
        extra = {"token": token} if token else {}
        hub.snapshot_download(repo_id=str(repo), local_dir=str(folder),
                              allow_patterns=files, **extra)
    finally:
        stop.set()
    if not safetensors_cached(folder, files, sizes, hashes):
        raise RuntimeError("La descarga Safetensors no produjo todos los archivos "
                           "necesarios o no coinciden su tamano/hash; reintenta para reanudarla.")
    log(f"Listo: {repo} ({downloaded_bytes() / 1024**3:.2f} GiB, "
        f"{int(time.time() - started)} s)")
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
        ["git", "clone", "--filter=blob:none", "--no-checkout", MISTRAL_FORK_REPO, target],
        ["git", "-C", target, "fetch", "--depth", "1", "origin",
         MISTRAL_FORK_WHEEL_COMMIT],
        ["git", "-C", target, "checkout", "--detach", MISTRAL_FORK_WHEEL_COMMIT],
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
         "setuptools>=78.1.1,<81.0.0", "setuptools-rust>=1.9.0,<1.14",
         "mistral-common>=2.0.0rc1"],
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
         "-e", target, "--no-build-isolation"],
    ]


def ensure_vllm(backend):
    """Instala el motor solo en la VM y solo cuando hace falta."""
    marker = WORK / f".backend-{backend}.json"
    marker_data = read_json(marker)
    bin_path = shutil.which("vllm")
    bin_hash = ""
    if bin_path and Path(bin_path).is_file():
        try:
            bin_hash = sha256_file(bin_path)
        except OSError:
            bin_hash = ""
    if (bin_path and bin_hash and isinstance(marker_data, dict)
            and marker_data.get("backend") == backend
            and marker_data.get("vllm_bin_sha256") == bin_hash
            and (backend != "vllm-mistral-fork"
                 or marker_data.get("wheel_commit") == MISTRAL_FORK_WHEEL_COMMIT)
            and (backend != "vllm"
                 or marker_data.get("vllm_version") == VLLM_VERSION)):
        log(f"Motor {backend} ya instalado en la VM; se reutiliza.")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if backend == "vllm-mistral-fork":
        log("Instalando el fork oficial de vLLM de Mistral en la VM "
            "(commit fijado, puede tardar varios minutos)...")
        commands = mistral_fork_install_commands(WORK)
        env = dict(os.environ, VLLM_USE_PRECOMPILED="1",
                   VLLM_PRECOMPILED_WHEEL_COMMIT=MISTRAL_FORK_WHEEL_COMMIT)
        target = Path(commands[0][-1])
        for command in commands:
            if command[:2] == ["git", "clone"] and (target / ".git").is_dir():
                continue
            with Heartbeat("Instalando vLLM (fork Mistral)"):
                run(command, env=env, timeout=3600)
    elif backend == "vllm":
        log(f"Instalando vLLM {VLLM_VERSION} en la VM (puede tardar varios minutos)...")
        with Heartbeat("Instalando vLLM"):
            run([sys.executable, "-m", "pip", "install", "-q",
                 "--disable-pip-version-check", f"vllm=={VLLM_VERSION}"], timeout=3600)
    else:
        raise RuntimeError(f"Motor Safetensors desconocido: {backend!r}")
    if not shutil.which("vllm"):
        raise RuntimeError(f"La instalacion de {backend} no dejo el comando vllm en PATH.")
    installed_bin = shutil.which("vllm")
    try:
        installed_hash = (sha256_file(installed_bin)
                          if installed_bin and Path(installed_bin).is_file() else "")
    except OSError:
        installed_hash = ""
    write_json(marker, {"backend": backend,
                        "wheel_commit": MISTRAL_FORK_WHEEL_COMMIT
                        if backend == "vllm-mistral-fork" else "",
                        "vllm_version": VLLM_VERSION if backend == "vllm" else "",
                        "vllm_bin_sha256": installed_hash,
                        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def serve_command(backend, model, alias, port, api_key, context):
    """Servidor OpenAI-compatible. Sin trust_remote_code en ningun caso.

    La API key no va en argv: vLLM la lee de VLLM_API_KEY en el entorno.
    """
    if not 1 <= int(port) <= 65535:
        raise RuntimeError(f"Puerto fuera de rango (1-65535): {port}.")
    if int(context) <= 0:
        raise RuntimeError("context debe ser > 0.")
    base = ["vllm", "serve", str(model), "--host", "127.0.0.1",
            "--port", str(int(port)),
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

def gguf_command(server, model_paths, mmproj_path, context, port, api_key, alias,
                 api_key_file=None):
    if not 1 <= int(port) <= 65535:
        raise RuntimeError(f"Puerto fuera de rango (1-65535): {port}.")
    if int(context) <= 0:
        raise RuntimeError("context debe ser > 0.")
    cmd = [str(server), "-m", str(model_paths[0])]
    for shard in model_paths[1:]:
        cmd += ["--shard", str(shard)]
    if mmproj_path is not None:
        cmd += ["--mmproj", str(mmproj_path)]
    key_file = Path(api_key_file) if api_key_file else API_KEY_FILE
    return cmd + [
        "-ngl", "99", "-c", str(context), "--parallel", "1", "--jinja",
        "--no-webui", "--host", "127.0.0.1", "--port", str(port),
        "--alias", alias, "--api-key-file", str(key_file),
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
    ]


def expected_config(params, context):
    context_value = int(context)
    if context_value < 0:
        raise RuntimeError("context no puede ser negativo.")
    port_value = int(params["port"])
    if not 1 <= port_value <= 65535:
        raise RuntimeError(f"Puerto fuera de rango (1-65535): {port_value}.")
    cfg = {
        "repo": params.get("repo", ""),
        "alias": str(params["alias"]),
        "model_file": str(params["model_file"]),
        "mmproj_file": str(params.get("mmproj_file") or ""),
        "context": context_value,
        "port": port_value,
        "api_key": str(params.get("api_key") or ""),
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


def config_hash(cfg):
    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_bootstrap_params(params):
    fmt = str(params.get("format") or "gguf")
    if fmt not in ("gguf", "safetensors"):
        raise RuntimeError(f"Formato desconocido: {fmt!r}.")
    backend = str(params.get("backend") or "llamacpp")
    if backend not in ("llamacpp", "vllm", "vllm-mistral-fork"):
        raise RuntimeError(f"Motor desconocido: {backend!r}.")
    if params.get("repo") is not None:
        validate_repo(params.get("repo"))
    alias = str(params.get("alias") or "")
    if not SAFE_ALIAS_RE.fullmatch(alias):
        raise RuntimeError(f"Alias no valido: {alias!r}.")
    raw_port = params.get("port")
    try:
        port = 8090 if raw_port in (None, "") else int(raw_port)
    except (TypeError, ValueError):
        raise RuntimeError("Puerto no valido.")
    if not 1 <= port <= 65535:
        raise RuntimeError(f"Puerto fuera de rango (1-65535): {port}.")
    try:
        context = int(params.get("context") or 0)
    except (TypeError, ValueError):
        raise RuntimeError("context no valido.")
    if context < 0:
        raise RuntimeError("context no puede ser negativo.")
    raw_output = params.get("output")
    if raw_output not in (None, ""):
        try:
            output = int(raw_output)
        except (TypeError, ValueError):
            raise RuntimeError("output no valido.")
        if output < 0:
            raise RuntimeError("output no puede ser negativo.")
    if fmt == "safetensors":
        validate_model_files(params.get("model_files") or [])
        if params.get("model_file"):
            validate_filename(params["model_file"], "safetensors")
    else:
        validate_filename(params.get("model_file"), "gguf")
        if params.get("mmproj_file"):
            validate_filename(params["mmproj_file"], "gguf")
        for filename in params.get("model_files") or []:
            validate_filename(filename, "gguf")
        tag = str(params.get("llama_tag") or "b13335")
        if not SAFE_TAG_RE.fullmatch(tag) or tag not in LLAMA_ASSET_SHA256:
            raise RuntimeError(
                f"Release de llama.cpp no fijada: {tag!r}.")
    if "api_key" in params and params.get("api_key") is not None:
        validate_api_key(params.get("api_key"))
    return params

def gguf_files_for(cfg):
    """Archivos del modelo GGUF (principal + shards); nunca incluye mmproj."""
    return [cfg["model_file"]] + [f for f in cfg.get("model_files") or []
                                  if f != cfg["model_file"]]


def disk_files_for(cfg):
    """Archivos a tener en cuenta para cache/espacio (incluye mmproj aparte)."""
    files = gguf_files_for(cfg)
    mmproj = cfg.get("mmproj_file")
    if mmproj and mmproj not in files:
        files.append(mmproj)
    return files


def engine_env():
    """Entorno del motor sin credenciales HF (solo hacen falta para descargar)."""
    env = dict(os.environ)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(key, None)
    return env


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
        "api_key": cfg.get("api_key", ""),
        "instance_id": state.get("instance_id"),
        "config_hash": state.get("config_hash"),
    }


def wait_ready(pid, port, api_key, alias, timeout, describe=False):
    started = time.time()
    last_note = 0.0
    while time.time() - started < timeout:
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
        now = time.time()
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
    stopped = True
    cloudflared_failed = False
    if isinstance(state, dict):
        cf_pid = state.get("cloudflared_pid")
        if cf_pid and pid_alive(cf_pid):
            if not terminate_pid(cf_pid, "cloudflared",
                                 state.get("cloudflared_identity"),
                                 ("cloudflared",)):
                stopped = False
                cloudflared_failed = True
        pid = state.get("pid")
        if pid and pid_alive(pid):
            backend = str(((state.get("config") or {}).get("backend")
                           or "llamacpp"))
            markers = ("llama-server",) if backend == "llamacpp" else ("vllm",)
            if not terminate_pid(pid, "servidor del modelo",
                                 state.get("pid_identity"), markers):
                stopped = False
    if not stopped:
        message = ("No se pudo detener el servidor o el tunel remoto; se conserva el estado.")
        if cloudflared_failed:
            message += " El tunel publico de cloudflared puede seguir activo."
        raise RuntimeError(message)
    try:
        STATE_PATH.unlink(missing_ok=True)
        API_KEY_FILE.unlink(missing_ok=True)
    except OSError:
        pass
    return True


def write_api_key_file(api_key):
    WORK.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(API_KEY_FILE), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(str(api_key) + "\n")
    try:
        os.chmod(API_KEY_FILE, 0o600)
    except OSError:
        pass


def action_bootstrap(params):
    global MODELS
    validate_bootstrap_params(params)
    if params.get("drive"):
        drive = Path("/content/drive/MyDrive")
        if not drive.is_dir() or not os.path.ismount("/content/drive"):
            raise RuntimeError("Monta Google Drive en esta VM desde Colab o desactiva la caché de Drive.")
        MODELS = drive / "ColabBridge" / "models"
        MODELS.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    gpu = detect_gpu()
    log(f"GPU: {gpu['name']} | VRAM: {gpu['vram_mib'] / 1024:.1f} GiB "
        f"(libre {gpu.get('vram_free_mib', 0) / 1024:.1f}) | driver {gpu['driver']} "
        f"| CC {gpu.get('compute_capability') or '?'}")
    backend = str(params.get("backend") or "llamacpp")
    safetensors = str(params.get("format") or "gguf") == "safetensors"
    context = resolve_context(params, gpu)  # gating GPU antes de descargar
    if safetensors:
        check_backend_env(backend)
    output = resolve_output(params.get("output"), context)
    base_params = dict(params)
    base_params["api_key"] = ""
    cfg_base = expected_config(base_params, context)
    port = cfg_base["port"]
    alias = cfg_base["alias"]
    raw_key = params.get("api_key")
    requested_key = str(raw_key) if raw_key not in (None, "") else None
    rotate_key = bool(params.get("rotate_key"))
    expected_instance = (params.get("_expected_instance_id")
                         or params.get("expected_instance_id"))
    tunnel_mode = str(params.get("tunnel_mode") or "ssh")

    # 1) Reutilizar un servidor ya levantado con esta misma configuracion,
    #    instancia y proceso verificados.
    old = read_json(STATE_PATH)
    if expected_instance and isinstance(old, dict) and old:
        if str(old.get("instance_id") or "") != str(expected_instance):
            raise RuntimeError(
                "El servidor remoto no coincide con la instancia esperada; "
                "si reiniciaste la VM o el servidor, repite con --restart.")
    if tunnel_mode != "cloudflared" and isinstance(old, dict):
        old_url = old.get("tunnel_url")
        if old.get("cloudflared_pid") or (old_url and _is_trycloudflare_url(old_url)):
            # No declarar un endpoint privado si quedo un tunel publico vivo:
            # se detiene en stop_server(old) y se rota la clave.
            rotate_key = True
    if (not params.get("restart") and not rotate_key
            and isinstance(old, dict) and isinstance(old.get("config"), dict)):
        old_cfg = dict(old["config"])
        old_key = str(old_cfg.pop("api_key", "") or "")
        base_cfg = dict(cfg_base)
        base_cfg.pop("api_key", None)
        cfg_ok = old_cfg == base_cfg and bool(old_key)
        instance_ok = bool(old.get("instance_id")) and (
            old.get("config_hash") == config_hash(old["config"]))
        process_ok = bool(old.get("pid")) and pid_alive(old.get("pid")) and pid_matches(
            old.get("pid"), old.get("pid_identity"), ())
        if cfg_ok and instance_ok and process_ok:
            remember_secrets(old_key, old.get("tunnel_url"))
            log("El servidor ya esta configurado con estos parametros; comprobando salud...")
            try:
                served = wait_ready(old["pid"], port, old_key, alias,
                                    timeout=int(params.get("load_timeout") or 900))
                ctx_now = served_context(port, old_key, context)
                out_now = resolve_output(output, ctx_now)
                log("Servidor reutilizado; no hace falta descargar ni reiniciar nada.")
                return bootstrap_result(old, served, ctx_now, out_now, reused=True)
            except RuntimeError as exc:
                log(f"El servidor existente no esta sano ({str(exc).splitlines()[0]}); se reiniciara.")

    # 2) Cualquier servidor anterior con otra configuracion debe liberar GPU/puerto.
    if old:
        stop_server(old)

    if requested_key:
        api_key = validate_api_key(requested_key)
    else:
        api_key = secrets.token_urlsafe(32)
        validate_api_key(api_key)
    remember_secrets(api_key)
    cfg = expected_config(dict(params, api_key=api_key), context)

    # 3) Espacio en disco antes de descargar nada.
    free = shutil.disk_usage(MODELS if params.get("drive") else "/content").free
    gguf_files = gguf_files_for(cfg)
    disk_files = disk_files_for(cfg)
    model_sizes = params.get("model_sizes") or []
    model_hashes = params.get("model_hashes") or []
    if safetensors:
        model_cached = safetensors_cached(
            MODELS / cfg["repo"], cfg.get("model_files") or [], model_sizes, model_hashes)
        download = float(params.get("download_gib") or params.get("size_gib") or 0)
        # Motor vLLM/fork: instalacion pesada (CUDA 13) solo la primera vez.
        motor_space = 0.0 if read_json(WORK / f".backend-{backend}.json") else 12.0
        needed = motor_space + (2.0 if model_cached else download + 2.0)
    else:
        model_cached = all((MODELS / cfg["repo"] / f).is_file()
                           and (MODELS / cfg["repo"] / f).stat().st_size > 0 for f in disk_files)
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
                                        params.get("download_gib"),
                                        model_sizes, model_hashes,
                                        verified=model_cached)
        tag_dir, env = WORK, engine_env()
        env["VLLM_API_KEY"] = api_key
        cmd = serve_command(backend, model_path, alias, port, api_key, context)
        start_label = "Iniciando vLLM..."
    else:
        server, tag_dir, env = ensure_llama(cfg["llama_tag"])
        env = dict(env)
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.pop(key, None)
        # El mmproj se descarga/carga aparte (--mmproj), nunca como --shard.
        model_paths = [ensure_model(params["repo"], filename) for filename in gguf_files]
        model_path = model_paths[0]
        mmproj_path = ensure_model(params["repo"], cfg["mmproj_file"]) if cfg["mmproj_file"] else None
        write_api_key_file(api_key)
        cmd = gguf_command(server, model_paths, mmproj_path, context, port, api_key, alias,
                           api_key_file=API_KEY_FILE)
        start_label = "Iniciando llama-server..."

    if port_in_use(port):
        raise RuntimeError(
            f"El puerto remoto {port} esta ocupado por otro proceso. Usa --remote-port."
        )

    WORK.mkdir(parents=True, exist_ok=True)
    log(start_label)
    with open(SERVER_LOG, "wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(tag_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    state = {
        "pid": proc.pid,
        "pid_identity": process_identity(proc.pid),
        "config": cfg,
        "instance_id": secrets.token_hex(16),
        "config_hash": config_hash(cfg),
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
        "cloudflared_pid": None,
        "cloudflared_identity": None,
        "tunnel_url": None,
    }
    write_json(STATE_PATH, state)
    log(f"Servidor PID {proc.pid}; esperando a que cargue el modelo (puede tardar varios minutos)...")
    try:
        served = wait_ready(proc.pid, port, api_key, alias,
                            timeout=int(params.get("load_timeout") or (1800 if safetensors else 900)),
                            describe=True)
    except Exception:
        try:
            stop_server(state)
        except Exception as stop_exc:
            log(f"Aviso: no se pudo limpiar el servidor fallido: {stop_exc}")
        raise
    ctx_now = served_context(port, api_key, context)
    if ctx_now != context:
        log(f"Aviso: el servidor reporta contexto real {ctx_now} (se pidio {context}).")
    out_now = resolve_output(output, ctx_now)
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
    if not _trusted_url(root_url):
        return False
    status, _body, _raw = http_json(root_url.rstrip("/") + "/v1/models", api_key, timeout=12)
    return status == 200


def action_cloudflared(params):
    state = read_json(STATE_PATH)
    if not isinstance(state, dict):
        raise RuntimeError("No hay ningun servidor remoto en marcha.")
    cfg = state.get("config") or {}
    port = int(cfg["port"])
    api_key = validate_api_key(cfg.get("api_key") or "")
    remember_secrets(api_key, state.get("tunnel_url"))
    expected_instance = params.get("_expected_instance_id") or params.get("expected_instance_id")
    expected_hash = params.get("_expected_config_hash") or params.get("expected_config_hash")
    current_hash = state.get("config_hash") or config_hash(cfg)
    if expected_instance and str(state.get("instance_id") or "") != str(expected_instance):
        raise RuntimeError(
            "El servidor remoto no coincide con la instancia esperada; "
            "si reiniciaste la VM o el servidor, repite con --restart.")
    if expected_hash and str(current_hash) != str(expected_hash):
        raise RuntimeError("La configuracion remota no coincide con la esperada.")
    if expected_hash and state.get("config_hash") != current_hash:
        raise RuntimeError("El hash de configuracion remoto no es valido.")
    cf_pid = state.get("cloudflared_pid")
    old_url = state.get("tunnel_url")
    cf_identity = state.get("cloudflared_identity")
    if (cf_pid and pid_alive(cf_pid)
            and cf_identity and pid_matches(cf_pid, cf_identity, ("cloudflared",))
            and old_url and _trusted_url(old_url) and _url_works(old_url, api_key)):
        remember_secrets(old_url)
        log(f"cloudflared ya esta en marcha: {old_url}")
        return {"action": "cloudflared", "reused": True, "tunnel_url": old_url,
                "port": port, "instance_id": state.get("instance_id"),
                "config_hash": current_hash}
    if cf_pid and pid_alive(cf_pid):
        if not terminate_pid(cf_pid, "cloudflared", cf_identity, ("cloudflared",)):
            raise RuntimeError(
                "No se pudo detener el cloudflared anterior; se conserva el estado.")
        state["cloudflared_pid"] = None
        state["cloudflared_identity"] = None
        state["tunnel_url"] = None
        write_json(STATE_PATH, state)

    if CLOUDFLARED_BIN.is_file():
        try:
            existing_ok = sha256_file(CLOUDFLARED_BIN).lower() == CLOUDFLARED_SHA256.lower()
        except OSError:
            existing_ok = False
        if not existing_ok:
            try:
                CLOUDFLARED_BIN.unlink()
            except OSError:
                pass
    if not CLOUDFLARED_BIN.is_file():
        WORK.mkdir(parents=True, exist_ok=True)
        log(f"Descargando cloudflared {CLOUDFLARED_VERSION} (tunel alternativo)...")
        with Heartbeat("Descargando cloudflared"):
            run(["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "3",
                 "--connect-timeout", "20", "-sS", "-o", CLOUDFLARED_BIN, CLOUDFLARED_URL],
                quiet=True, timeout=600)
        actual_hash = sha256_file(CLOUDFLARED_BIN).lower()
        if actual_hash != CLOUDFLARED_SHA256.lower():
            try:
                CLOUDFLARED_BIN.unlink()
            except OSError:
                pass
            raise RuntimeError(
                f"SHA-256 no coincide para cloudflared: esperado "
                f"{CLOUDFLARED_SHA256}, obtenido {actual_hash}.")
    try:
        CLOUDFLARED_BIN.chmod(CLOUDFLARED_BIN.stat().st_mode | 0o111)
    except OSError:
        pass

    log(f"Abriendo tunel Cloudflare hacia http://127.0.0.1:{port} ...")
    with open(TUNNEL_LOG, "wb") as tunnel_file:
        proc = subprocess.Popen(
            [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--protocol", "http2",
             "--http-host-header", f"localhost:{port}", "--url", f"http://127.0.0.1:{port}"],
            stdin=subprocess.DEVNULL,
            stdout=tunnel_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    deadline = time.time() + 60
    tunnel_url = None
    last_note = 0.0
    while time.time() < deadline:
        if not pid_alive(proc.pid):
            raise RuntimeError("cloudflared termino antes de publicar una URL.\n"
                               + redact(tail_file(TUNNEL_LOG, 25)))
        tunnel_url = _cloudflared_url()
        if tunnel_url and _trusted_url(tunnel_url):
            break
        now = time.time()
        if now - last_note >= 10:
            log(f"  esperando la URL de cloudflared... ({int(60 - (deadline - now))} s)")
            last_note = now
        time.sleep(0.7)
    if not tunnel_url:
        terminate_pid(proc.pid, "cloudflared", process_identity(proc.pid), ("cloudflared",))
        raise RuntimeError("cloudflared no publico una URL en 60 s.\n"
                           + redact(tail_file(TUNNEL_LOG, 25)))

    remember_secrets(tunnel_url)
    state["cloudflared_pid"] = proc.pid
    state["cloudflared_identity"] = process_identity(proc.pid)
    state["tunnel_url"] = tunnel_url
    write_json(STATE_PATH, state)
    log(f"Tunel Cloudflare listo: {tunnel_url}")
    return {"action": "cloudflared", "reused": False, "tunnel_url": tunnel_url,
            "port": port, "instance_id": state.get("instance_id"),
            "config_hash": current_hash}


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
    return resources


def action_status(params):
    gpu = None
    gpu_error = None
    try:
        gpu = detect_gpu()
    except Exception as exc:
        gpu_error = str(exc)
    state = read_json(STATE_PATH)
    if not isinstance(state, dict):
        state = {}
    cfg = state.get("config") or {}
    try:
        port = int(cfg.get("port") or params.get("port") or 8090)
    except (TypeError, ValueError):
        raise RuntimeError("Puerto no valido.")
    if not 1 <= port <= 65535:
        raise RuntimeError("Puerto fuera de rango (1-65535).")
    api_key = str(cfg.get("api_key") or params.get("api_key") or "")
    if api_key:
        validate_api_key(api_key)
    remember_secrets(api_key, state.get("tunnel_url"))
    alive, health_status, _body = server_health(port)
    ids = served_model_ids(port, api_key) if alive else []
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
        "server_running": bool(alive and state.get("pid") and pid_alive(state.get("pid"))
                               and pid_matches(state.get("pid"),
                                               state.get("pid_identity"), ())),
        "health_status": health_status,
        "model_ids": ids,
        "context": served_context(port, api_key, cfg.get("context")) if alive else None,
        "server_pid": state.get("pid"),
        "cloudflared_running": bool(state.get("cloudflared_pid")
                                    and pid_alive(state.get("cloudflared_pid"))
                                    and pid_matches(state.get("cloudflared_pid"),
                                                    state.get("cloudflared_identity"),
                                                    ("cloudflared",))),
        "tunnel_url": state.get("tunnel_url"),
        "instance_id": state.get("instance_id"),
    }


def action_logs(params):
    try:
        lines = int(params.get("lines") or 80)
    except (TypeError, ValueError):
        lines = 80
    lines = max(1, min(lines, MAX_LOG_LINES))
    log(f"===== server.log (ultimas {lines} lineas) =====")
    state = read_json(STATE_PATH)
    if not isinstance(state, dict):
        state = {}
    config = state.get("config") if isinstance(state.get("config"), dict) else {}
    secret = config.get("api_key", "")
    tunnel_url = state.get("tunnel_url") or ""
    remember_secrets(secret, tunnel_url)
    print(redact(tail_file(SERVER_LOG, lines), [secret, tunnel_url]), flush=True)
    if Path(TUNNEL_LOG).exists():
        log("===== cloudflared.log (ultimas 40 lineas) =====")
        print(redact(tail_file(TUNNEL_LOG, 40), [secret, tunnel_url]), flush=True)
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
    nonce = params.get("_nonce")
    if isinstance(params.get("api_key"), str) and params.get("api_key"):
        remember_secrets(params["api_key"])
    try:
        if action == "bootstrap":
            with action_lock():
                result = action_bootstrap(params)
        elif action == "cloudflared":
            with action_lock():
                result = action_cloudflared(params)
        elif action == "status":
            result = action_status(params)
        elif action == "logs":
            result = action_logs(params)
        elif action == "stop":
            with action_lock():
                result = action_stop(params)
        else:
            raise RuntimeError(f"Accion remota desconocida: {action!r}")
        if nonce:
            result = dict(result or {})
            result["_nonce"] = nonce
        emit_result(result, ok=True)
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        message = str(exc) or exc.__class__.__name__
        # No relanzamos como SystemExit: en Jupyter/IPython eso ensucia la
        # salida con un traceback de ultratb. El orquestador detecta ok=false.
        log("ERROR: " + message.replace("\n", "\n[colab-t3] "))
        payload = {"action": action, "error": redact(message)}
        if nonce:
            payload["_nonce"] = nonce
        emit_result(payload, ok=False)


if __name__ == "__main__":
    main()
