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


def run(cmd, env=None, cwd=None, check=True, quiet=False, timeout=None):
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
    if not quiet and (proc.stdout or "").strip():
        print(proc.stdout.rstrip(), flush=True)
    if check and proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").strip().splitlines()[-8:])
        raise RuntimeError(
            f"fallo `{Path(str(cmd[0])).name}` (codigo {proc.returncode})"
            + (f":\n{tail}" if tail else "")
        )
    return proc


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
    deadline = time.time() + grace
    while time.time() < deadline:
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
    limit = int(params.get("context_limit") or 0)
    if requested > 0:
        if limit and requested > limit:
            log(f"Contexto solicitado {requested} supera el limite del modelo {limit}; se ajusta a {limit}.")
            requested = limit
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
    if limit and context > limit:
        log(f"Contexto automatico {context} supera el limite del modelo {limit}; se ajusta a {limit}.")
        context = limit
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
        path = Path(hub.hf_hub_download(repo_id=str(repo), filename=filename, local_dir=str(folder)))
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
        hub.snapshot_download(repo_id=str(repo), local_dir=str(folder),
                              allow_patterns=files)
    finally:
        stop.set()
    if not safetensors_cached(folder, files):
        raise RuntimeError("La descarga Safetensors no produjo todos los archivos "
                           "necesarios; reintenta para reanudarla.")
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
        ["git", "clone", "--depth", "1", MISTRAL_FORK_REPO, target],
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
         "setuptools>=78.1.1,<81.0.0", "setuptools-rust>=1.9.0,<1.14",
         "mistral-common>=2.0.0rc1"],
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
         "-e", target, "--no-build-isolation"],
    ]


def ensure_vllm(backend):
    """Instala el motor solo en la VM y solo cuando hace falta."""
    marker = WORK / f".backend-{backend}.json"
    if shutil.which("vllm") and read_json(marker):
        log(f"Motor {backend} ya instalado en la VM; se reutiliza.")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if backend == "vllm-mistral-fork":
        log("Instalando el fork oficial de vLLM de Mistral en la VM "
            "(referencia fijada, puede tardar varios minutos)...")
        commands = mistral_fork_install_commands(WORK)
        env = dict(os.environ, VLLM_USE_PRECOMPILED="1",
                   VLLM_PRECOMPILED_WHEEL_COMMIT=MISTRAL_FORK_WHEEL_COMMIT)
        target = Path(commands[0][-1])
        for command in commands:
            if command[0] == "git" and (target / ".git").is_dir():
                continue
            with Heartbeat("Instalando vLLM (fork Mistral)"):
                run(command, env=env, timeout=3600)
    elif backend == "vllm":
        log("Instalando vLLM en la VM (puede tardar varios minutos)...")
        with Heartbeat("Instalando vLLM"):
            run([sys.executable, "-m", "pip", "install", "-q",
                 "--disable-pip-version-check", "vllm"], timeout=3600)
    else:
        raise RuntimeError(f"Motor Safetensors desconocido: {backend!r}")
    if not shutil.which("vllm"):
        raise RuntimeError(f"La instalacion de {backend} no dejo el comando vllm en PATH.")
    write_json(marker, {"backend": backend,
                        "wheel_commit": MISTRAL_FORK_WHEEL_COMMIT
                        if backend == "vllm-mistral-fork" else "",
                        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def reasoning_parser_for(backend, architecture="", model_type="", requested="", repo=""):
    if backend == "vllm-mistral-fork":
        return "mistral"
    if requested:
        return str(requested)
    # La arquitectura sola no decide: DeepSeek-V3, GLM-4 o Qwen3-Instruct no
    # razonan. Solo se infiere de marcadores explicitos de variante.
    text = f"{architecture} {model_type} {repo}".lower()
    if "qwq" in text:
        return "deepseek_r1"
    if "magistral" in text:
        return "mistral"
    if "deepseek" in text and any(tag in text for tag in ("-r1", "_r1", " r1", "reasoner")):
        return "deepseek_r1"
    if "thinking" in text:
        if "qwen" in text:
            return "qwen3"
        if "glm" in text:
            return "glm45"
        if "deepseek" in text:
            return "deepseek_r1"
    if "gptoss" in text or "gpt-oss" in text or "gpt_oss" in text:
        return "openai_gptoss"
    if "glm" in text and any(tag in text for tag in (
            "glm-4.5", "glm-4.6", "glm-4.7", "glm4.5", "glm4.6", "glm4.7", "glm-5", "glm5")):
        return "glm45"
    return ""


def tool_call_parser_for(architecture="", model_type="", repo=""):
    text = f"{architecture} {model_type} {repo}".lower()
    # qwen3_coder es solo para Qwen3-Coder; Qwen2.5-Coder usa formato hermes.
    if "qwen3" in text and "coder" in text:
        return "qwen3_coder"
    if "qwen" in text:
        return "hermes"
    if "llama" in text:
        return "llama3_json"
    if "mixtral" in text or "mistral" in text or "pixtral" in text:
        return "mistral"
    if "deepseek" in text:
        return "deepseek_v3"
    if "glm" in text:
        return "glm45"
    if "granite" in text:
        return "granite"
    if "gptoss" in text or "gpt-oss" in text or "gpt_oss" in text:
        return "openai"
    return "hermes"


def _sampling_values(values):
    result = {}
    for key in ("temperature", "top_p", "top_k", "min_p"):
        value = (values or {}).get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            result[key] = value
    return result


def serve_command(backend, model, alias, port, api_key, context, *,
                  output=None, architecture="", model_type="", repo="",
                  reasoning_parser="", sampling=None):
    """Servidor OpenAI-compatible. Sin trust_remote_code en ningun caso."""
    base = ["vllm", "serve", str(model), "--host", "127.0.0.1",
            "--port", str(int(port)), "--api-key", api_key,
            "--served-model-name", alias,
            "--gpu-memory-utilization", "0.92",
            "--max-model-len", str(int(context))]
    if backend == "vllm-mistral-fork":
        # El fork fijado no se ha probado en VM con --override-generation-config:
        # no se arriesga el arranque de NemoChonk. El sampling va en options de
        # OpenCode y en el smoke; el tope de salida queda como limite por defecto
        # documentado hasta validarlo en una VM real.
        return base + ["--tokenizer-mode", "mistral", "--config-format", "mistral",
                       "--load-format", "mistral",
                       "--speculative-config",
                       '{"method":"mtp","num_speculative_tokens":3}',
                       "--reasoning-parser", "mistral",
                       "--tool-call-parser", "mistral",
                       "--enable-auto-tool-choice"]
    if backend == "vllm":
        override = {}
        if output and int(output) > 0:
            override["max_new_tokens"] = int(output)
        for key, value in _sampling_values(sampling).items():
            override[key] = value
        if override:
            base += ["--override-generation-config", json.dumps(override, separators=(",", ":"))]
        parser = reasoning_parser_for(backend, architecture, model_type, reasoning_parser, repo)
        extra = ["--enable-auto-tool-choice",
                 "--tool-call-parser", tool_call_parser_for(architecture, model_type, repo)]
        if parser:
            extra += ["--reasoning-parser", parser]
        return base + extra
    raise RuntimeError(f"Sin comando de servidor para el motor {backend!r}")


# ---------------------------------------------------------------------------
# llama-server
# ---------------------------------------------------------------------------

def gguf_command(server, model_paths, mmproj_path, context, port, api_key, alias,
                 *, output=None, sampling=None, reasoning=False):
    cmd = [str(server), "-m", str(model_paths[0])]
    for shard in model_paths[1:]:
        cmd += ["--shard", str(shard)]
    if mmproj_path is not None:
        cmd += ["--mmproj", str(mmproj_path)]
    values = _sampling_values(sampling)

    def number(key, default):
        value = values.get(key)
        return default if value is None else value

    temperature = number("temperature", 1.0)
    top_p = number("top_p", 0.95)
    top_k = number("top_k", 20)
    min_p = number("min_p", 0.0)
    extra = [
        # Verificado en el README del tag fijado b13335: --parallel auto (-1)
        # comparte un unico KV buffer con --kv-unified, sin recortar -c por slot.
        "-ngl", "99", "-c", str(context), "--jinja",
        "--kv-unified",
        "--no-webui", "--host", "127.0.0.1", "--port", str(port),
        "--alias", alias, "--api-key", api_key,
        "--temp", f"{temperature:g}",
        "--top-p", f"{top_p:g}",
        "--top-k", str(int(top_k)),
        "--min-p", f"{min_p:g}",
    ]
    if output and int(output) > 0:
        extra += ["-n", str(int(output))]
    if reasoning:
        extra += ["--reasoning-format", "deepseek"]
    return cmd + extra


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
    if params.get("output") is not None:
        cfg["output"] = int(params.get("output") or 0)
    if params.get("context_limit"):
        cfg["context_limit"] = int(params["context_limit"])
    if params.get("reasoning"):
        cfg["reasoning"] = True
        if params.get("reasoning_parser"):
            cfg["reasoning_parser"] = str(params["reasoning_parser"])
    for key, kind in (("temperature", float), ("top_p", float), ("top_k", int), ("min_p", float)):
        value = params.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            cfg[key] = kind(value)
    return cfg


def gguf_context_length(path):
    """Lee *.context_length de la cabecera GGUF sin cargar los tensores."""
    import struct
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_string(stream):
        raw = stream.read(8)
        if len(raw) < 8:
            raise ValueError("truncated")
        length = struct.unpack("<Q", raw)[0]
        if length > 16 * 1024 * 1024:
            raise ValueError("string too large")
        value = stream.read(length)
        if len(value) < length:
            raise ValueError("truncated")
        return value.decode("utf-8", "replace")

    def skip_value(stream, value_type):
        if value_type in fixed:
            stream.seek(fixed[value_type], 1)
            return
        if value_type == 8:
            length = struct.unpack("<Q", stream.read(8))[0]
            stream.seek(length, 1)
            return
        if value_type == 9:
            element_type, count = struct.unpack("<IQ", stream.read(12))
            if element_type in fixed:
                stream.seek(fixed[element_type] * count, 1)
            else:
                for _ in range(count):
                    skip_value(stream, element_type)
            return
        raise ValueError("unknown gguf type")

    try:
        with open(path, "rb") as stream:
            if stream.read(4) != b"GGUF":
                return 0
            version = struct.unpack("<I", stream.read(4))[0]
            if version not in (1, 2, 3):
                return 0
            raw_counts = stream.read(8 if version == 1 else 16)
            if len(raw_counts) < (8 if version == 1 else 16):
                return 0
            if version == 1:
                _tensor_count, kv_count = struct.unpack("<II", raw_counts)
            else:
                _tensor_count, kv_count = struct.unpack("<QQ", raw_counts)
            fallback = 0
            for _ in range(min(kv_count, 10000)):
                key = read_string(stream)
                value_type = struct.unpack("<I", stream.read(4))[0]
                if value_type in (0, 1, 2, 3, 4, 5, 10, 11):
                    size = fixed[value_type]
                    raw = stream.read(size)
                    if len(raw) < size:
                        break
                    signed = value_type in (1, 3, 5, 11)
                    value = int.from_bytes(raw, "little", signed=signed)
                    if key.endswith(".context_length"):
                        if key == "general.context_length":
                            return value if 0 < value <= 10485760 else 0
                        if fallback == 0 and 0 < value <= 10485760:
                            fallback = value
                else:
                    skip_value(stream, value_type)
            return fallback
    except (OSError, ValueError, struct.error):
        return 0


def apply_gguf_limit(params, context, output, cfg, model_path=None):
    """Capa el contexto GGUF al *.context_length real del archivo, aunque sea externo."""
    if str(params.get("format") or "gguf") == "safetensors":
        return context, output, cfg
    candidate = Path(model_path) if model_path is not None else (
        MODELS / str(cfg.get("repo") or "") / str(cfg.get("model_file") or ""))
    detected = gguf_context_length(candidate) if candidate.is_file() else 0
    if not detected:
        return context, output, cfg
    limit = detected
    configured = params.get("context_limit")
    if isinstance(configured, (int, float)) and not isinstance(configured, bool) and configured > 0:
        limit = min(limit, int(configured))
    if context > limit:
        log(f"Contexto {context} supera el limite GGUF {limit}; se ajusta a {limit}.")
        context = limit
        output = resolve_output(params.get("output"), context)
        cfg = expected_config(params, context)
    return context, output, cfg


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
    context, output, cfg = apply_gguf_limit(params, context, output, cfg)
    port = cfg["port"]
    api_key = cfg["api_key"]
    alias = cfg["alias"]

    # 1) Reutilizar un servidor ya levantado con esta misma configuracion.
    old = read_json(STATE_PATH)
    if not params.get("restart") and isinstance(old, dict) and old.get("config") == cfg and pid_alive(old.get("pid")):
        log("El servidor ya esta configurado con estos parametros; comprobando salud...")
        try:
            served = wait_ready(old["pid"], port, api_key, alias,
                                timeout=int(params.get("load_timeout") or 900))
            ctx_now = served_context(port, api_key, context)
            out_now = resolve_output(output, ctx_now)
            log("Servidor reutilizado; no hace falta descargar ni reiniciar nada.")
            return bootstrap_result(old, served, ctx_now, out_now, reused=True)
        except RuntimeError as exc:
            log(f"El servidor existente no esta sano ({str(exc).splitlines()[0]}); se reiniciara.")

    # 2) Cualquier servidor anterior con otra configuracion debe liberar GPU/puerto.
    if old:
        stop_server(old)

    # 3) Espacio en disco antes de descargar nada.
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
    sampling = _sampling_values(params)
    if safetensors:
        ensure_vllm(backend)
        model_path = ensure_safetensors(params["repo"], cfg.get("model_files") or [],
                                        params.get("download_gib"))
        tag_dir, env = WORK, dict(os.environ)
        cmd = serve_command(backend, model_path, alias, port, api_key, context,
                            output=output, architecture=cfg.get("architecture", ""),
                            model_type=str(params.get("model_type") or ""),
                            repo=str(params.get("repo") or ""),
                            reasoning_parser=str(params.get("reasoning_parser") or ""),
                            sampling=sampling)
        start_label = "Iniciando vLLM..."
    else:
        server, tag_dir, env = ensure_llama(cfg["llama_tag"])
        model_paths = [ensure_model(params["repo"], filename) for filename in gguf_files]
        model_path = model_paths[0]
        mmproj_path = ensure_model(params["repo"], cfg["mmproj_file"]) if cfg["mmproj_file"] else None
        context, output, cfg = apply_gguf_limit(params, context, output, cfg, model_path=model_path)
        cmd = gguf_command(server, model_paths, mmproj_path, context, port, api_key, alias,
                           output=output, sampling=sampling,
                           reasoning=bool(params.get("reasoning")))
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
        "cloudflared_pid": None,
        "tunnel_url": None,
    }
    write_json(STATE_PATH, state)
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


def action_cloudflared(params):
    state = read_json(STATE_PATH)
    if not isinstance(state, dict):
        raise RuntimeError("No hay ningun servidor remoto en marcha.")
    port = int(state["config"]["port"])
    api_key = str(state["config"].get("api_key") or "")
    cf_pid = state.get("cloudflared_pid")
    old_url = state.get("tunnel_url")
    if cf_pid and pid_alive(cf_pid) and old_url and _url_works(old_url, api_key):
        log(f"cloudflared ya esta en marcha: {old_url}")
        return {"action": "cloudflared", "reused": True, "tunnel_url": old_url, "port": port}
    if cf_pid and pid_alive(cf_pid):
        terminate_pid(cf_pid, "cloudflared")
        state["cloudflared_pid"] = None
        state["tunnel_url"] = None
        write_json(STATE_PATH, state)

    if not CLOUDFLARED_BIN.is_file():
        WORK.mkdir(parents=True, exist_ok=True)
        log("Descargando cloudflared (tunel alternativo)...")
        with Heartbeat("Descargando cloudflared"):
            run(["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "3",
                 "--connect-timeout", "20", "-sS", "-o", CLOUDFLARED_BIN, CLOUDFLARED_URL],
                quiet=True, timeout=600)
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
            raise RuntimeError("cloudflared termino antes de publicar una URL.\n" + tail_file(TUNNEL_LOG, 25))
        tunnel_url = _cloudflared_url()
        if tunnel_url:
            break
        now = time.time()
        if now - last_note >= 10:
            log(f"  esperando la URL de cloudflared... ({int(60 - (deadline - now))} s)")
            last_note = now
        time.sleep(0.7)
    if not tunnel_url:
        terminate_pid(proc.pid, "cloudflared")
        raise RuntimeError("cloudflared no publico una URL en 60 s.\n" + tail_file(TUNNEL_LOG, 25))

    state["cloudflared_pid"] = proc.pid
    state["tunnel_url"] = tunnel_url
    write_json(STATE_PATH, state)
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
    port = int(cfg.get("port") or params.get("port") or 8090)
    api_key = str(cfg.get("api_key") or params.get("api_key") or "")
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
        "server_running": bool(alive and state.get("pid") and pid_alive(state.get("pid"))),
        "health_status": health_status,
        "model_ids": ids,
        "context": served_context(port, api_key, cfg.get("context")) if alive else None,
        "server_pid": state.get("pid"),
        "cloudflared_running": bool(state.get("cloudflared_pid") and pid_alive(state.get("cloudflared_pid"))),
        "tunnel_url": state.get("tunnel_url"),
    }


def action_logs(params):
    lines = int(params.get("lines") or 80)
    log(f"===== server.log (ultimas {lines} lineas) =====")
    state = read_json(STATE_PATH) or {}
    secret = (state.get("config") or {}).get("api_key", "")
    print(redact(tail_file(SERVER_LOG, lines), [secret]), flush=True)
    if Path(TUNNEL_LOG).exists():
        log("===== cloudflared.log (ultimas 40 lineas) =====")
        print(tail_file(TUNNEL_LOG, 40), flush=True)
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
