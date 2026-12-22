"""Agente remoto de Colab Bridge (multimotor). Se ejecuta en el kernel de Colab con:

    colab exec -s SESION --timeout 0 -f <archivo>

El orquestador local antepone una linea `PARAMS = json.loads(...)`. Acciones:
bootstrap, cloudflared, status, logs, stop, secure_hf_token y cleanup_hf_token.

Solo usa la biblioteca estandar; instala `huggingface_hub[hf_xet]` si falta.
Los motores Safetensors (vLLM / fork Mistral) se instalan solo en esta VM y
solo cuando el modelo elegido los necesita. Nunca trust_remote_code.
"""

import base64
import concurrent.futures
import contextlib
import codecs
import hashlib
import http.client
import json
from collections import deque
import math
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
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
_DEFAULT_API_KEY_FILE = API_KEY_FILE
AGENT_LOCK = WORK / ".agent.lock"
HF_TOKEN_FILE = Path("/content/.colab-t3-hf-token")
HF_TOKEN_NAME_RE = re.compile(
    r"/content/\.colab-t3-hf-token\.[0-9a-f]{32}")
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
CLOUDFLARED_READY_TIMEOUT = 45
MAX_HTTP_RESPONSE = 4 * 1024 * 1024
CAPTURE_OUTPUT_LIMIT = 256 * 1024
MAX_LOG_LINES = 2000
MEMORY_UTILIZATION = 0.92
UNKNOWN_KV_KIB = 512
HF_TRUSTED_HOSTS = ("huggingface.co", ".huggingface.co", "hf.co", ".hf.co")
CONTEXT_OPTIONS = (1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096)
KNOWN_SECRETS: set[str] = set()

# --- Multimotor (espejo de backends.py; test de paridad) ---------------------
KV_CACHE_FACTORS = {
    "auto": 1.0,
    "f16": 1.0,
    "q8_0": 0.52,
    "fp8": 0.52,
    "q4_0": 0.28,
}
VALID_KV_CACHE = frozenset(KV_CACHE_FACTORS)


def kv_cache_factor(kv_cache="f16"):
    return KV_CACHE_FACTORS.get(str(kv_cache or "f16").strip().lower(), 1.0)


MISTRAL_FORK_REPO = "https://github.com/mistral/Mistral5-NemoChonk-Preview.git"
MISTRAL_FORK_WHEEL_COMMIT = "5443de9e975463966b139b7d0432f074b3f0cfc2"
# vLLM 0.35.0: ultima version de PyPI que declara torch==2.14.0 y
# flashinfer-python==0.7.6.post1 (consultado 2026-12-19).
VLLM_VERSION = "0.35.0"
TORCH_VERSION = "2.14.0"
FLASHINFER_VERSION = "0.7.6.post1"
HF_HUB_VERSION = "2.8.0"
HF_XET_VERSION = "1.8.2"
SETUPTOOLS_VERSION = "80.9.0"
SETUPTOOLS_RUST_VERSION = "1.13.0"
MISTRAL_COMMON_VERSION = "2.0.0rc1"
# Pins directos comprobados al reutilizar/instalar. Residual declarado: las
# dependencias transitivas de pip y la wheel precompilada del fork (fijada por
# commit, sin SHA-256) no llevan --require-hashes porque deben validarse antes
# en una VM real.
HF_HUB_PINS = (f"huggingface_hub[hf_xet]=={HF_HUB_VERSION}",
               f"hf-xet=={HF_XET_VERSION}")
VLLM_PINS = (f"vllm=={VLLM_VERSION}", f"torch=={TORCH_VERSION}",
             f"flashinfer-python=={FLASHINFER_VERSION}",
             f"huggingface_hub=={HF_HUB_VERSION}")
MISTRAL_FORK_BUILD_PINS = (f"setuptools=={SETUPTOOLS_VERSION}",
                           f"setuptools-rust=={SETUPTOOLS_RUST_VERSION}",
                           f"mistral-common=={MISTRAL_COMMON_VERSION}")
MISTRAL_FORK_RUNTIME_PINS = (f"torch=={TORCH_VERSION}",
                             f"flashinfer-python=={FLASHINFER_VERSION}",
                             f"huggingface_hub=={HF_HUB_VERSION}")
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
SAFE_MODEL_TYPE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
MAX_CONTEXT_TOKENS = 1048576
MAX_OUTPUT_TOKENS = 1048576
MAX_LOAD_TIMEOUT = 86400
BACKEND_FORMATS = {
    "llamacpp": "gguf",
    "vllm": "safetensors",
    "vllm-mistral-fork": "safetensors",
}
REASONING_PARSERS = frozenset({
    "deepseek_r1", "deepseek_v3", "ernie45", "glm45", "granite",
    "hunyuan_a13b", "minimax_m2", "mistral", "openai_gptoss", "qwen3",
    "seed_oss", "step3", "step3p5",
})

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
# SHA-256 de los assets de las releases de ggml-org/llama.cpp segun el
# campo "digest" de la API de releases de GitHub (consultado 2026-12-19).
LLAMA_ASSET_SHA256 = {
    "b13335": {
        "llama-b13335-bin-ubuntu-cuda-12.8-x64.tar.gz":
            "ca21ad63f9d1a5120407c9f060584abb3f1dedfee7a6ce32ee085edbe62fea99",
        "cudart-llama-b13335-bin-ubuntu-cuda-12.8-x64.tar.gz":
            "c4c6115f122d5561d489e3cbfcf36c63446d1795670d3d69a9cdc86b9ce60f3e",
    },
    "b13489": {
        "llama-b13489-bin-ubuntu-cuda-12.8-x64.tar.gz":
            "fd516abf3b9074d71195a0f6c920f7b2649a1aebcbc7e4a7c2cf6d7389d00dfe",
        "cudart-llama-b13489-bin-ubuntu-cuda-12.8-x64.tar.gz":
            "9d438ae3f734860ef512a60695941c4094c5822a3f393c43c159011cd8bf67d6",
    },
}
# El proyector mmproj nuevo (p. ej. muse-glimmer-1.5) necesita >= b13489.
MIN_MMPROJ_LLAMA_TAG = "b13489"


def _llama_tag_supports_mmproj(tag):
    def number(value):
        match = re.fullmatch(r"b(\d+)", str(value or ""))
        return int(match.group(1)) if match else -1
    return number(tag) >= number(MIN_MMPROJ_LLAMA_TAG)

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

_HF_DOWNLOAD_TOKEN = ""


def validate_hf_token(value):
    token = str(value or "").strip()
    if (not token or len(token) > 512
            or any(ch.isspace() or ord(ch) < 32 for ch in token)):
        raise RuntimeError("Token de Hugging Face no valido.")
    return token


def set_hf_download_token(value):
    """Token cargado en memoria para la descarga (nunca argv/estado/logs)."""
    global _HF_DOWNLOAD_TOKEN
    token = str(value or "").strip()
    if token:
        token = validate_hf_token(token)
    _HF_DOWNLOAD_TOKEN = token
    remember_secrets(token)
    return token


def _valid_hf_token_path(value):
    if not isinstance(value, str):
        return False
    return value == str(HF_TOKEN_FILE) or bool(HF_TOKEN_NAME_RE.fullmatch(value))


def _consume_hf_token_file(path=None):
    """Lee y borra el archivo temporal subido por `colab upload`."""
    path = Path(path or HF_TOKEN_FILE)
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("No se encontro el archivo temporal del token HF en la VM.")
    if os.name != "nt":
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
        except OSError as exc:
            raise RuntimeError("No se pudo comprobar el archivo temporal del token HF en la VM.") from exc
        if mode != 0o600:
            try:
                path.unlink()
            except OSError:
                pass
            raise RuntimeError("El archivo temporal del token HF debe tener permisos 0600.")
    try:
        try:
            with path.open("r", encoding="utf-8") as stream:
                raw = stream.read(1025)
        except (OSError, UnicodeError) as exc:
            raise RuntimeError("No se pudo leer el archivo temporal del token HF en la VM.") from exc
        if len(raw) > 1024:
            raise RuntimeError("Token de Hugging Face no valido.")
        raw = raw.strip()
        if not raw:
            raise RuntimeError("Token de Hugging Face no valido.")
        return set_hf_download_token(raw)
    finally:
        try:
            path.unlink()
        except OSError:
            pass


def action_secure_hf_token(params):
    """Fija permisos 0600 al archivo unico subido, sin leer ni exponer el secreto."""
    token_path = params.get("hf_token_file")
    if not isinstance(token_path, str) or not HF_TOKEN_NAME_RE.fullmatch(token_path):
        raise RuntimeError("Ruta de token HF no permitida.")
    path = Path(token_path)
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("No se encontro el archivo temporal del token HF en la VM.")
    try:
        os.chmod(path, 0o600)
    except OSError as exc:
        raise RuntimeError("No se pudieron fijar permisos 0600 al token HF en la VM.") from exc
    if os.name != "nt":
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
        except OSError as exc:
            raise RuntimeError("No se pudo comprobar el archivo temporal del token HF en la VM.") from exc
        if mode != 0o600:
            raise RuntimeError("El archivo temporal del token HF debe tener permisos 0600.")
    return {"action": "secure_hf_token", "secured": True}


def action_cleanup_hf_token(params):
    """Borra solo el archivo unico de esta subida si el `up` aborto."""
    token_path = params.get("hf_token_file")
    if token_path in (None, ""):
        return {"action": "cleanup_hf_token", "removed": False}
    if not isinstance(token_path, str) or not HF_TOKEN_NAME_RE.fullmatch(token_path):
        raise RuntimeError("Ruta de token HF no permitida.")
    removed = False
    try:
        path = Path(token_path)
        if path.exists() and not path.is_symlink():
            path.unlink()
            removed = True
    except OSError as exc:
        return {"action": "cleanup_hf_token", "removed": False,
                "error": redact(str(exc))}
    return {"action": "cleanup_hf_token", "removed": removed}


def _hf_download_token():
    if _HF_DOWNLOAD_TOKEN:
        return _HF_DOWNLOAD_TOKEN
    return (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or "").strip()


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
    out = re.sub(r"(?i)(--api-key[= ]|api[_-]?key[\"'=:\s]+|Bearer\s+)[^\s\"',}]+",
                 r"\1***", out)
    return re.sub(r"https?://[a-z0-9-]+\.trycloudflare\.com(?::\d+)?(?:/[^\s\"'<>]*)?",
                  "***", out, flags=re.I)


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


# En el kernel de Colab el PID es el mismo entre ejecuciones: el token incluye
# una generacion de ejecucion y el lock mantiene un heartbeat en su mtime.
LOCK_MAX_AGE = 24 * 3600
LOCK_RUN_ID = secrets.token_hex(16)
LOCK_HEARTBEAT_INTERVAL = 5.0
LOCK_HEARTBEAT_STALE = 30.0
_ACTIVE_LOCK_TOKENS: set[str] = set()
_ACTIVE_LOCK_GUARD = threading.Lock()


def _lock_run_id(raw):
    parts = str(raw or "").split(":")
    return parts[4] if len(parts) >= 5 else ""


def _lock_owner_start(raw):
    parts = str(raw or "").split(":")
    return parts[5] if len(parts) >= 6 and parts[5] else None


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
    owner_start = _lock_owner_start(raw)
    if pid is None:
        return bool(raw) or (created is not None and time.time() - created > 5)
    if pid == os.getpid():
        if owner_start:
            current_start = _proc_starttime(os.getpid())
            if current_start is not None and str(current_start) != owner_start:
                return True
        run_id = _lock_run_id(raw)
        if run_id == LOCK_RUN_ID:
            with _ACTIVE_LOCK_GUARD:
                return raw not in _ACTIVE_LOCK_TOKENS
        try:
            mtime = Path(path).stat().st_mtime
        except OSError:
            return False
        now = time.time()
        if now - mtime > LOCK_HEARTBEAT_STALE:
            return True
        # Token legado sin run_id: si nacio hace demasiado, caducado.
        return not run_id and created is not None and now - created > LOCK_HEARTBEAT_STALE
    if pid_alive(pid, owner_start):
        return False
    return True


def _restore_claimed_lock(claim, path):
    """Restaura un lock reclamado por error sin sobrescribir otro vigente."""
    try:
        os.link(str(claim), str(path))
    except OSError:
        return False
    try:
        Path(claim).unlink(missing_ok=True)
    except OSError:
        pass
    return True


def _release_lock_file(path, token):
    """Libera solo el token propio, aunque un breaker lo haya movido a un claim."""
    path = Path(path)
    try:
        if path.read_text(encoding="ascii", errors="ignore").strip() == token:
            path.unlink()
    except OSError:
        pass
    # Un intento de romper un lock caducado pudo renombrar este lock recien
    # creado durante la carrera; si sigue siendo nuestro token, se retira para
    # no dejar el lock bloqueado hasta que muera el proceso.
    for claim in path.parent.glob(path.name + ".stale.*"):
        try:
            if claim.read_text(encoding="ascii", errors="ignore").strip() == token:
                claim.unlink(missing_ok=True)
        except OSError:
            pass
    # Un breaker pudo restaurar el claim como hardlink mientras se borraba.
    try:
        if path.read_text(encoding="ascii", errors="ignore").strip() == token:
            path.unlink()
    except OSError:
        pass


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
            # Se renombro un lock nuevo por una carrera; la restauracion ocurre
            # en el finally sin pisar otro y su dueño tambien puede retirarlo.
            return False
        try:
            claim.unlink(missing_ok=True)
            claim = None
        except OSError:
            pass
        return True
    finally:
        if claim is not None:
            _restore_claimed_lock(claim, path)
            # Si no se pudo restaurar porque otro proceso creo un lock nuevo,
            # se conserva el claim en disco en vez de borrar el token ajeno.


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
    owner_start = _proc_starttime(os.getpid()) or ""
    token = (f"{os.getpid()}:{threading.get_ident()}:{secrets.token_hex(8)}:"
             f"{time.time():.6f}:{LOCK_RUN_ID}:{owner_start}")
    # Registrar el token antes de exponer el lock permite que un breaker
    # concurrente lo reconozca como vivo de este proceso.
    with _ACTIVE_LOCK_GUARD:
        _ACTIVE_LOCK_TOKENS.add(token)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                if _try_break_stale_lock(path):
                    continue
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "Otra operacion remota en curso; reintenta cuando termine. "
                        f"Bloqueo: {path}")
                time.sleep(0.05)
                continue
            try:
                try:
                    os.write(fd, token.encode("ascii"))
                finally:
                    os.close(fd)
            except BaseException:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            break
        depths[key] = 1
        stop_beat = threading.Event()

        def heartbeat():
            while not stop_beat.wait(LOCK_HEARTBEAT_INTERVAL):
                try:
                    if path.read_text(encoding="ascii", errors="ignore").strip() == token:
                        os.utime(str(path), None)
                except OSError:
                    pass

        beat_thread = threading.Thread(target=heartbeat, daemon=True)
        try:
            beat_thread.start()
        except BaseException:
            depths.pop(key, None)
            _release_lock_file(path, token)
            raise
        try:
            yield
        finally:
            stop_beat.set()
            beat_thread.join(timeout=1)
            depths.pop(key, None)
            _release_lock_file(path, token)
    finally:
        with _ACTIVE_LOCK_GUARD:
            _ACTIVE_LOCK_TOKENS.discard(token)


def action_lock():
    return file_lock(AGENT_LOCK, timeout=1.0)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


VERIFIED_SIDECAR_NAME = ".colab-t3-verified.json"


def _verified_sidecar_path(folder):
    return Path(folder) / VERIFIED_SIDECAR_NAME


def _read_verified_sidecar(folder):
    data = read_json(_verified_sidecar_path(folder))
    return data if isinstance(data, dict) else {}


def _sidecar_entry_matches(entry, st, expected_hash):
    if not isinstance(entry, dict) or not expected_hash:
        return False
    # Optimizacion, no control de seguridad: no detecta cambios de contenido que
    # conserven size y mtime_ns. Borrar .colab-t3-verified.json fuerza el re-hash.
    return (entry.get("size") == st.st_size
            and entry.get("mtime_ns") == st.st_mtime_ns
            and str(entry.get("sha256") or "").lower() == expected_hash.lower())


def _write_verified_sidecar(folder, entries):
    if not entries:
        return
    try:
        write_json(_verified_sidecar_path(folder), entries)
    except OSError:
        pass


def _pip_install_cmd(packages, python_exe=None, extra_args=()):
    """Usa `uv pip install` si esta disponible; si no, `python -m pip`."""
    exe = str(python_exe or sys.executable)
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", exe, "-q", *extra_args, *packages]
    return [exe, "-m", "pip", "install", "-q", "--disable-pip-version-check",
            *extra_args, *packages]


def _backend_venv_dir(backend):
    return Path(WORK) / "venvs" / str(backend)


def _venv_python_path(venv_dir):
    venv_dir = Path(venv_dir)
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _backend_vllm_bin(backend):
    venv_dir = _backend_venv_dir(backend)
    candidate = (venv_dir / "Scripts" / "vllm.exe" if os.name == "nt"
                 else venv_dir / "bin" / "vllm")
    if candidate.is_file():
        return str(candidate)
    return shutil.which("vllm")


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


def _ensure_private_file(path, mode=0o600):
    """POSIX: ajusta permisos de un archivo regular sin seguir symlinks."""
    if os.name == "nt":
        return True
    path = Path(path)
    try:
        info = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode):
        return False
    try:
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return False
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return False
        if stat.S_IMODE(info.st_mode) != mode:
            os.fchmod(fd, mode)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _open_private_log(path):
    """Crea/trunca un log 0600 sin seguir symlinks."""
    path = Path(path)
    if path.is_symlink():
        try:
            path.unlink()
        except OSError:
            pass
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    if os.name != "nt":
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
    return os.fdopen(fd, "wb")


def prepare_log(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = Path(str(path) + ".1")
    try:
        info = os.lstat(path)
        if stat.S_ISREG(info.st_mode) and info.st_size > 0:
            os.replace(str(path), str(backup))
            _ensure_private_file(backup, 0o600)
    except OSError:
        pass
    with _open_private_log(path):
        pass
    return path


def start_log_pump(proc, path, max_bytes=LOG_MAX_BYTES):
    """Lee la salida del hijo y la escribe en un log acotado con rotacion propia.

    Al ser este hilo el unico escritor del archivo, la rotacion no compite con
    el proceso servidor (que escribe en su pipe, no en el log). Los logs se
    crean con permisos 0600.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def open_current():
        return _open_private_log(path)

    def pump():
        stream = getattr(proc, "stdout", None)
        current = None
        size = 0
        try:
            try:
                current = open_current()
            except OSError:
                current = None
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
                if current is not None and size + len(chunk) > max_bytes:
                    try:
                        current.close()
                    except OSError:
                        pass
                    current = None
                    try:
                        backup = Path(str(path) + ".1")
                        try:
                            os.replace(str(path), str(backup))
                            _ensure_private_file(backup, 0o600)
                        except OSError:
                            pass
                        current = open_current()
                        size = 0
                    except OSError:
                        current = None
                if len(chunk) > max_bytes:
                    chunk = chunk[-max_bytes:]
                if current is not None:
                    try:
                        current.write(chunk)
                        current.flush()
                        size += len(chunk)
                    except OSError:
                        # No se deja de drenar el pipe aunque falle la escritura:
                        # el hijo no debe bloquearse por un log inaccesible.
                        try:
                            current.close()
                        except OSError:
                            pass
                        current = None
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
extra = {"token": params["token"]} if params.get("token") else {}
if params["mode"] == "snapshot":
    hub.snapshot_download(repo_id=params["repo_id"], local_dir=params["local_dir"],
                          allow_patterns=params["allow_patterns"], **extra)
else:
    hub.hf_hub_download(repo_id=params["repo_id"], filename=params["filename"],
                        local_dir=params["local_dir"], **extra)
"""


def _hf_short_hash(metadata_name):
    """Prefijo que usa huggingface_hub en local_dir para los .incomplete."""
    return base64.urlsafe_b64encode(
        hashlib.sha1(metadata_name.encode("utf-8")).digest()).decode("ascii")


def _download_progress_bytes(folder, files=None, include_incomplete=True):
    """Bytes de progreso de la descarga en curso.

    Con `files` solo cuentan esos destinos finales y los `.incomplete` que
    corresponden a cada archivo esperado: por nombre (`<archivo>.incomplete`
    o `<archivo>.*.incomplete`) o por el prefijo hash que huggingface_hub
    deriva del `<archivo>.metadata` (`<hash>.<etag>[.<uuid>].incomplete`).
    Los incompletos ajenos (otros archivos o descargas anteriores) se ignoran.
    Si hay varios `.incomplete` del mismo archivo (restos de otro etag), solo
    cuenta el modificado mas recientemente, que es la descarga activa. Por
    archivo se cuenta el mayor de destino e incompleto, nunca su suma, para no
    inflar el progreso. Con `include_incomplete=False` solo se miden destinos
    finales (se usa para lineas base). Nunca se recorre la cache global HF/Xet.
    """
    root = Path(folder)
    names = [str(name) for name in (files or ()) if name]
    if names:
        cache_root = root / ".cache" / "huggingface" / "download"
        scanned = {}

        def cache_incompletes(directory):
            if directory not in scanned:
                items = []
                try:
                    with os.scandir(directory) as entries:
                        for entry in entries:
                            if not entry.name.endswith(".incomplete"):
                                continue
                            try:
                                if entry.is_file():
                                    info = entry.stat()
                                    items.append((entry.name, info.st_size,
                                                  info.st_mtime_ns))
                            except OSError:
                                pass
                except OSError:
                    pass
                scanned[directory] = items
            return scanned[directory]

        def file_info(path):
            try:
                info = path.stat()
                return info.st_size, info.st_mtime_ns
            except OSError:
                return 0, 0

        total = 0
        for name in names:
            rel = Path(name)
            base = rel.name
            short = _hf_short_hash(base + ".metadata")
            best = file_info(root / name)[0]
            if include_incomplete:
                candidates = []
                direct = root / (name + ".incomplete")
                size, mtime = file_info(direct)
                if size > 0:
                    candidates.append((size, mtime))
                for filename, size, mtime in cache_incompletes(cache_root / rel.parent):
                    if filename.startswith(short + ".") or filename.startswith(base + "."):
                        candidates.append((size, mtime))
                if candidates:
                    # El incompleto activo es el de mtime mas reciente; un resto
                    # viejo (otro etag) de mayor tamano no debe taparlo.
                    active = max(candidates, key=lambda item: item[1])
                    best = max(best, active[0])
            total += best
        return total
    try:
        if not root.is_dir():
            return 0
    except OSError:
        return 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


# Una descarga viva escribe continuamente; pasado este tiempo es un resto.
STALE_INCOMPLETE_SECONDS = 120


def _drop_stale_incompletes(folder, files):
    """Borra los `.incomplete` abandonados de los archivos esperados.

    huggingface_hub usa un temporal nuevo en cada intento y no lo reanuda, asi
    que los de una descarga matada solo ocupan disco.
    """
    root = Path(folder)
    limit = time.time() - STALE_INCOMPLETE_SECONDS
    freed = 0
    for name in files or ():
        rel = Path(str(name))
        prefixes = (_hf_short_hash(rel.name + ".metadata") + ".", rel.name + ".")
        try:
            entries = list((root / ".cache" / "huggingface" / "download" / rel.parent).iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.name.endswith(".incomplete") or not entry.name.startswith(prefixes):
                continue
            try:
                info = entry.stat()
                if info.st_mtime <= limit:
                    entry.unlink()
                    freed += info.st_size
            except OSError:
                pass
    if freed:
        log(f"Restos de descargas anteriores eliminados: {freed / 1024**3:.1f} GiB.")
    return freed


def _run_hf_download_worker(label, payload, bytes_fn, progress=None, interval=5.0,
                            worker_code=None):
    """Descarga HF en un subproceso matable y lo vigila por bytes y deadline.

    Al vencer el stall/deadline se mata el grupo del subproceso: no queda una
    descarga en segundo plano compitiendo con el siguiente reintento.
    """
    stall_timeout = float(HF_STALL_TIMEOUT)
    deadline_seconds = float(HF_DOWNLOAD_DEADLINE)
    code = worker_code or HF_DOWNLOAD_WORKER
    env = _env_without_hf_token()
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
        last_sample = started
        sample_interval = max(0.05, float(interval))
        failure = None
        while True:
            try:
                proc.wait(timeout=min(0.25, max(0.05, sample_interval)))
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            if now - last_sample >= sample_interval:
                last_sample = now
                sampled = bytes_fn()
                # Solo el crecimiento cuenta como progreso: un retroceso o una
                # escritura ajena no resetea el stall ni hace bajar el contador.
                if sampled > last_bytes:
                    last_bytes = sampled
                    last_change = now
                if progress is not None and now - last_report >= sample_interval:
                    last_report = now
                    progress(now, last_bytes, started)
            if now - started >= deadline_seconds:
                failure = (f"La descarga de {label} supero el plazo maximo de "
                           f"{int(deadline_seconds)} s sin completarse.")
                break
            if now - last_change >= stall_timeout:
                failure = (f"La descarga de {label} esta estancada sin progreso durante "
                           f"{int(stall_timeout)} s.")
                break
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
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                           env=_env_without_hf_token())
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


def _start_bounded_reader(stream, limit):
    """Drena el pipe en segundo plano reteniendo solo los ultimos `limit` chars."""
    chunks = deque()
    total = [0]

    def remember(text):
        if not text:
            return
        chunks.append(text)
        total[0] += len(text)
        excess = total[0] - limit
        while excess > 0 and chunks:
            head = chunks[0]
            if len(head) <= excess:
                excess -= len(head)
                total[0] -= len(head)
                chunks.popleft()
            else:
                chunks[0] = head[excess:]
                total[0] -= excess
                excess = 0

    result = [""]

    def worker():
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            try:
                fd = stream.fileno()
            except Exception:
                fd = None
            while True:
                if fd is not None:
                    data = os.read(fd, 4096)
                else:
                    data = stream.read(4096)
                if not data:
                    break
                if isinstance(data, bytes):
                    remember(decoder.decode(data))
                else:
                    remember(decoder.decode(str(data).encode("utf-8", "replace")))
            remember(decoder.decode(b"", final=True))
        except Exception:
            pass
        finally:
            result[0] = "".join(chunks)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return result, thread


def run(cmd, env=None, cwd=None, check=True, quiet=False, timeout=None, secrets=()):
    popen_kwargs = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                         | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    else:
        popen_kwargs["start_new_session"] = True
    command = [str(c) for c in cmd]
    known = list(secrets)
    result = None
    safe_env = _env_without_hf_token(env)
    try:
        proc = subprocess.Popen(
            command,
            env=safe_env,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **popen_kwargs,
        )
    except FileNotFoundError:
        # Entorno sin ejecutable directo (o `subprocess.run` sustituido en tests):
        # se delega en subprocess.run conservando la misma salida/redaccion.
        result = subprocess.run(
            command,
            env=safe_env,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **popen_kwargs,
        )
    if result is None:
        stream = getattr(proc, "stdout", None)
        if stream is not None and hasattr(stream, "read"):
            holder, reader = _start_bounded_reader(stream, CAPTURE_OUTPUT_LIMIT)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _terminate_process_tree(proc)
                reader.join(timeout=5)
                try:
                    stream.close()
                except Exception:
                    pass
                raise
            reader.join(timeout=5)
            try:
                stream.close()
            except Exception:
                pass
            stdout = holder[0]
        else:
            try:
                stdout, _ = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                _terminate_process_tree(proc)
                raise
        result = subprocess.CompletedProcess(command, proc.returncode, stdout or "", None)
    if not quiet and (result.stdout or "").strip():
        print(redact(result.stdout.rstrip(), known), flush=True)
    if check and result.returncode != 0:
        tail = redact("\n".join((result.stdout or "").strip().splitlines()[-8:]), known)
        raise RuntimeError(
            f"fallo `{Path(str(cmd[0])).name}` (codigo {result.returncode})"
            + (f":\n{tail}" if tail else "")
        )
    return result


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


def _host_allowed(url, allowed):
    """Solo https, sin credenciales en la URL y en un host esperado."""
    try:
        parts = urllib.parse.urlsplit(str(url))
        port = parts.port
    except ValueError:
        return False
    if parts.scheme != "https" or parts.username or parts.password:
        return False
    if port not in (None, 443):
        return False
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        return False
    for entry in allowed:
        if entry.startswith("."):
            if host.endswith(entry):
                return True
        elif host == entry:
            return True
    return False


class _HFRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def __init__(self, allowed):
        super().__init__()
        self.allowed = tuple(allowed)

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _host_allowed(newurl, self.allowed):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _trusted_url(newurl):
            return None
        old_scheme = urllib.parse.urlsplit(req.full_url).scheme
        if old_scheme == "https" and urllib.parse.urlsplit(newurl).scheme != "https":
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPEN_STATE = threading.local()


def _open_remaining():
    state = getattr(_OPEN_STATE, "state", None)
    if state is None:
        return None
    remaining = state["deadline"] - time.monotonic()
    cap = state.get("max_timeout")
    return min(remaining, cap) if cap is not None else remaining


def _register_open_socket(sock):
    state = getattr(_OPEN_STATE, "state", None)
    if state is None:
        return
    with state["lock"]:
        state["sock"] = sock
        expired = state["expired"]
        remaining = state["deadline"] - time.monotonic()
        cap = state.get("max_timeout")
        if cap is not None:
            remaining = min(remaining, cap)
    if expired or remaining <= 0:
        try:
            sock.close()
        except OSError:
            pass
        raise TimeoutError("tiempo total agotado")
    try:
        sock.settimeout(max(0.001, remaining))
    except OSError:
        pass


class _BoundedHTTPConnection(http.client.HTTPConnection):
    def connect(self):
        remaining = _open_remaining()
        if remaining is not None:
            if remaining <= 0:
                raise TimeoutError("tiempo total agotado")
            self.timeout = max(0.001, remaining)
        super().connect()
        _register_open_socket(self.sock)


class _BoundedHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        remaining = _open_remaining()
        if remaining is not None:
            if remaining <= 0:
                raise TimeoutError("tiempo total agotado")
            self.timeout = max(0.001, remaining)
        super().connect()
        _register_open_socket(self.sock)


class _BoundedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_BoundedHTTPConnection, req)


class _BoundedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_BoundedHTTPSConnection, req, context=self._context)


def _open_with_deadline(opener, req, deadline, max_timeout=None):
    """Abre la peticion con la cota total cubriendo conexion y cabeceras."""
    now = time.monotonic()
    remaining = deadline - now
    if remaining <= 0:
        raise TimeoutError("tiempo total agotado")
    cap = remaining if max_timeout is None else max(0.001, float(max_timeout))
    state = {"deadline": deadline, "lock": threading.Lock(), "sock": None,
             "expired": False, "done": False, "max_timeout": cap}

    def expire():
        with state["lock"]:
            if state["done"] or state["expired"]:
                return
            state["expired"] = True
            sock = state["sock"]
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    timer = threading.Timer(remaining, expire)
    timer.daemon = True
    timer.start()
    _OPEN_STATE.state = state
    try:
        resp = opener.open(req, timeout=max(0.001, min(remaining, cap)))
        with state["lock"]:
            expired = state["expired"]
            state["done"] = True
        timer.cancel()
        if expired or time.monotonic() > deadline:
            with contextlib.suppress(Exception):
                resp.close()
            raise TimeoutError("tiempo total agotado")
        return resp
    except Exception:
        with state["lock"]:
            state["done"] = True
            expired = state["expired"]
        timer.cancel()
        if expired or time.monotonic() >= deadline:
            raise TimeoutError("tiempo total agotado") from None
        raise
    finally:
        _OPEN_STATE.state = None


def _read_bounded_bytes(resp, deadline, max_bytes=MAX_HTTP_RESPONSE):
    chunks = []
    total = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("tiempo total agotado")
        try:
            sock = resp.fp.raw._sock
            sock.settimeout(max(0.001, remaining))
        except Exception:
            pass
        read_one = getattr(resp, "read1", None)
        try:
            chunk = read_one(65536) if read_one is not None else resp.read(65536)
        except Exception as exc:
            if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
                raise TimeoutError("tiempo total agotado") from None
            raise
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("respuesta HTTP demasiado grande")
        chunks.append(chunk)
    return b"".join(chunks)


def _read_bounded(resp, deadline):
    return _read_bounded_bytes(resp, deadline).decode("utf-8", "replace")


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
    handlers = [_SafeRedirectHandler(), _BoundedHTTPHandler(), _BoundedHTTPSHandler()]
    if "127.0.0.1" in url or "localhost" in url:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    timeout_value = max(0.05, float(timeout))
    deadline = time.monotonic() + timeout_value
    try:
        with _open_with_deadline(opener, req, deadline, timeout_value) as resp:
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
        except Exception as body_exc:
            if isinstance(body_exc, TimeoutError) or time.monotonic() >= deadline:
                return None, None, "tiempo total agotado"
            raw = ""
        try:
            body = json.loads(raw) if raw.strip() else None
        except ValueError:
            body = None
        return exc.code, body, raw
    except Exception as exc:
        if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
            return None, None, "tiempo total agotado"
        return None, None, redact(str(exc))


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


def pid_alive(pid, starttime=None):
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
    if starttime:
        current = _proc_starttime(pid)
        if current is not None and str(current) != str(starttime):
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


SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)
TERMINATE_STOPPED = "stopped"
TERMINATE_NOT_OURS = "not-ours"
TERMINATE_FAILED = "failed"


def terminate_succeeded(result):
    """Acepta el tri-estado nuevo (y True de dobles de prueba antiguos)."""
    return result == TERMINATE_STOPPED or result is True


def _leader_pgid(pid):
    getpgid = getattr(os, "getpgid", None)
    if getpgid is None:
        return None
    try:
        pgid = getpgid(int(pid))
    except OSError:
        return None
    return int(pgid) if int(pgid) == int(pid) else None


def _proc_group_alive(pgid):
    if not pgid:
        return False
    proc = Path("/proc")
    try:
        entries = [entry for entry in proc.iterdir() if entry.name.isdigit()]
    except OSError:
        killpg = getattr(os, "killpg", None)
        if killpg is None:
            return False
        try:
            killpg(int(pgid), 0)
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return True
    for entry in entries:
        try:
            stat = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            after = stat.rsplit(")", 1)[1].split()
            if after[0] != "Z" and int(after[2]) == int(pgid):
                return True
        except (OSError, IndexError, ValueError):
            continue
    return False


def _termination_target_alive(pid, pgid=None, port=None):
    if pid_alive(pid):
        return True
    if pgid and _proc_group_alive(pgid):
        return True
    if port is not None:
        try:
            if port_in_use(port):
                return True
        except OSError:
            pass
    return False


def _signal_pid(pid, sig, pgid=None):
    if pgid is None:
        pgid = _leader_pgid(pid)
    if pgid and int(pgid) == int(pid):
        killpg = getattr(os, "killpg", None)
        if killpg is not None:
            try:
                killpg(int(pid), sig)
                return
            except OSError:
                pass
    try:
        os.kill(int(pid), sig)
    except OSError:
        pass


def terminate_pid(pid, label, identity=None, markers=(), grace=15, port=None):
    """Detiene solo el proceso verificado.

    Devuelve uno de tres estados:
      TERMINATE_STOPPED  proceso/grupo/puerto ya libres.
      TERMINATE_NOT_OURS el PID existe pero la identidad no coincide (no se toca).
      TERMINATE_FAILED   era nuestro pero sigue vivo o el puerto no se libero.
    """
    if not pid_alive(pid):
        if port is not None and port_in_use(port):
            log(f"{label}: el PID {pid} ya no existe pero el puerto {port} sigue ocupado.")
            return TERMINATE_FAILED
        return TERMINATE_STOPPED
    if not pid_matches(pid, identity, markers):
        if not pid_alive(pid):
            # El proceso pudo terminar entre la primera comprobacion y la
            # verificacion de identidad: ya no hay nada que detener.
            if port is not None and port_in_use(port):
                log(f"{label}: el PID {pid} ya no existe pero el puerto {port} sigue ocupado.")
                return TERMINATE_FAILED
            return TERMINATE_STOPPED
        log(f"No se detiene {label} (PID {pid}): la identidad del proceso no coincide.")
        return TERMINATE_NOT_OURS
    pgid = _leader_pgid(pid)
    log(f"Deteniendo {label} (PID {pid})...")
    _signal_pid(pid, signal.SIGTERM, pgid)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not _termination_target_alive(pid, pgid, port):
            return TERMINATE_STOPPED
        time.sleep(0.3)
    _signal_pid(pid, SIGKILL, pgid)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not _termination_target_alive(pid, pgid, port):
            return TERMINATE_STOPPED
        time.sleep(0.2)
    if not _termination_target_alive(pid, pgid, port):
        return TERMINATE_STOPPED
    log(f"No se pudo detener {label} (PID {pid}) por completo.")
    return TERMINATE_FAILED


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
    if isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            return int(value[0]), int(value[1])
        except (TypeError, ValueError):
            return None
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


def estimate_memory_gib(size_gib, kv_kib, context, backend="llamacpp", projection_gib=0.0,
                        kv_full_kib=0, kv_sliding_kib=0, kv_window=0, kv_cache="f16"):
    size = float(size_gib or 0)
    overhead = (max(2.4, size * .12) if backend == "llamacpp" else
                max(4.0, size * .07) if backend == "vllm-mistral-fork" else
                max(3.0, size * .08))
    ctx = max(0, int(context or 0))
    window = int(kv_window or 0)
    sliding = max(0.0, float(kv_sliding_kib or 0))
    if window and sliding:
        full = max(0.0, float(kv_full_kib or 0))
        kv_total_kib = full * ctx + sliding * min(ctx, window)
        kv = kv_total_kib / 1048576
    else:
        kv = ctx * max(0, float(kv_kib or 0)) / 1048576
    kv *= kv_cache_factor(kv_cache)
    return size + overhead + kv + max(0.0, float(projection_gib or 0))


def available_ram_gib():
    """Lee MemAvailable de /proc/meminfo en GiB (0.0 si no esta disponible)."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kib = int(line.split()[1])
                return max(0.0, kib / 1048576.0)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def estimate_n_cpu_moe(needed_gib, free_vram_gib, size_gib, block_count=0):
    """Estima --n-cpu-moe conservador a partir del exceso sobre la VRAM libre."""
    overflow = float(needed_gib or 0) - float(free_vram_gib or 0) * MEMORY_UTILIZATION
    if overflow <= 0:
        return 0
    size = max(float(size_gib or 0), 0.1)
    fraction = min(1.0, max(0.0, overflow / size))
    layers = int(block_count) if block_count and int(block_count) > 0 else 48
    return max(1, min(layers, math.ceil(fraction * layers * 1.1)))


def _estimate_for_params(params, context, backend=None, projection=None):
    if backend is None:
        backend = str(params.get("backend") or "llamacpp")
    if projection is None:
        projection = _projection_reserve(params) if backend == "llamacpp" else 0.0
    return estimate_memory_gib(
        params.get("size_gib"), _known_kv_kib(params), context, backend, projection,
        params.get("kv_full_kib") or 0, params.get("kv_sliding_kib") or 0,
        params.get("kv_window") or 0, kv_cache=params.get("kv_cache") or "f16")


def _known_kv_kib(params):
    """KV efectiva: si es desconocida, nunca por debajo del margen conservador."""
    try:
        kv = float(params.get("kv_kib") or 0)
    except (TypeError, ValueError):
        kv = 0.0
    if params.get("kv_known") is False or kv <= 0:
        return max(kv, UNKNOWN_KV_KIB)
    return kv


def _projection_reserve(params):
    """Reserva de VRAM del mmproj; conservadora si el catalogo no trae tamano."""
    if not params.get("mmproj_file"):
        return 0.0
    try:
        value = float(params.get("projection_gib") or 0)
    except (TypeError, ValueError):
        value = 0.0
    return value if value > 0 else 2.0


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
    projection = _projection_reserve(params) if backend == "llamacpp" else 0.0
    if vram and size:
        needed = _estimate_for_params(params, context, backend, projection)
        budget = vram * MEMORY_UTILIZATION
        if needed > budget:
            floor = _estimate_for_params(params, 4096, backend, projection)
            return ("limited", "reduce-context") if floor <= budget else ("incompatible", "vram")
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



def effective_kv_cache(params, gpu):
    """KV cache que el motor aplicara de verdad; lo demas se estima y lanza en auto."""
    kv = str(params.get("kv_cache") or "auto").strip().lower()
    if kv in ("auto", "f16"):
        return kv
    if str(params.get("format") or "gguf") != "safetensors":
        if kv in ("q8_0", "q4_0"):
            return kv
        log(f"Aviso: KV cache {kv} no se aplica a GGUF; se usa auto.")
        return "auto"
    if kv != "fp8":
        log(f"Aviso: KV cache {kv} no se aplica a Safetensors; se usa auto.")
        return "auto"
    cc = parse_compute_capability(gpu.get("compute_capability"), gpu.get("name"))
    if cc is not None and cc >= (8, 9):
        return kv
    found = f"{cc[0]}.{cc[1]}" if cc else "desconocida"
    log(f"Aviso: KV cache fp8 requiere GPU CC >= 8.9 (detectada {found}); se usa auto.")
    return "auto"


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
    size_gib = float(params.get("size_gib") or 0)
    if size_gib <= 0:
        raise RuntimeError(
            "Tamano del modelo desconocido; indica --size-gib para calcular el "
            "contexto sin riesgo de OOM.")
    if vram_mib <= 0:
        raise RuntimeError(
            "VRAM de la GPU desconocida; no se puede calcular el contexto con seguridad.")
    if str(params.get("format") or "gguf") == "safetensors":
        # Gating ANTES de instalar/descargar: una GPU incompatible no debe
        # provocar la descarga de decenas de GB.
        state, reason = gpu_compatibility(params, gpu, requested or 4096)
        if state == "incompatible":
            raise RuntimeError(incompatible_message(params, gpu, reason))
        limit = int(params.get("context_limit") or 32768)
        options = ([requested] + [n for n in CONTEXT_OPTIONS if n < requested]) if requested else list(CONTEXT_OPTIONS)
        for option in options:
            if option <= limit and (not requested or option <= requested):
                needed = _estimate_for_params(params, option, str(params.get("backend") or "vllm"))
                if needed <= vram_mib / 1024 * MEMORY_UTILIZATION:
                    log(f"Contexto Safetensors: {option} (limite {limit}, "
                        f"VRAM {vram_mib / 1024:.1f} GiB, estimacion {needed:.1f} GiB)")
                    return option
        raise RuntimeError(incompatible_message(params, gpu, "vram"))
    limit = int(params.get("context_limit") or 0)
    effective_limit = limit if limit > 0 else 32768
    if requested > 0 and requested > effective_limit:
        log(f"Contexto solicitado {requested} supera el limite del modelo {effective_limit}; se ajusta a {effective_limit}.")
        requested = effective_limit
    projection = _projection_reserve(params)
    if size_gib > 0 and vram_mib > 0:
        # GGUF con la misma reserva 0.92 que el motor: peso + runtime + KV + mmproj.
        budget = vram_mib / 1024 * MEMORY_UTILIZATION
        if params.get("cpu_offload"):
            ram_avail = available_ram_gib()
            if ram_avail > 0:
                budget += ram_avail * 0.75
        options = ([requested] + [n for n in CONTEXT_OPTIONS if n < requested]
                   if requested > 0 else list(CONTEXT_OPTIONS))
        floor = _estimate_for_params(params, 4096, "llamacpp", projection)
        if floor > budget:
            raise RuntimeError(incompatible_message(params, gpu, "vram"))
        for option in options:
            if option > effective_limit:
                continue
            needed = _estimate_for_params(params, option, "llamacpp", projection)
            if needed <= budget:
                log(f"Contexto {'solicitado' if requested > 0 else 'automatico'} GGUF: {option} "
                    f"(limite {effective_limit}, VRAM {vram_mib / 1024:.1f} GiB, "
                    f"estimacion {needed:.1f} GiB)")
                return option
        raise RuntimeError(incompatible_message(params, gpu, "vram"))
    raise RuntimeError("No se pudo calcular un contexto valido.")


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
    env = _env_without_hf_token()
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


def _extract_llama(tag_dir, archives):
    """Extrae siempre los archivos verificados en un directorio nuevo y lo reemplaza."""
    tag_dir = Path(tag_dir)
    parent = tag_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".llama-{tag_dir.name}-", dir=str(parent)))
    backup = None
    try:
        for archive, filename in archives:
            log(f"Extrayendo {filename}...")
            with Heartbeat(f"Extrayendo {filename}"):
                run(["tar", "-xzf", str(archive), "-C", temp_dir], timeout=1200)
        if find_llama_server(temp_dir) is None:
            raise RuntimeError("No se encontro llama-server tras extraer.")
        if tag_dir.exists() or tag_dir.is_symlink():
            backup = parent / f"{tag_dir.name}.old-{secrets.token_hex(4)}"
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            os.replace(str(tag_dir), str(backup))
        try:
            os.replace(str(temp_dir), str(tag_dir))
        except BaseException:
            if backup is not None and backup.exists() and not tag_dir.exists():
                try:
                    os.replace(str(backup), str(tag_dir))
                    backup = None
                except OSError:
                    pass
            raise
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
            backup = None
        return tag_dir
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        if backup is not None and backup.exists():
            # Restaurar si algo fallo antes del reemplazo definitivo.
            if not tag_dir.exists():
                try:
                    os.replace(str(backup), str(tag_dir))
                except OSError:
                    pass
            else:
                shutil.rmtree(backup, ignore_errors=True)


def ensure_llama(tag):
    tag = str(tag or "b13489")
    if not SAFE_TAG_RE.fullmatch(tag):
        raise RuntimeError(f"Release de llama.cpp no valida: {tag!r}.")
    hashes = LLAMA_ASSET_SHA256.get(tag)
    if not hashes:
        raise RuntimeError(
            f"Release de llama.cpp no fijada: {tag!r}. Este cliente solo admite "
            "releases con SHA-256 conocido.")
    tag_dir = WORK / f"llama-{tag}"
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    archives = []
    for filename, label in llama_assets(tag):
        expected_hash = hashes.get(filename)
        if not expected_hash:
            raise RuntimeError(f"Sin SHA-256 fijado para {filename}.")
        archive = DOWNLOADS / filename
        archive_ok = False
        if archive.is_file() and not archive.is_symlink():
            try:
                with Heartbeat(f"Comprobando SHA-256 de {filename}"):
                    archive_ok = sha256_file(archive).lower() == expected_hash.lower()
            except OSError:
                archive_ok = False
        if not archive_ok:
            try:
                archive.unlink(missing_ok=True)
            except OSError:
                pass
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
            with Heartbeat(f"Comprobando SHA-256 de {filename}"):
                actual_hash = sha256_file(archive).lower()
            if actual_hash != expected_hash.lower():
                try:
                    archive.unlink()
                except OSError:
                    pass
                raise RuntimeError(
                    f"SHA-256 no coincide para {filename}: esperado {expected_hash}, "
                    f"obtenido {actual_hash}.")
        archives.append((archive, filename))
    # Los binarios extraidos nunca se reutilizan sin re-extraer desde los
    # archivos fijados por SHA-256 (un binario corrupto se repara siempre).
    _extract_llama(tag_dir, archives)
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

def _installed_dist_version(name):
    try:
        from importlib import metadata
        return str(metadata.version(name))
    except Exception:
        return ""


def _hf_hub_usable():
    """Devuelve (modulo, motivo). Solo acepta las versiones fijadas."""
    try:
        import huggingface_hub
        import hf_xet  # noqa: F401
    except Exception as exc:
        return None, "no importable: " + exc.__class__.__name__
    if not hasattr(huggingface_hub, "hf_hub_download"):
        return None, "huggingface_hub sin hf_hub_download"
    hub_version = (_installed_dist_version("huggingface_hub")
                   or str(getattr(huggingface_hub, "__version__", "") or ""))
    xet_version = (_installed_dist_version("hf-xet")
                   or str(getattr(hf_xet, "__version__", "") or ""))
    if hub_version != HF_HUB_VERSION:
        return None, (f"huggingface_hub {hub_version or 'desconocida'} "
                      f"!= {HF_HUB_VERSION}")
    if xet_version != HF_XET_VERSION:
        return None, f"hf-xet {xet_version or 'desconocida'} != {HF_XET_VERSION}"
    return huggingface_hub, ""


def _reimport_if_real(name, importlib):
    """Recarga un paquete real tras pip; deja intactos modulos simulados en tests."""
    loaded = sys.modules.get(name)
    if loaded is not None and getattr(loaded, "__spec__", None) is None:
        return
    for module_name in list(sys.modules):
        if module_name == name or module_name.startswith(name + "."):
            sys.modules.pop(module_name, None)
    try:
        importlib.import_module(name)
    except Exception:
        pass


def ensure_hf_hub():
    hub, reason = _hf_hub_usable()
    if hub is not None:
        return hub
    if reason and not reason.startswith("no importable"):
        log(f"huggingface_hub fuera del pin fijado ({reason}); se reinstala...")
    else:
        log("Instalando huggingface_hub[hf_xet] (para descargar el GGUF)...")
    with Heartbeat("Instalando huggingface_hub"):
        run(_pip_install_cmd(HF_HUB_PINS), timeout=600)
    import importlib
    importlib.invalidate_caches()
    _reimport_if_real("hf_xet", importlib)
    _reimport_if_real("huggingface_hub", importlib)
    hub, reason = _hf_hub_usable()
    if hub is None:
        raise RuntimeError(
            "No se pudo dejar huggingface_hub en los pins fijados "
            f"(huggingface_hub=={HF_HUB_VERSION}, hf-xet=={HF_XET_VERSION}): {reason}.")
    return hub


def _models_in_drive():
    return str(MODELS).startswith("/content/drive/")


def _hf_sibling_expected(repo, filename):
    """Tamano y sha256 esperados de un archivo segun la API publica de HF."""
    if os.environ.get("BRIDGE_OFFLINE"):
        return None, ""
    url = ("https://huggingface.co/api/models/"
           + urllib.parse.quote(str(repo), safe="/") + "?blobs=true")
    if not _host_allowed(url, HF_TRUSTED_HOSTS):
        return None, ""
    headers = {"User-Agent": "colab-bridge/agent", "Accept": "application/json"}
    request = urllib.request.Request(url, headers=headers)
    token = _hf_download_token()
    if token:
        # El token pertenece a huggingface.co, nunca al destino de un redirect.
        request.add_unredirected_header("Authorization", "Bearer " + token)
    opener = urllib.request.build_opener(_HFRedirectHandler(HF_TRUSTED_HOSTS),
                                         _BoundedHTTPSHandler())
    deadline = time.monotonic() + 15
    try:
        with _open_with_deadline(opener, request, deadline, 15) as response:
            raw = _read_bounded_bytes(response, deadline, 2 * 1024 * 1024)
    except Exception:
        return None, ""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, ""
    siblings = data.get("siblings") if isinstance(data, dict) else None
    for item in siblings or []:
        if not isinstance(item, dict) or item.get("rfilename") != filename:
            continue
        size = item.get("size")
        size = size if type(size) is int and size > 0 else None
        lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
        digest = str(lfs.get("sha256") or lfs.get("oid") or "").lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            digest = ""
        return size, digest
    return None, ""


def _cached_gguf_ok(path, expected_size=None, expected_hash=""):
    has_size = type(expected_size) is int and expected_size > 1024 * 1024
    expected_hash = str(expected_hash or "").lower()
    has_hash = bool(expected_hash and re.fullmatch(r"[0-9a-f]{64}", expected_hash))
    if not has_size and not has_hash:
        return False
    try:
        st = path.stat()
        actual = st.st_size
        if actual <= 1024 * 1024:
            return False
        if has_size and actual != expected_size:
            return False
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                return False
        if has_hash:
            sidecar = _read_verified_sidecar(path.parent)
            entry = sidecar.get(path.name)
            if not _sidecar_entry_matches(entry, st, expected_hash):
                if _sha256_file(path) != expected_hash:
                    return False
                sidecar[path.name] = {
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "sha256": expected_hash,
                }
                _write_verified_sidecar(path.parent, sidecar)
        return True
    except OSError:
        return False


def ensure_model(repo, filename, expected_size=None, expected_hash=None):
    repo = validate_repo(repo)
    filename = validate_filename(filename, "gguf")
    if expected_size in (None, ""):
        expected_size = None
    else:
        if isinstance(expected_size, bool):
            raise RuntimeError("Tamano esperado GGUF no valido.")
        try:
            expected_size = int(expected_size)
        except (TypeError, ValueError):
            raise RuntimeError("Tamano esperado GGUF no valido.")
        if expected_size <= 0:
            raise RuntimeError("Tamano esperado GGUF no valido.")
    expected_hash = str(expected_hash or "").lower()
    if expected_hash and not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise RuntimeError("Hash esperado GGUF no valido.")
    folder = MODELS / repo
    cached = folder / filename
    verify_size, verify_hash = expected_size, expected_hash

    def fill_expected():
        nonlocal verify_size, verify_hash
        if verify_size is None or not verify_hash:
            api_size, api_hash = _hf_sibling_expected(repo, filename)
            if verify_size is None:
                verify_size = api_size
            if not verify_hash:
                verify_hash = api_hash

    if _models_in_drive() and cached.is_file():
        fill_expected()
        if _cached_gguf_ok(cached, verify_size, verify_hash):
            log("Reutilizando GGUF de Google Drive (tamano/hash verificados).")
            return cached
        if verify_size is None and not verify_hash:
            # Sin datos con los que comparar no hay motivo para borrarlo: el
            # cliente de Hugging Face decide si la copia sirve.
            log(f"No se pudo consultar el tamano/hash esperado de {filename}; "
                "se conserva la copia de Google Drive.")
        else:
            log(f"GGUF en Google Drive no coincide con el tamano/hash esperado de "
                f"{filename}; se descarta y se vuelve a descargar.")
            try:
                cached.unlink()
            except OSError:
                pass
    hub = ensure_hf_hub()
    try:
        hub.utils.disable_progress_bars()
    except Exception:
        pass
    folder.mkdir(parents=True, exist_ok=True)
    _drop_stale_incompletes(folder, [filename])

    baseline_bytes = _download_progress_bytes(folder, [filename], include_incomplete=False)

    def progress(now, current, started):
        log(f"TRANSFER_GIB={current / 1024**3:.2f}")
        log(f"Descargando {filename}... ({int(now - started)} s)")

    log(f"Descargando {repo} :: {filename} (se reutiliza si ya esta completo)...")
    if isinstance(hub, types.ModuleType):
        payload = {"mode": "gguf", "repo_id": str(repo), "filename": filename,
                   "local_dir": str(folder)}
        token = _hf_download_token()
        if token:
            payload["token"] = token
        _run_hf_download_worker(
            filename, payload,
            lambda: max(0, _download_progress_bytes(folder, [filename]) - baseline_bytes),
            progress=progress, interval=3.0,
        )
        path = folder / filename
    else:
        token = _hf_download_token()
        extra = {"token": token} if token else {}
        path = Path(hub.hf_hub_download(repo_id=str(repo), filename=filename,
                                        local_dir=str(folder), **extra))
    if not path.is_file() or path.stat().st_size < 1024 * 1024:
        raise RuntimeError(f"La descarga de {filename} no produjo un archivo valido.")
    fill_expected()
    if verify_size is not None or verify_hash:
        if not _cached_gguf_ok(path, verify_size, verify_hash):
            try:
                path.unlink()
            except OSError:
                pass
            raise RuntimeError(
                f"El GGUF {filename} no coincide con el tamano/hash esperado; se descarta.")
    else:
        try:
            with path.open("rb") as stream:
                magic = stream.read(4)
        except OSError:
            magic = b""
        if magic != b"GGUF":
            raise RuntimeError(f"El GGUF {filename} no tiene cabecera GGUF valida.")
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


def _sha256_file(path):
    with Path(path).open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256()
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
    needs_hash = bool(hashes and any(hashes))
    sidecar = _read_verified_sidecar(folder) if needs_hash else {}
    to_hash = []
    for index, filename in enumerate(files):
        path = folder / filename
        if not path.is_file():
            return False
        try:
            st = path.stat()
            actual = st.st_size
        except OSError:
            return False
        if actual <= 0:
            return False
        if sizes:
            if actual != sizes[index]:
                return False
        elif filename.lower().endswith(".safetensors") and actual < 1024 * 1024:
            return False
        if needs_hash and hashes[index]:
            expected_hash = hashes[index]
            if not _sidecar_entry_matches(sidecar.get(filename), st, expected_hash):
                to_hash.append((filename, path, st, expected_hash))
    if not to_hash:
        return True
    with Heartbeat("Comprobando SHA-256 de Safetensors"):
        def _check_one(item):
            filename, path, st, expected_hash = item
            try:
                ok = _sha256_file(path) == expected_hash
            except OSError:
                return None
            return (filename, st, expected_hash) if ok else None

        if len(to_hash) == 1:
            results = [_check_one(to_hash[0])]
        else:
            workers = min(4, len(to_hash))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_check_one, to_hash))
        if any(item is None for item in results):
            return False
        for filename, st, expected_hash in results:
            sidecar[filename] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": expected_hash,
            }
        _write_verified_sidecar(folder, sidecar)
    return True


def _discard_bad_safetensors(folder, files, sizes, hashes):
    """Borra los archivos que no cumplen el manifiesto; devuelve sus nombres.

    huggingface_hub da por buena una copia local si coinciden sus metadatos:
    sin borrarla, cada reintento volveria a fallar con el mismo archivo.
    """
    folder = Path(folder)
    sidecar = _read_verified_sidecar(folder)
    changed = False
    bad = []
    for index, filename in enumerate(files):
        path = folder / filename
        try:
            info = path.stat()
            actual = info.st_size
            wrong = actual <= 0
            if not wrong and sizes:
                wrong = actual != sizes[index]
            elif (not wrong and not sizes
                  and filename.lower().endswith(".safetensors")
                  and actual < 1024 * 1024):
                # Mismo criterio minimo que safetensors_cached cuando no hay manifiesto.
                wrong = True
            expected = hashes[index] if hashes else ""
            if not wrong and expected and not _sidecar_entry_matches(
                    sidecar.get(filename), info, expected):
                wrong = _sha256_file(path) != expected
                if not wrong:
                    sidecar[filename] = {"size": info.st_size, "mtime_ns": info.st_mtime_ns,
                                         "sha256": expected}
                    changed = True
            if wrong:
                path.unlink()
                bad.append(filename)
        except OSError:
            continue
    if changed:
        _write_verified_sidecar(folder, sidecar)
    return bad


def ensure_safetensors(repo, files, download_gib=0, sizes=None, hashes=None, verified=False,
                       cache_checked=False):
    """Descarga HF -> VM (nunca via PC local), con progreso; no repite archivos completos.

    Solo los archivos necesarios (allow_patterns); si ya estan completos en
    la VM o en Drive se reutilizan sin descargar duplicados. Con
    `cache_checked=True` el llamador ya verifico la cache (y su hash): no se
    hashea dos veces seguidas antes de descargar.
    """
    repo = validate_repo(repo)
    files = validate_model_files(files)
    sizes, hashes = _normalize_expected(files, sizes, hashes)
    folder = MODELS / str(repo)
    if cache_checked:
        if verified:
            log(f"Reutilizando modelo Safetensors ya descargado: {repo}")
            return folder
    else:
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
    _drop_stale_incompletes(folder, files)
    total = float(download_gib or 0) * 1024**3
    last = [0, 0.0]

    def downloaded_bytes():
        total_done = 0
        for name in files:
            try:
                path = folder / name
                if path.is_file():
                    total_done += path.stat().st_size
            except OSError:
                pass
        return total_done

    def progress(now, done, started):
        speed = max(0.0, (done - last[0]) / max(1.0, now - last[1]))
        last[0], last[1] = done, now
        log(f"TRANSFER_GIB={done / 1024**3:.2f}")
        percent = f" · {min(99, int(100 * done / total))}%" if total else ""
        log(f"Descargando {repo} en la VM: {done / 1024**3:.2f} GiB{percent} · "
            f"{speed / 1024**2:.1f} MiB/s · {int(now - started)} s")

    baseline_bytes = _download_progress_bytes(folder, files, include_incomplete=False)
    started_at = time.monotonic()
    last[1] = started_at
    log(f"Descargando {repo} directamente de Hugging Face a la VM "
        f"({len(files)} archivos; los ya completos no se repiten)...")
    if isinstance(hub, types.ModuleType):
        payload = {"mode": "snapshot", "repo_id": str(repo), "local_dir": str(folder),
                   "allow_patterns": files}
        token = _hf_download_token()
        if token:
            payload["token"] = token
        _run_hf_download_worker(
            repo, payload,
            lambda: max(0, _download_progress_bytes(folder, files) - baseline_bytes),
            progress=progress, interval=5.0,
        )
    else:
        token = _hf_download_token()
        extra = {"token": token} if token else {}
        hub.snapshot_download(repo_id=str(repo), local_dir=str(folder),
                              allow_patterns=files, **extra)
    if not safetensors_cached(folder, files, sizes, hashes):
        bad = _discard_bad_safetensors(folder, files, sizes, hashes)
        raise RuntimeError("La descarga Safetensors no produjo todos los archivos "
                           "necesarios o no coinciden su tamano/hash; reintenta y solo se "
                           "bajara lo que falte."
                           + (f" Descartados: {', '.join(bad[:5])}." if bad else ""))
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
        ["git", "clone", "--filter=blob:none", "--no-checkout", MISTRAL_FORK_REPO, target],
        ["git", "-C", target, "fetch", "--depth", "1", "origin",
         MISTRAL_FORK_WHEEL_COMMIT],
        ["git", "-C", target, "checkout", "--detach", MISTRAL_FORK_WHEEL_COMMIT],
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
         *MISTRAL_FORK_BUILD_PINS],
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
         "-e", target, "--no-build-isolation", *MISTRAL_FORK_RUNTIME_PINS],
    ]


def _is_build_artifact(path):
    path = path.replace("\\", "/").strip().strip('"')
    parts = [part for part in path.split("/") if part]
    if any(part.endswith(".egg-info") or part in ("build", ".eggs", "__pycache__")
           for part in parts):
        return True
    return path.endswith((".pyc", ".pyo"))


def _git_clone_valid(target, allow_build_artifacts=False):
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
        if clean.returncode != 0:
            return False
        status = run(["git", "-C", str(target), "status", "--porcelain",
                      "--untracked-files=all"], quiet=True, check=False, timeout=30)
        if status.returncode != 0:
            return False
        for line in (status.stdout or "").splitlines():
            if not line.strip():
                continue
            code, path = line[:2], line[3:].strip() if len(line) > 3 else ""
            if code != "??":
                return False
            # Un clon editable solo puede tener artefactos de build de pip;
            # cualquier archivo untracked (codigo incluido) invalida el clon.
            if not (allow_build_artifacts and _is_build_artifact(path)):
                return False
        return True
    except Exception:
        return False


def _run_vllm_version_process(exe, timeout=30):
    popen_kwargs = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        [str(exe), "--version"],
        env=_env_without_hf_token(),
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
        return "timeout", ""
    output = (stdout or "").strip()
    return ("ok" if proc.returncode == 0 else "error"), output


def _vllm_version_status(timeout=30, backend=None):
    """('ok'|'error'|'timeout'|'missing'|'unknown', salida de vllm --version)."""
    exe = _backend_vllm_bin(backend) if backend else shutil.which("vllm")
    if not exe:
        return "missing", ""
    try:
        return _run_vllm_version_process(exe, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", ""
    except Exception:
        return "unknown", ""


def _vllm_package_roots():
    roots = []
    try:
        import importlib.util
        spec = importlib.util.find_spec("vllm")
        if spec is not None:
            for location in spec.submodule_search_locations or ():
                path = Path(location)
                if path.is_dir():
                    roots.append(path)
            if not roots and spec.origin:
                path = Path(spec.origin).parent
                if path.is_dir():
                    roots.append(path)
    except Exception:
        pass
    return roots


def _vllm_content_digest(extra_roots=()):
    """SHA-256 del arbol de codigo vLLM (ficheros clave, no solo el launcher)."""
    roots = []
    for root in list(extra_roots) + _vllm_package_roots():
        path = Path(root)
        if not path.is_dir():
            continue
        resolved = str(path.resolve())
        if resolved not in roots:
            roots.append(resolved)
    digest = hashlib.sha256()
    files = 0
    for root in sorted(roots):
        root_path = Path(root)
        try:
            entries = sorted(root_path.rglob("*"),
                             key=lambda p: p.relative_to(root_path).as_posix())
        except OSError:
            return ""
        for path in entries:
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(root_path)
            if any(part in (".git", "__pycache__", "build") or part.endswith(".egg-info")
                   for part in rel.parts):
                continue
            if path.suffix in (".pyc", ".pyo"):
                continue
            digest.update(rel.as_posix().encode("utf-8"))
            digest.update(b"\0")
            try:
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
            except OSError:
                return ""
            digest.update(b"\0")
            files += 1
    return digest.hexdigest() if files else ""


def _vllm_works():
    status, _ = _vllm_version_status(timeout=30)
    return status == "ok"


def ensure_vllm(backend):
    """Instala el motor en un venv aislado en la VM y solo cuando hace falta."""
    marker = WORK / f".backend-{backend}.json"
    marker_data = read_json(marker)
    venv_dir = _backend_venv_dir(backend)
    venv_python = _venv_python_path(venv_dir)
    venv_vllm_candidate = (venv_dir / "Scripts" / "vllm.exe" if os.name == "nt"
                           else venv_dir / "bin" / "vllm")
    using_venv_bin = venv_vllm_candidate.is_file()
    bin_path = _backend_vllm_bin(backend)
    bin_hash = ""
    if bin_path and Path(bin_path).is_file():
        try:
            bin_hash = sha256_file(bin_path)
        except OSError:
            bin_hash = ""
    target = WORK / "mistral5-vllm"
    extra_roots = (target,) if backend == "vllm-mistral-fork" else ()
    package_hash = _vllm_content_digest(extra_roots)
    marker_ok = bool(
        bin_path and bin_hash and isinstance(marker_data, dict)
        and marker_data.get("backend") == backend
        and marker_data.get("vllm_bin_sha256") == bin_hash
        and marker_data.get("vllm_package_sha256") == package_hash
        and (backend != "vllm-mistral-fork"
             or marker_data.get("wheel_commit") == MISTRAL_FORK_WHEEL_COMMIT)
        and (backend != "vllm"
             or marker_data.get("vllm_version") == VLLM_VERSION))
    if marker_ok and backend == "vllm-mistral-fork":
        marker_ok = _git_clone_valid(target, allow_build_artifacts=True)
    if marker_ok:
        status, current = (_vllm_version_status(timeout=30, backend=backend)
                           if using_venv_bin else _vllm_version_status(timeout=30))
        stored = marker_data.get("version_output")
        if status == "ok" and (not stored or stored == current):
            log(f"Motor {backend} ya instalado en la VM; se reutiliza.")
            return
        # Un timeout/error de `vllm --version` con marker valido no demuestra
        # que el motor este sano: se reinstala en lugar de reutilizarlo.
        log(f"Aviso: `vllm --version` devolvio {status}; se reinstala {backend}.")
    # Cada backend tiene su propio venv aislado: solo se invalida su marker.
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        pass
    WORK.mkdir(parents=True, exist_ok=True)
    if backend not in ("vllm-mistral-fork", "vllm"):
        raise RuntimeError(f"Motor Safetensors desconocido: {backend!r}")
    if not venv_python.is_file():
        log(f"Creando entorno virtual aislado para {backend} en {venv_dir}...")
        with Heartbeat(f"Creando venv para {backend}"):
            run([sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)],
                timeout=300)
    if backend == "vllm-mistral-fork":
        log("Instalando el fork oficial de vLLM de Mistral en la VM "
            "(commit fijado, puede tardar varios minutos)...")
        commands = mistral_fork_install_commands(WORK)
        env = dict(os.environ, VLLM_USE_PRECOMPILED="1",
                   VLLM_PRECOMPILED_WHEEL_COMMIT=MISTRAL_FORK_WHEEL_COMMIT)
        if not _git_clone_valid(target):
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            elif target.exists():
                target.unlink(missing_ok=True)
            tmp = target.with_name(target.name + f".tmp-{os.getpid()}")
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            try:
                with Heartbeat("Instalando vLLM (fork Mistral)"):
                    for command in commands[:3]:
                        git_cmd = [str(part).replace(str(target), str(tmp))
                                   for part in command]
                        run(git_cmd, env=env, timeout=1200 if command[:2] == ["git", "clone"] else 600)
                if not _git_clone_valid(tmp):
                    raise RuntimeError("El clon del fork de Mistral quedo incompleto; se reintentara.")
                os.replace(str(tmp), str(target))
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        with Heartbeat("Instalando vLLM (fork Mistral)"):
            run(_pip_install_cmd(MISTRAL_FORK_BUILD_PINS, python_exe=venv_python),
                env=env, timeout=3600)
        with Heartbeat("Instalando vLLM (fork Mistral)"):
            run(_pip_install_cmd(MISTRAL_FORK_RUNTIME_PINS, python_exe=venv_python,
                                 extra_args=("-e", str(target), "--no-build-isolation")),
                env=env, timeout=3600)
    elif backend == "vllm":
        log(f"Instalando vLLM {VLLM_VERSION} en la VM (puede tardar varios minutos)...")
        with Heartbeat("Instalando vLLM"):
            run(_pip_install_cmd(VLLM_PINS, python_exe=venv_python), timeout=3600)
    installed_bin = _backend_vllm_bin(backend)
    if not installed_bin:
        raise RuntimeError(f"La instalacion de {backend} no dejo el comando vllm en el venv ni en PATH.")
    try:
        installed_hash = (sha256_file(installed_bin)
                          if installed_bin and Path(installed_bin).is_file() else "")
    except OSError:
        installed_hash = ""
    status, version_output = (_vllm_version_status(timeout=120, backend=backend)
                              if venv_vllm_candidate.is_file()
                              else _vllm_version_status(timeout=120))
    if status not in ("ok", "unknown"):
        raise RuntimeError(f"La instalacion de {backend} no dejo un comando vllm funcional.")
    installed_package = _vllm_content_digest(extra_roots)
    write_json(marker, {"backend": backend,
                        "version_output": version_output,
                        "wheel_commit": MISTRAL_FORK_WHEEL_COMMIT
                        if backend == "vllm-mistral-fork" else "",
                        "vllm_version": VLLM_VERSION if backend == "vllm" else "",
                        "vllm_bin_sha256": installed_hash,
                        "vllm_package_sha256": installed_package,
                        "venv_dir": str(venv_dir),
                        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


_DEEPSEEK_ARCHITECTURES = frozenset({
    "deepseekv2forcausallm", "deepseekv3forcausallm", "deepseekv32forcausallm",
})
_DEEPSEEK_MODEL_TYPES = frozenset({
    "deepseek_v2", "deepseek_v3", "deepseek_v32",
})
_QWEN_ARCHITECTURES = frozenset({
    "qwen2forcausallm", "qwen2moeforcausallm",
    "qwen2vlforconditionalgeneration", "qwen2_5_vlforconditionalgeneration",
    "qwen3forcausallm", "qwen3moeforcausallm",
    "qwen3vlforconditionalgeneration", "qwen3vlmoeforconditionalgeneration",
})
_QWEN_MODEL_TYPES = frozenset({
    "qwen2", "qwen2_moe", "qwen2_vl", "qwen2_5_vl",
    "qwen3", "qwen3_moe", "qwen3_vl", "qwen3_vl_moe",
})
_QWEN3_ARCHITECTURES = frozenset({
    "qwen3forcausallm", "qwen3moeforcausallm",
    "qwen3vlforconditionalgeneration", "qwen3vlmoeforconditionalgeneration",
})
_QWEN3_MODEL_TYPES = frozenset({
    "qwen3", "qwen3_moe", "qwen3_vl", "qwen3_vl_moe",
})
_QWEN35_ARCHITECTURES = frozenset({
    "qwen3_5forcausallm", "qwen3_5moeforcausallm",
})
_QWEN35_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_moe", "qwen3.5", "qwen3.5_moe"})
_NEMOTRON_ARCHITECTURES = frozenset({
    "nemotronhforcausallm", "nemotronforcausallm", "cascadeforcausallm",
})
_NEMOTRON_MODEL_TYPES = frozenset({
    "nemotron_h", "nemotron", "nemotronh", "cascade3", "cascade_3",
})
_LLAMA_ARCHITECTURES = frozenset({"llamaforcausallm"})
_LLAMA_MODEL_TYPES = frozenset({"llama"})
_MIXTRAL_ARCHITECTURES = frozenset({"mixtralforcausallm"})
_MIXTRAL_MODEL_TYPES = frozenset({"mixtral"})
_MISTRAL_ARCHITECTURES = frozenset({
    "mistralforcausallm", "mistral3forcausallm",
    "pixtralforconditionalgeneration",
})
_MISTRAL_MODEL_TYPES = frozenset({"mistral", "mistral3", "pixtral"})
_GLM_ARCHITECTURES = frozenset({"glm4forcausallm"})
_GLM_MODEL_TYPES = frozenset({"glm4"})
_GPTOSS_ARCHITECTURES = frozenset({"gptossforcausallm"})
_GPTOSS_MODEL_TYPES = frozenset({"gpt_oss"})
_CASCADE_REPO_RE = re.compile(
    r"(?:^|[/\s_-])(?:nemotron[-_ ]labs[-_ ])?cascade[-_ ]?3(?:[/\s_.-]|$)")


def _family(arch, kind, architectures, model_types):
    return arch in architectures or kind in model_types


def _repo_marks_qwen35_or_cascade(repo_text):
    return (any(tag in repo_text for tag in ("qwen3.5", "qwen3_5"))
            or bool(_CASCADE_REPO_RE.search(repo_text)))


def _reasoning_parsers_allowed(arch, kind, repo_text, backend=""):
    """Parsers de razonamiento verificados para la familia exacta del modelo."""
    allowed = set()
    if backend == "vllm-mistral-fork":
        return {"mistral"}
    if _repo_marks_qwen35_or_cascade(repo_text):
        return allowed  # Qwen3.5/Cascade 3 no tienen parser verificado
    if _family(arch, kind, _QWEN35_ARCHITECTURES, _QWEN35_MODEL_TYPES):
        return allowed
    if _family(arch, kind, _NEMOTRON_ARCHITECTURES, _NEMOTRON_MODEL_TYPES):
        return allowed
    if _family(arch, kind, _DEEPSEEK_ARCHITECTURES, _DEEPSEEK_MODEL_TYPES):
        allowed.update({"deepseek_r1", "deepseek_v3"})
    if _family(arch, kind, _QWEN_ARCHITECTURES, _QWEN_MODEL_TYPES):
        if _family(arch, kind, _QWEN3_ARCHITECTURES, _QWEN3_MODEL_TYPES):
            allowed.add("qwen3")
        allowed.add("deepseek_r1")
    if _family(arch, kind, _LLAMA_ARCHITECTURES, _LLAMA_MODEL_TYPES):
        allowed.add("deepseek_r1")
    if _family(arch, kind, _MISTRAL_ARCHITECTURES, _MISTRAL_MODEL_TYPES):
        allowed.add("mistral")
    if _family(arch, kind, _GLM_ARCHITECTURES, _GLM_MODEL_TYPES):
        allowed.add("glm45")
    if _family(arch, kind, _GPTOSS_ARCHITECTURES, _GPTOSS_MODEL_TYPES):
        allowed.add("openai_gptoss")
    return allowed


def reasoning_parser_for(backend, architecture="", model_type="", requested="", repo=""):
    # La arquitectura/model_type exactos deciden la familia; el repo solo
    # desempata la variante de razonamiento (R1, Thinking, Magistral...).
    arch = str(architecture or "").strip().lower()
    kind = str(model_type or "").strip().lower()
    repo_text = str(repo or "").lower()
    if backend == "vllm-mistral-fork":
        if requested:
            parser = str(requested)
            if parser not in REASONING_PARSERS:
                raise RuntimeError(f"Parser de razonamiento no permitido: {parser!r}.")
            if parser != "mistral":
                raise RuntimeError(
                    f"Parser de razonamiento no permitido para este modelo: {parser!r}.")
        return "mistral"
    repo_override = _repo_marks_qwen35_or_cascade(repo_text)
    qwen35 = _family(arch, kind, _QWEN35_ARCHITECTURES, _QWEN35_MODEL_TYPES) or any(
        tag in repo_text for tag in ("qwen3.5", "qwen3_5"))
    nemotron = _family(arch, kind, _NEMOTRON_ARCHITECTURES, _NEMOTRON_MODEL_TYPES) or bool(
        _CASCADE_REPO_RE.search(repo_text))
    deepseek = _family(arch, kind, _DEEPSEEK_ARCHITECTURES, _DEEPSEEK_MODEL_TYPES)
    qwen3 = _family(arch, kind, _QWEN3_ARCHITECTURES, _QWEN3_MODEL_TYPES) and not repo_override
    qwen = _family(arch, kind, _QWEN_ARCHITECTURES, _QWEN_MODEL_TYPES) and not repo_override
    llama = _family(arch, kind, _LLAMA_ARCHITECTURES, _LLAMA_MODEL_TYPES)
    glm = _family(arch, kind, _GLM_ARCHITECTURES, _GLM_MODEL_TYPES)
    mistral = _family(arch, kind, _MISTRAL_ARCHITECTURES, _MISTRAL_MODEL_TYPES)
    gptoss = _family(arch, kind, _GPTOSS_ARCHITECTURES, _GPTOSS_MODEL_TYPES)
    if requested:
        parser = str(requested)
        if parser not in REASONING_PARSERS:
            raise RuntimeError(f"Parser de razonamiento no permitido: {parser!r}.")
        if parser not in _reasoning_parsers_allowed(arch, kind, repo_text, backend):
            raise RuntimeError(
                f"Parser de razonamiento no permitido para este modelo: {parser!r}.")
        return parser
    if qwen35 or nemotron:
        return ""
    r1_markers = ("deepseek-r1", "deepseek_r1", "deepseekr1")
    if (qwen or llama) and any(tag in repo_text for tag in r1_markers):
        return "deepseek_r1"
    if qwen and "qwq" in repo_text:
        return "deepseek_r1"
    if mistral and "magistral" in repo_text:
        return "mistral"
    if deepseek and (any(tag in repo_text for tag in r1_markers) or any(
            tag in repo_text for tag in ("-r1", "_r1", " r1", "reasoner"))):
        return "deepseek_r1"
    if "thinking" in repo_text:
        if qwen3:
            return "qwen3"
        if glm:
            return "glm45"
        if deepseek:
            return "deepseek_r1"
    if gptoss:
        return "openai_gptoss"
    if glm and any(tag in repo_text for tag in (
            "glm-4.5", "glm-4.6", "glm-4.7", "glm4.5", "glm4.6", "glm4.7",
            "glm-5", "glm5")):
        return "glm45"
    return ""


def tool_call_parser_for(architecture="", model_type="", repo=""):
    """Parser de tool calls por arquitectura/model_type exactos; '' si no consta.

    La familia se decide solo por arquitectura/model_type exactos (el repo no
    puede convertir un Gemma en Llama ni un Qwen base en hermes). El repo solo
    desempata version/variante dentro de una familia ya identificada.
    Granite/OpenAI GPT-OSS no tienen parser verificado para la vLLM fijada.
    """
    arch = str(architecture or "").strip().lower()
    kind = str(model_type or "").strip().lower()
    repo_text = str(repo or "").lower()
    if _family(arch, kind, _QWEN35_ARCHITECTURES, _QWEN35_MODEL_TYPES):
        return ""
    if _family(arch, kind, _NEMOTRON_ARCHITECTURES, _NEMOTRON_MODEL_TYPES):
        return ""
    if _repo_marks_qwen35_or_cascade(repo_text):
        return ""
    # DeepSeek-R1 y sus destilados Qwen/Llama no usan parser de tools.
    if any(tag in repo_text for tag in ("deepseek-r1", "deepseek_r1", "deepseekr1")):
        return ""
    # DeepSeek-R1 (tambien distills) no usa el parser de tools de V3.
    if _family(arch, kind, _DEEPSEEK_ARCHITECTURES, _DEEPSEEK_MODEL_TYPES):
        if any(tag in repo_text for tag in (
                "deepseek-r1", "deepseek_r1", "deepseekr1", "-r1", "_r1",
                " r1", "reasoner")):
            return ""
        if (arch == "deepseekv32forcausallm" or kind == "deepseek_v32"
                or any(tag in repo_text for tag in (
                    "deepseek-v3.1", "deepseek_v3.1", "deepseek_v31",
                    "deepseek-v3_1", "deepseekv31", "deepseek-v3.2",
                    "deepseek_v3.2", "deepseek_v32", "deepseekv32",
                    "deepseek-v3_2"))):
            return "deepseek_v31"
        return "deepseek_v3"
    # Qwen2/Qwen2.5/Qwen3 usan hermes; solo Qwen3-Coder usa qwen3_coder.
    # Qwen original y Qwen3.5 (qwen3_5 / qwen3.5) no estan en los conjuntos
    # y tampoco heredan parser si el repo los delata como variante 3.5.
    if _family(arch, kind, _QWEN_ARCHITECTURES, _QWEN_MODEL_TYPES):
        if any(tag in repo_text for tag in ("qwen3.5", "qwen3_5")):
            return ""
        is_qwen3 = _family(arch, kind, _QWEN3_ARCHITECTURES, _QWEN3_MODEL_TYPES)
        if is_qwen3 and ("qwen3-coder" in repo_text or "qwen3_coder" in repo_text
                         or "qwen3 coder" in repo_text):
            return "qwen3_coder"
        return "hermes"
    # Mixtral antiguo no usa el formato mistral de tools.
    if _family(arch, kind, _MIXTRAL_ARCHITECTURES, _MIXTRAL_MODEL_TYPES):
        return ""
    # Mistral-7B v0.1/v0.2 no declaran tools; v0.3+ y modelos nuevos si.
    if _family(arch, kind, _MISTRAL_ARCHITECTURES, _MISTRAL_MODEL_TYPES):
        is_pixtral = arch == "pixtralforconditionalgeneration" or kind == "pixtral"
        if not is_pixtral and any(tag in repo_text for tag in (
                "v0.1", "v0.2", "v0_1", "v0_2")):
            return ""
        return "mistral"
    # Llama: version explicita; Llama-4 tiene parser propio y Llama 2/Vicuna/
    # CodeLlama o un LlamaForCausalLM sin version no asumen llama3_json.
    if _family(arch, kind, _LLAMA_ARCHITECTURES, _LLAMA_MODEL_TYPES):
        if any(tag in repo_text for tag in ("llama-2", "llama2", "llama_2",
                                            "llama-1", "llama1", "llama_1")):
            return ""
        if any(tag in repo_text for tag in ("llama-4", "llama4", "llama_4")):
            return "llama4_json"
        if any(tag in repo_text for tag in ("llama-3", "llama3", "llama_3")):
            return "llama3_json"
        return ""
    # GLM-4.5/4.6/4.7 usan glm45; GLM-4 antiguo y GLM-5 (sin verificar) no.
    if _family(arch, kind, _GLM_ARCHITECTURES, _GLM_MODEL_TYPES):
        if any(tag in repo_text for tag in ("glm-4.5", "glm-4.6", "glm-4.7",
                                            "glm4.5", "glm4.6", "glm4.7")):
            return "glm45"
        return ""
    return ""


def _sampling_values(values):
    result = {}
    for key, kind, low, high in (("temperature", float, 0.0, 5.0),
                                 ("top_p", float, 0.0, 1.0),
                                 ("top_k", int, 0, 1_000_000),
                                 ("min_p", float, 0.0, 1.0)):
        if not isinstance(values, dict) or key not in values:
            continue
        value = values.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            raise RuntimeError(f"{key} no valido.")
        if kind is int:
            if not isinstance(value, int):
                raise RuntimeError(f"{key} no valido.")
        else:
            if not isinstance(value, (int, float)):
                raise RuntimeError(f"{key} no valido.")
            value = float(value)
            if not math.isfinite(value):
                raise RuntimeError(f"{key} no valido.")
        if value < low or value > high:
            raise RuntimeError(f"{key} fuera de rango ({low}-{high}).")
        result[key] = value
    return result


def serve_command(backend, model, alias, port, api_key, context, *,
                  output=None, architecture="", model_type="", repo="",
                  reasoning_parser="", sampling=None, kv_cache="auto",
                  compute_capability=None):
    """Servidor OpenAI-compatible. Sin trust_remote_code en ningun caso.

    La API key no va en argv: vLLM la lee de VLLM_API_KEY en el entorno.
    """
    if not 1 <= int(port) <= 65535:
        raise RuntimeError(f"Puerto fuera de rango (1-65535): {port}.")
    if int(context) <= 0:
        raise RuntimeError("context debe ser > 0.")
    vllm_bin = _backend_vllm_bin(backend) or "vllm"
    base = [vllm_bin, "serve", str(model), "--host", "127.0.0.1",
            "--port", str(int(port)),
            "--served-model-name", alias,
            "--gpu-memory-utilization", str(MEMORY_UTILIZATION),
            "--max-model-len", str(int(context))]
    kv = str(kv_cache or "auto").strip().lower()
    if kv == "fp8":
        if compute_capability in (None, ""):
            base += ["--kv-cache-dtype", "fp8"]
        else:
            cc = parse_compute_capability(compute_capability)
            if cc is not None and cc >= (8, 9):
                base += ["--kv-cache-dtype", "fp8"]
            else:
                log(f"Aviso: KV cache fp8 requiere GPU CC >= 8.9 "
                    f"(detectada {compute_capability}); se usa auto.")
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
        extra = []
        tool_parser = tool_call_parser_for(architecture, model_type, repo)
        if tool_parser:
            extra += ["--enable-auto-tool-choice", "--tool-call-parser", tool_parser]
        else:
            log(f"Aviso: sin tool-call-parser verificado para "
                f"{architecture or model_type or repo or 'este modelo'}; "
                "las herramientas quedan desactivadas.")
        if parser:
            extra += ["--reasoning-parser", parser]
        return base + extra
    raise RuntimeError(f"Sin comando de servidor para el motor {backend!r}")


# ---------------------------------------------------------------------------
# llama-server
# ---------------------------------------------------------------------------

def gguf_command(server, model_paths, mmproj_path, context, port, api_key, alias,
                 *, output=None, sampling=None, reasoning=False, api_key_file=None,
                 kv_cache="auto", cpu_offload=False, n_cpu_moe=0):
    if not 1 <= int(port) <= 65535:
        raise RuntimeError(f"Puerto fuera de rango (1-65535): {port}.")
    if int(context) <= 0:
        raise RuntimeError("context debe ser > 0.")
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
    key_file = Path(api_key_file) if api_key_file else _api_key_file()
    extra = [
        # Verificado en el README del tag fijado b13489: --parallel auto (-1)
        # comparte un unico KV buffer con --kv-unified, sin recortar -c por slot.
        "-ngl", "99", "-c", str(context), "--jinja",
        "--kv-unified",
        "--no-webui", "--host", "127.0.0.1", "--port", str(port),
        "--alias", alias, "--api-key-file", str(key_file),
        "--temp", f"{temperature:g}",
        "--top-p", f"{top_p:g}",
        "--top-k", str(int(top_k)),
        "--min-p", f"{min_p:g}",
    ]
    kv = str(kv_cache or "auto").strip().lower()
    if kv in ("q8_0", "q4_0"):
        extra += ["-ctk", kv, "-ctv", kv, "-fa", "on"]
    if int(n_cpu_moe or 0) > 0:
        extra += ["--n-cpu-moe", str(int(n_cpu_moe))]
    if output and int(output) > 0:
        extra += ["-n", str(int(output))]
    if reasoning:
        extra += ["--reasoning-format", "deepseek"]
    return cmd + extra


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
        "llama_tag": str(params.get("llama_tag") or "b13489"),
    }
    if params.get("model_type"):
        cfg["model_type"] = str(params["model_type"])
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
    for key in ("kv_full_kib", "kv_sliding_kib", "kv_window"):
        value = params.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0 and value:
            cfg[key] = value
    for key, kind in (("temperature", float), ("top_p", float), ("top_k", int), ("min_p", float)):
        value = params.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            cfg[key] = kind(value)
    kv_cache = str(params.get("kv_cache") or "auto").strip().lower()
    if kv_cache not in ("auto", "f16"):
        cfg["kv_cache"] = kv_cache
    if params.get("cpu_offload"):
        cfg["cpu_offload"] = True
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


def config_hash(cfg):
    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _strict_int_param(params, key, *, default=None, low=None, high=None, label=None):
    name = label or key
    raw = params.get(key)
    if raw is None or raw == "":
        if default is None:
            return None
        value = default
    else:
        if type(raw) is not int:
            raise RuntimeError(f"{name} no valido.")
        value = raw
    if low is not None and value < low:
        raise RuntimeError(f"{name} no puede ser negativo." if low == 0
                           else f"{name} fuera de rango.")
    if high is not None and value > high:
        raise RuntimeError(f"{name} fuera de rango (0-{high}): {value}.")
    return value


def validate_bootstrap_params(params):
    fmt = str(params.get("format") or "gguf")
    if fmt not in ("gguf", "safetensors"):
        raise RuntimeError(f"Formato desconocido: {fmt!r}.")
    backend = str(params.get("backend") or "llamacpp")
    if backend not in BACKEND_FORMATS:
        raise RuntimeError(f"Motor desconocido: {backend!r}.")
    expected_format = BACKEND_FORMATS[backend]
    if fmt != expected_format:
        raise RuntimeError(
            f"Motor {backend} incompatible con formato {fmt}; requiere {expected_format}.")
    if params.get("repo") in (None, "") or not isinstance(params.get("repo"), str):
        raise RuntimeError("Falta repo o no es valido.")
    validate_repo(params.get("repo"))
    alias = params.get("alias")
    if not isinstance(alias, str) or not SAFE_ALIAS_RE.fullmatch(alias):
        raise RuntimeError(f"Alias no valido: {alias!r}.")
    params["port"] = _strict_int_param(
        params, "port", default=8090, low=1, high=65535, label="Puerto")
    _strict_int_param(params, "context", default=0, low=0,
                      high=MAX_CONTEXT_TOKENS, label="context")
    _strict_int_param(params, "context_limit", low=0,
                      high=MAX_CONTEXT_TOKENS, label="context_limit")
    _strict_int_param(params, "output", low=0,
                      high=MAX_OUTPUT_TOKENS, label="output")
    _strict_int_param(params, "load_timeout", low=1,
                      high=MAX_LOAD_TIMEOUT, label="load_timeout")
    raw_parser = params.get("reasoning_parser")
    if raw_parser not in (None, ""):
        if not isinstance(raw_parser, str) or raw_parser not in REASONING_PARSERS:
            raise RuntimeError(f"Parser de razonamiento no permitido: {raw_parser!r}.")
    raw_model_type = params.get("model_type")
    if raw_model_type in (None, ""):
        raw_model_type = ""
    elif (not isinstance(raw_model_type, str)
          or not SAFE_MODEL_TYPE_RE.fullmatch(raw_model_type)):
        raise RuntimeError(f"model_type no valido: {raw_model_type!r}.")
    architecture = params.get("architecture")
    if architecture in (None, ""):
        architecture = ""
    elif not isinstance(architecture, str):
        raise RuntimeError(f"architecture no valida: {architecture!r}.")
    if raw_parser not in (None, "") and (architecture or raw_model_type):
        allowed = _reasoning_parsers_allowed(
            architecture.strip().lower(), raw_model_type.strip().lower(),
            str(params.get("repo") or "").lower(), backend)
        if raw_parser not in allowed:
            raise RuntimeError(
                f"Parser de razonamiento no permitido para este modelo: {raw_parser!r}.")
    elif raw_parser not in (None, ""):
        if backend == "vllm-mistral-fork":
            if raw_parser != "mistral":
                raise RuntimeError(
                    f"Parser de razonamiento no permitido para este modelo: {raw_parser!r}.")
        elif backend == "vllm":
            raise RuntimeError(
                "Parser de razonamiento no permitido sin arquitectura/model_type "
                "verificados para este modelo.")
    for key in ("size_gib", "projection_gib", "download_gib"):
        raw_value = params.get(key)
        if raw_value in (None, ""):
            continue
        if type(raw_value) not in (int, float):
            raise RuntimeError(f"{key} no valido.")
        value = float(raw_value)
        if not math.isfinite(value) or value < 0 or value > 10000:
            raise RuntimeError(f"{key} fuera de rango (0-10000): {raw_value!r}.")
    for key in ("kv_kib", "kv_full_kib", "kv_sliding_kib"):
        _strict_int_param(params, key, low=0, high=65536)
    _strict_int_param(params, "kv_window", low=0, high=MAX_CONTEXT_TOKENS)
    raw_kv_cache = params.get("kv_cache")
    if raw_kv_cache not in (None, ""):
        if not isinstance(raw_kv_cache, str) or raw_kv_cache.strip().lower() not in VALID_KV_CACHE:
            raise RuntimeError(f"kv_cache no valido: {raw_kv_cache!r}.")
        params["kv_cache"] = raw_kv_cache.strip().lower()
    raw_offload = params.get("cpu_offload")
    if raw_offload is not None and not isinstance(raw_offload, bool):
        raise RuntimeError("cpu_offload no valido.")
    _sampling_values(params)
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
        tag = str(params.get("llama_tag") or "b13489")
        if not SAFE_TAG_RE.fullmatch(tag) or tag not in LLAMA_ASSET_SHA256:
            raise RuntimeError(
                f"Release de llama.cpp no fijada: {tag!r}.")
        if params.get("mmproj_file") and not _llama_tag_supports_mmproj(tag):
            raise RuntimeError(
                f"El proyector mmproj requiere llama.cpp >= {MIN_MMPROJ_LLAMA_TAG}; "
                f"la release {tag!r} no lo soporta.")
    if "api_key" in params and params.get("api_key") is not None:
        validate_api_key(params.get("api_key"))
    if params.get("hf_token") not in (None, ""):
        raise RuntimeError("El token HF no se envia en PARAMS; usa el archivo temporal de la VM.")
    token_file = params.get("hf_token_file")
    if token_file not in (None, ""):
        if not _valid_hf_token_path(token_file):
            raise RuntimeError("Ruta de token HF no permitida.")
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


def _env_without_hf_token(env=None):
    """Entorno de subproceso sin credenciales HF (no descargan de HF)."""
    clean = dict(os.environ if env is None else env)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        clean.pop(key, None)
    return clean


def engine_env():
    """Entorno del motor sin credenciales HF (solo hacen falta para descargar)."""
    return _env_without_hf_token()


def _tools_supported_for_config(cfg):
    """Herramientas: vLLM solo si tiene tool-call-parser verificado."""
    cfg = cfg if isinstance(cfg, dict) else {}
    if str(cfg.get("backend") or "llamacpp") != "vllm":
        return True
    return bool(tool_call_parser_for(
        cfg.get("architecture", ""), str(cfg.get("model_type", "")),
        str(cfg.get("repo") or "")))


def bootstrap_result(state, served, context, output, reused):
    cfg = state.get("config", {})
    tools_supported = state.get("tools_supported")
    if tools_supported is None:
        tools_supported = _tools_supported_for_config(cfg)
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
        "api_key": cfg.get("api_key", ""),
        "instance_id": state.get("instance_id"),
        "config_hash": state.get("config_hash"),
        "tools_supported": bool(tools_supported),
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


def _stop_port_bridge_listener(port):
    """Para un servidor bridge no registrado en el puerto; None si queda libre."""
    if not port_in_use(port):
        return None
    listener = find_listener_pid(port)
    identity = process_identity(listener) if listener else None
    if not listener or not identity:
        # El proceso pudo terminar entre la comprobacion del puerto y la de identidad.
        return None if not port_in_use(port) else TERMINATE_FAILED
    bridge_kind = _bridge_server_kind(listener, port)
    if not bridge_kind:
        return TERMINATE_FAILED
    markers = ("llama-server",) if bridge_kind == "llamacpp" else ("vllm",)
    result = terminate_pid(listener, "servidor del modelo", identity, markers, port=port)
    return None if terminate_succeeded(result) else result


def _valid_port(value):
    """Puerto TCP valido: entero no booleano en 1..65535; None si no lo es."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 1 <= value <= 65535 else None


def stop_server(state=None, port_hint=None):
    state = state if state is not None else read_json(STATE_PATH)
    problems = []
    state_dict = state if isinstance(state, dict) and state else None
    state_port = None
    if state_dict:
        cfg = state_dict.get("config") if isinstance(state_dict.get("config"), dict) else {}
        raw_port = cfg.get("port")
        if raw_port not in (None, ""):
            state_port = _valid_port(raw_port)
    hint_present = port_hint not in (None, "")
    hint_port = None
    if hint_present:
        hint_port = _valid_port(port_hint)
        if hint_port is None:
            problems.append(("puerto remoto", "unverified"))
    ports = []
    for candidate in (state_port, hint_port):
        if candidate is not None and candidate not in ports:
            ports.append(candidate)
    cf_pid = None
    terminated_port = None
    if state_dict:
        cf_pid = state_dict.get("cloudflared_pid")
        if cf_pid:
            result = terminate_pid(cf_pid, "cloudflared",
                                   state_dict.get("cloudflared_identity"),
                                   ("cloudflared",))
            if not terminate_succeeded(result):
                problems.append(("cloudflared", result))
        pid = state_dict.get("pid")
        if pid:
            backend = str(((state_dict.get("config") or {}).get("backend")
                           or "llamacpp"))
            markers = ("llama-server",) if backend == "llamacpp" else ("vllm",)
            result = terminate_pid(pid, "servidor del modelo",
                                   state_dict.get("pid_identity"), markers, port=state_port)
            if not terminate_succeeded(result):
                problems.append(("servidor del modelo", result))
            else:
                terminated_port = state_port
    for port in ports:
        if port == terminated_port:
            continue
        failure = _stop_port_bridge_listener(port)
        if failure is not None:
            problems.append(("servidor del modelo", failure))
    seen_cf = set()
    for port in ports:
        # Buscar cloudflared huerfanos en los puertos conocidos aunque cloudflared_pid sea nulo.
        for other_cf in find_cloudflared_pids_for_port(port):
            try:
                other_int = int(other_cf)
                same_cf = bool(cf_pid) and other_int == int(cf_pid)
            except (TypeError, ValueError):
                other_int = None
                same_cf = False
            if same_cf or (other_int is not None and other_int in seen_cf):
                continue
            if other_int is not None:
                seen_cf.add(other_int)
            identity = process_identity(other_cf)
            if not identity:
                if not pid_alive(other_cf):
                    continue
                problems.append(("cloudflared", TERMINATE_NOT_OURS))
                continue
            result = terminate_pid(other_cf, "cloudflared",
                                   identity, ("cloudflared",))
            if not terminate_succeeded(result):
                problems.append(("cloudflared", result))
    if not ports and not any(label == "puerto remoto" for label, _ in problems):
        problems.append(("puerto remoto", "unverified"))
    if problems:
        labels = ", ".join(label for label, _ in problems)
        if any(label == "cloudflared" for label, _ in problems) and len(problems) == 1 \
                and problems[0][1] == TERMINATE_NOT_OURS:
            message = (
                "El proceso de cloudflared no coincide con la identidad guardada; "
                "no se ha detenido y se conserva el estado.")
        elif any(result == TERMINATE_NOT_OURS for _, result in problems):
            message = (
                f"El proceso de {labels} no coincide con la identidad guardada; "
                "no se ha detenido y se conserva el estado.")
        elif any(label == "puerto remoto" for label, _ in problems):
            message = (
                "No se pudo verificar el estado del servidor remoto (falta el puerto "
                "o el estado es ilegible); no se declara parado y se conserva la clave.")
        else:
            message = (
                f"No se pudo detener por completo {labels} (proceso o puerto siguen ocupados); "
                "se conserva el estado.")
        if any(label == "cloudflared" for label, _ in problems):
            message += " El tunel publico de cloudflared puede seguir activo."
        raise RuntimeError(message)
    try:
        STATE_PATH.unlink(missing_ok=True)
        _api_key_file().unlink(missing_ok=True)
    except OSError:
        pass
    return True


def _api_key_file():
    """Ruta de la clave en WORK (respeta API_KEY_FILE si se personaliza)."""
    if API_KEY_FILE == _DEFAULT_API_KEY_FILE:
        return Path(WORK) / ".api-key"
    return Path(API_KEY_FILE)


def write_api_key_file(api_key):
    path = _api_key_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        try:
            path.unlink()
        except OSError:
            pass
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    if os.name != "nt":
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(str(api_key) + "\n")
    try:
        os.chmod(path, 0o600)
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


def _model_token_matches(token, repo, model_file):
    """True si el token del cmdline apunta a <repo>/<model_file>; sin repo no valida."""
    if not token or not model_file:
        return False
    repo_clean = str(repo or "").replace("\\", "/").strip("/")
    if not repo_clean:
        return False
    normalized = str(token).replace("\\", "/").rstrip("/")
    expected = f"{repo_clean}/{model_file}"
    return normalized == expected or normalized.endswith("/" + expected)


def _looks_like_expected_server(pid, cfg, any_port=False):
    if not pid:
        return False
    tokens = _server_cmdline_tokens(pid)
    if not tokens:
        return False
    first = Path(tokens[0]).name.lower()
    joined = " ".join(tokens[:4]).lower()
    is_llama = "llama-server" in first
    is_vllm = (not is_llama) and ("vllm" in first or "vllm" in joined)
    backend = str(cfg.get("backend") or "llamacpp")
    if backend == "llamacpp":
        if not is_llama:
            return False
    elif not is_vllm:
        return False
    port_value = _flag_value(tokens, "--port")
    port_ok = port_value is not None if any_port else port_value == str(cfg["port"])
    if not port_ok:
        return False
    alias = str(cfg.get("alias") or "")
    if alias:
        alias_ok = any(_flag_value(tokens, flag) == alias
                       for flag in ("--alias", "--served-model-name"))
        if not alias_ok:
            return False
    if is_llama:
        repo = str(cfg.get("repo") or "").replace("\\", "/").strip("/")
        model_file = str(cfg.get("model_file") or "")
        if not repo or not model_file:
            return False
        if not any(_model_token_matches(token, repo, model_file) for token in tokens):
            return False
        mmproj_file = str(cfg.get("mmproj_file") or "")
        mmproj_arg = _flag_value(tokens, "--mmproj")
        if mmproj_file:
            if not _model_token_matches(mmproj_arg, repo, mmproj_file):
                return False
        elif mmproj_arg:
            return False
    else:
        repo = str(cfg.get("repo") or "").replace("\\", "/").strip("/")
        if not repo:
            return False
        paths = [token.replace("\\", "/").rstrip("/") for token in tokens]
        if not any(path == repo or path.endswith("/" + repo) for path in paths):
            return False
    return True


def _bridge_server_kind(pid, port=None):
    """Motor llama-server/vLLM lanzado por el bridge en ese puerto, sea cual sea su modelo."""
    if not pid:
        return None
    tokens = _server_cmdline_tokens(pid)
    if not tokens:
        return None
    first = Path(tokens[0]).name.lower()
    joined = " ".join(tokens[:4]).lower()
    is_llama = "llama-server" in first
    is_vllm = (not is_llama) and ("vllm" in first or "vllm" in joined)
    if not (is_llama or is_vllm):
        return None
    if port is not None and _flag_value(tokens, "--port") != str(int(port)):
        return None
    host = _flag_value(tokens, "--host")
    if host is not None and host not in ("127.0.0.1", "localhost"):
        return None
    if is_llama:
        if _flag_value(tokens, "--alias") in (None, ""):
            return None
        return "llamacpp"
    if _flag_value(tokens, "--served-model-name") in (None, ""):
        return None
    return "vllm"


def _looks_like_bridge_server(pid, port):
    return _bridge_server_kind(pid, port) is not None


def _proc_cmdline_tokens(pid):
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except (OSError, TypeError, ValueError):
        return []
    return [part.decode("utf-8", "replace") for part in raw.split(b"\x00") if part]


def find_cloudflared_pids_for_port(port):
    """PIDs de procesos cloudflared que apuntan al puerto local indicado."""
    try:
        port = int(port)
    except (TypeError, ValueError):
        return []
    url_needle = f"http://127.0.0.1:{port}"
    host_needle = f"localhost:{port}"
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
        tokens = _proc_cmdline_tokens(pid)
        if not tokens or "cloudflared" not in Path(tokens[0]).name.lower():
            continue
        if url_needle in tokens or host_needle in tokens:
            pids.append(pid)
    return pids


def stop_orphan_cloudflared(port):
    """Detiene cloudflared verificados que apuntan al puerto antes de exponer/privar."""
    stopped = []
    for pid in find_cloudflared_pids_for_port(port):
        identity = process_identity(pid)
        if not identity:
            continue
        log(f"Deteniendo cloudflared existente hacia el puerto {port} (PID {pid})...")
        result = terminate_pid(pid, "cloudflared existente", identity, ("cloudflared",))
        if not terminate_succeeded(result):
            detail = ("no coincide con la identidad esperada"
                      if result == TERMINATE_NOT_OURS else "no se pudo detener")
            raise RuntimeError(
                f"El cloudflared existente del puerto {port} {detail}; se conserva el estado.")
        stopped.append(pid)
    return stopped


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
    """Adopta un servidor sano si proceso, modelo (cmdline), clave y contexto coinciden."""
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
    identity = process_identity(pid) if pid else None
    if not pid or not pid_alive(pid) or not identity:
        log(f"No se pudo verificar el PID o la identidad del servidor en {port}; no se adopta.")
        return None
    if not _looks_like_expected_server(pid, cfg):
        log(f"El proceso {pid} del puerto {port} no coincide con el motor/modelo esperado; no se adopta.")
        return None
    # Un cloudflared viejo apuntando al puerto no debe quedar huerfano ni
    # declararse un endpoint privado mientras siga publico.
    stop_orphan_cloudflared(port)
    cfg_hash = config_hash(cfg)
    adopted_id = hashlib.sha256(
        f"adopted:{pid}:{identity.get('starttime') or ''}:{cfg_hash}".encode("utf-8")
    ).hexdigest()[:32]
    state = {
        "pid": pid,
        "pid_identity": identity,
        "ready": True,
        "config": cfg,
        "instance_id": adopted_id,
        "config_hash": cfg_hash,
        "gpu": gpu.get("name", "?"),
        "vram_mib": int(gpu.get("vram_mib") or 0),
        "driver": gpu.get("driver", "?"),
        "compute_capability": gpu.get("compute_capability", ""),
        "model_path": None,
        "mmproj_path": None,
        "model_size_gb": None,
        "tools_supported": _tools_supported_for_config(cfg),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cloudflared_pid": None,
        "cloudflared_identity": None,
        "tunnel_url": None,
    }
    write_api_key_file(api_key)
    write_json(STATE_PATH, state)
    out_now = resolve_output(output, ctx_now)
    log(f"Servidor sano ya en marcha en 127.0.0.1:{port}; se adopta tras verificar proceso, clave, modelo y contexto.")
    return bootstrap_result(state, served, ctx_now, out_now, reused=True)


def _wait_port_free(port, timeout=5.0):
    deadline = time.monotonic() + timeout
    while port_in_use(port):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


def _completed_model_files(folder, files, sizes):
    """{archivo: bytes} de los archivos esperados que ya estan completos en disco."""
    sizes = sizes if isinstance(sizes, list) and len(sizes) == len(files) else []
    done = {}
    for index, name in enumerate(files):
        try:
            size = (Path(folder) / name).stat().st_size
        except OSError:
            continue
        # Un archivo de otro tamano se vuelve a bajar entero junto al viejo.
        if size > 0 and (not sizes or size == sizes[index]):
            done[name] = size
    return done


def _check_model_disk_space(params, cfg, backend, safetensors):
    """Comprueba espacio antes de parar o descargar nada."""
    folder = MODELS / cfg["repo"]
    disk_files = list(cfg.get("model_files") or []) if safetensors else disk_files_for(cfg)
    _drop_stale_incompletes(folder, disk_files)
    free = shutil.disk_usage(MODELS if params.get("drive") else "/content").free
    model_sizes = params.get("model_sizes") or []
    model_hashes = params.get("model_hashes") or []
    if safetensors:
        model_cached = safetensors_cached(folder, disk_files, model_sizes, model_hashes)
        download = float(params.get("download_gib") or params.get("size_gib") or 0)
        done = _completed_model_files(folder, disk_files, model_sizes)
        download = max(0.0, download - sum(done.values()) / 1024**3)
        # Motor vLLM/fork: instalacion pesada (CUDA 13) solo la primera vez.
        motor_space = 0.0 if read_json(WORK / f".backend-{backend}.json") else 12.0
        needed = motor_space + (2.0 if model_cached else download + 2.0)
    else:
        download = float(params.get("download_gib") or params.get("size_gib") or 34)
        weights = gguf_files_for(cfg)
        done = _completed_model_files(folder, weights, model_sizes)
        done.update(_completed_model_files(folder, [f for f in disk_files if f not in weights], []))
        model_cached = all(f in done for f in disk_files)
        download = max(0.0, download - sum(done.values()) / 1024**3)
        needed = 8.0 if model_cached else download + 8.0
    if free / 1024**3 < needed:
        raise RuntimeError(
            f"Poco espacio en disco: {free / 1024**3:.1f} GiB libres; se necesitan "
            f"~{needed:.0f} GiB. No se ha descargado el modelo."
        )
    log(f"Disco: {free / 1024**3:.1f} GiB libres; necesarios ~{needed:.0f} GiB.")
    return model_cached


def action_bootstrap(params):
    global MODELS
    validate_bootstrap_params(params)
    if params.get("hf_token_file"):
        _consume_hf_token_file(params.get("hf_token_file"))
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
    # Estimar solo lo que se va a aplicar: si no, el contexto no cabria en F16.
    params["kv_cache"] = effective_kv_cache(params, gpu)
    context = resolve_context(params, gpu)  # gating GPU antes de descargar
    if safetensors:
        check_backend_env(backend)
    output = resolve_output(params.get("output"), context)
    # Si el GGUF ya esta en disco, su cabecera puede capar el contexto antes
    # de decidir si se reutiliza el servidor o se reinicia.
    if not safetensors:
        cached_model = (MODELS / str(params.get("repo") or "")
                        / str(params.get("model_file") or ""))
        if cached_model.is_file():
            preview_params = dict(params, api_key="")
            context, output, _preview = apply_gguf_limit(
                preview_params, context, output,
                expected_config(preview_params, context),
                model_path=cached_model)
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
    old_alive = isinstance(old, dict) and bool(old.get("pid")) and pid_alive(old.get("pid"))
    if expected_instance and isinstance(old, dict) and old:
        if str(old.get("instance_id") or "") != str(expected_instance):
            raise RuntimeError(
                "El servidor remoto no coincide con la instancia esperada; "
                "si reiniciaste la VM o el servidor, repite con --restart.")
    tunnel_stop_orphans = tunnel_mode != "cloudflared"
    if tunnel_stop_orphans and isinstance(old, dict):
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
                if old.get("ready") is True:
                    # Ya estaba listo: si ahora esta colgado, reiniciar pronto.
                    reuse_timeout = min(int(params.get("load_timeout") or REUSE_READY_TIMEOUT),
                                        REUSE_READY_TIMEOUT)
                else:
                    # Estado de version anterior o servidor aun cargando el modelo.
                    reuse_timeout = int(params.get("load_timeout") or 900)
                served = wait_ready(old["pid"], port, old_key, alias, timeout=reuse_timeout)
                ctx_now = served_context(port, old_key, context)
                out_now = resolve_output(output, ctx_now)
                if old.get("ready") is not True:
                    try:
                        old["ready"] = True
                        if Path(STATE_PATH).parent.is_dir():
                            write_json(STATE_PATH, old)
                    except Exception:
                        pass
                log("Servidor reutilizado; no hace falta descargar ni reiniciar nada.")
                if tunnel_stop_orphans:
                    # Cualquier cloudflared vivo hacia este puerto es un resto de
                    # un estado perdido/corrupto o de un tunel anterior: no dejarlo publico.
                    stop_orphan_cloudflared(port)
                return bootstrap_result(old, served, ctx_now, out_now, reused=True)
            except RuntimeError as exc:
                log(f"El servidor existente no esta sano ({str(exc).splitlines()[0]}); se reiniciara.")

    # 2) Comprobar el puerto ANTES de parar el servidor anterior o descargar.
    # Si server.json falta/corrupto, intentar adoptar el servidor sano por
    # clave+alias+contexto; nunca matar un proceso ajeno a ciegas.
    candidate_keys = []
    if requested_key:
        candidate_keys.append(validate_api_key(requested_key))
    try:
        file_key = read_text(_api_key_file()).strip()
    except Exception:
        file_key = ""
    if file_key and file_key not in candidate_keys:
        candidate_keys.append(file_key)
    old_process_ok = bool(isinstance(old, dict) and old_alive
                          and pid_matches(old.get("pid"), old.get("pid_identity"), ()))
    old_owns_port = (old_process_ok
                     and int((old.get("config") or {}).get("port") or 0) == int(port))
    disk_checked = False
    orphans_stopped = False
    model_cached = False
    if port_in_use(port) and not old_owns_port:
        adopted = None
        if not rotate_key and not params.get("restart"):
            for key in candidate_keys:
                cfg_probe = expected_config(dict(params, api_key=key), context)
                adopted = adopt_running_server(cfg_probe, context, output, gpu)
                if adopted is not None:
                    return adopted
        pid = find_listener_pid(port)
        identity = process_identity(pid) if pid else None
        expected_old = bool(pid and _looks_like_expected_server(pid, cfg_base))
        verified_old = expected_old and identity is not None
        bridge_kind = (_bridge_server_kind(pid, port)
                       if pid and identity is not None and not expected_old else None)
        if verified_old and (params.get("restart") or rotate_key):
            model_cached = _check_model_disk_space(params, cfg_base, backend, safetensors)
            disk_checked = True
            # Si no se adopta, no dejar un cloudflared viejo exponiendo el puerto.
            stop_orphan_cloudflared(port)
            orphans_stopped = True
            log(f"Parando servidor previo verificado en el puerto {port} (PID {pid})...")
            markers = ("llama-server",) if backend == "llamacpp" else ("vllm",)
            result = terminate_pid(pid, "servidor del modelo anterior",
                                   identity, markers, port=port)
            if not terminate_succeeded(result):
                raise RuntimeError("No se pudo detener el servidor previo verificado; se conserva el estado.")
            if not _wait_port_free(port):
                raise RuntimeError(
                    f"El puerto remoto {port} sigue ocupado por otro proceso. Usa --remote-port."
                )
        elif expected_old and rotate_key:
            stop_orphan_cloudflared(port)
            raise RuntimeError(
                f"El puerto remoto {port} esta ocupado por un servidor que no se pudo verificar; "
                "no se rota la clave ni se descarga nada. Usa --remote-port o revisa el proceso.")
        elif bridge_kind and (params.get("restart") or rotate_key):
            model_cached = _check_model_disk_space(params, cfg_base, backend, safetensors)
            disk_checked = True
            stop_orphan_cloudflared(port)
            orphans_stopped = True
            log(f"Parando servidor previo del bridge de otra configuracion en el puerto "
                f"{port} (PID {pid})...")
            markers = ("llama-server",) if bridge_kind == "llamacpp" else ("vllm",)
            result = terminate_pid(pid, "servidor del modelo anterior",
                                   identity, markers, port=port)
            if not terminate_succeeded(result):
                raise RuntimeError("No se pudo detener el servidor previo del bridge; se conserva el estado.")
            if not _wait_port_free(port):
                raise RuntimeError(
                    f"El puerto remoto {port} sigue ocupado por otro proceso. Usa --remote-port."
                )
        elif bridge_kind:
            stop_orphan_cloudflared(port)
            raise RuntimeError(
                f"El puerto remoto {port} esta ocupado por otro servidor del bridge "
                "con distinta configuracion. Repite con --restart para reemplazarlo "
                "o usa --remote-port."
            )
        else:
            stop_orphan_cloudflared(port)
            raise RuntimeError(
                f"El puerto remoto {port} esta ocupado por otro proceso que no coincide con "
                "la configuracion verificada; no se detiene. Usa --remote-port."
            )

    if not disk_checked:
        model_cached = _check_model_disk_space(params, cfg_base, backend, safetensors)
    if tunnel_stop_orphans and not orphans_stopped:
        # Cualquier cloudflared vivo hacia este puerto es un resto de un estado
        # perdido/corrupto o de un tunel anterior: no dejarlo publico.
        stop_orphan_cloudflared(port)
        orphans_stopped = True

    # 3) Cualquier servidor anterior registrado debe liberar GPU/puerto.
    if old:
        stop_server(old)
        if not _wait_port_free(port):
            raise RuntimeError(
                f"El puerto remoto {port} sigue ocupado tras parar el servidor anterior. Usa --remote-port."
            )
    # Si server.json faltaba o estaba corrupto, puede quedar un servidor del
    # bridge consumiendo GPU en otro puerto: pararlo solo si coincide identidad.
    markers = ("llama-server",) if backend == "llamacpp" else ("vllm",)
    for other_pid in find_other_bridge_server_pids(cfg_base):
        log(f"Parando servidor previo del bridge en otro puerto (PID {other_pid})...")
        result = terminate_pid(other_pid, "servidor del modelo anterior",
                               process_identity(other_pid), markers)
        if not terminate_succeeded(result):
            raise RuntimeError("No se pudo detener un servidor previo del bridge; se conserva el estado.")

    if requested_key:
        api_key = validate_api_key(requested_key)
    else:
        api_key = secrets.token_urlsafe(32)
        validate_api_key(api_key)
    remember_secrets(api_key)
    cfg = expected_config(dict(params, api_key=api_key), context)
    gguf_files = gguf_files_for(cfg)
    model_sizes = params.get("model_sizes") or []
    model_hashes = params.get("model_hashes") or []

    # 4) Motor, modelo y arranque. Las dependencias Safetensors se instalan
    # solo en esta VM y solo cuando el backend se usa.
    mmproj_path = None
    sampling = _sampling_values(params)
    if safetensors:
        ensure_vllm(backend)
        model_path = ensure_safetensors(params["repo"], cfg.get("model_files") or [],
                                        params.get("download_gib"),
                                        model_sizes, model_hashes,
                                        verified=model_cached, cache_checked=True)
        tag_dir, env = WORK, engine_env()
        env["VLLM_API_KEY"] = api_key
        cc = parse_compute_capability(gpu.get("compute_capability"), gpu.get("name"))
        cmd = serve_command(backend, model_path, alias, port, api_key, context,
                            output=output, architecture=cfg.get("architecture", ""),
                            model_type=str(cfg.get("model_type", "")),
                            repo=str(params.get("repo") or ""),
                            reasoning_parser=str(params.get("reasoning_parser") or ""),
                            sampling=sampling,
                            kv_cache=str(params.get("kv_cache") or "auto"),
                            compute_capability=cc if cc is not None else "unknown")
        start_label = "Iniciando vLLM..."
    else:
        server, tag_dir, env = ensure_llama(cfg["llama_tag"])
        env = dict(env)
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.pop(key, None)
        # El mmproj se descarga/carga aparte (--mmproj), nunca como --shard.
        gguf_sizes = (model_sizes if isinstance(model_sizes, list)
                      and len(model_sizes) == len(gguf_files) else [])
        gguf_hashes = (model_hashes if isinstance(model_hashes, list)
                       and len(model_hashes) == len(gguf_files) else [])
        model_paths = [
            ensure_model(params["repo"], filename,
                         gguf_sizes[index] if gguf_sizes else None,
                         gguf_hashes[index] if gguf_hashes else None)
            for index, filename in enumerate(gguf_files)]
        model_path = model_paths[0]
        mmproj_path = ensure_model(params["repo"], cfg["mmproj_file"]) if cfg["mmproj_file"] else None
        context, output, cfg = apply_gguf_limit(
            dict(params, api_key=api_key), context, output, cfg, model_path=model_path)
        cpu_offload = bool(params.get("cpu_offload"))
        n_cpu_moe = 0
        if cpu_offload:
            # La medida inicial incluye la VRAM del servidor anterior, ya parado.
            try:
                free_vram_mib = detect_gpu().get("vram_free_mib")
            except Exception as exc:
                log(f"No se pudo volver a medir la VRAM libre ({exc}); se usa la total.")
                free_vram_mib = None
            if free_vram_mib is None:
                free_vram_mib = gpu.get("vram_mib") or 0
            free_vram_gib = int(free_vram_mib) / 1024.0
            needed_gib = _estimate_for_params(params, context, "llamacpp")
            overflow = needed_gib - free_vram_gib * MEMORY_UTILIZATION
            if overflow > 0:
                ram_avail = available_ram_gib()
                if ram_avail > 0 and overflow > ram_avail * 0.85:
                    raise RuntimeError(
                        f"RAM insuficiente para offload CPU/RAM: se necesitan ~{overflow:.1f} GiB "
                        f"libres y solo hay {ram_avail:.1f} GiB disponibles.")
                n_cpu_moe = estimate_n_cpu_moe(
                    needed_gib, free_vram_gib, params.get("size_gib") or 0)
                log(f"Offload CPU/RAM automatico: --n-cpu-moe {n_cpu_moe} "
                    f"(exceso estimado ~{overflow:.1f} GiB, RAM libre {ram_avail:.1f} GiB).")
        cmd = gguf_command(server, model_paths, mmproj_path, context, port, api_key, alias,
                           output=output, sampling=sampling,
                           reasoning=bool(params.get("reasoning")),
                           api_key_file=_api_key_file(),
                           kv_cache=str(params.get("kv_cache") or "auto"),
                           cpu_offload=cpu_offload,
                           n_cpu_moe=n_cpu_moe)
        start_label = "Iniciando llama-server..."

    # La clave tambien queda en .api-key (0600) para vLLM: permite verificar
    # una adopcion futura si server.json falta o esta corrupto.
    write_api_key_file(api_key)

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
    tools_supported = _tools_supported_for_config(cfg)
    try:
        pid_identity = process_identity(proc.pid)
        state = {
            "pid": proc.pid,
            "pid_identity": pid_identity,
            "ready": False,
            "config": cfg,
            "tools_supported": tools_supported,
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
            "uptime_seconds": uptime_seconds,
            "cloudflared_pid": None,
            "cloudflared_identity": None,
            "tunnel_url": None,
        }
        write_json(STATE_PATH, state)
    except BaseException:
        try:
            markers = ("llama-server",) if backend == "llamacpp" else ("vllm",)
            result = terminate_pid(proc.pid, "servidor del modelo",
                                   process_identity(proc.pid), markers, port=port)
            if not terminate_succeeded(result):
                log("Aviso: el servidor recien creado no se pudo detener completo.")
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
        try:
            stop_server(state)
        except Exception as stop_exc:
            log(f"Aviso: no se pudo limpiar el servidor fallido: {stop_exc}")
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


def _auth_status(base_url, api_key, timeout=6):
    """'enforced' (401/403 sin clave y con clave falsa), 'open' (200) o 'unknown'."""
    base = base_url.rstrip("/")
    deadline = time.monotonic() + max(0.05, float(timeout))
    fake_key = "colab-t3-invalid-" + secrets.token_hex(12)
    if fake_key == str(api_key or ""):
        fake_key += "x"
    for key in (None, fake_key):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "unknown"
        status, _body, _raw = http_json(base + "/models", key,
                                        timeout=max(0.05, remaining))
        if status in (401, 403):
            continue
        if status == 200:
            return "open"
        return "unknown"
    return "enforced"


def _auth_enforced(base_url, api_key, timeout=6):
    """True solo si /v1/models rechaza sin clave y con una clave falsa (401/403)."""
    return _auth_status(base_url, api_key, timeout=timeout) == "enforced"


def _url_works(root_url, api_key, timeout=12):
    if not _trusted_url(root_url):
        return False
    base = root_url.rstrip("/") + "/v1"
    deadline = time.monotonic() + max(0.05, float(timeout))
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    status, _body, _raw = http_json(base + "/models", api_key,
                                    timeout=max(0.05, remaining))
    if status != 200:
        return False
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    return _auth_enforced(base, api_key, timeout=remaining)


def _wait_url_works(root_url, api_key, timeout=None, interval=1.5):
    """Espera a que el tunel publico sirva /v1/models con auth obligatoria."""
    deadline = time.monotonic() + (CLOUDFLARED_READY_TIMEOUT if timeout is None else timeout)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if _url_works(root_url, api_key, timeout=remaining):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(interval, remaining))


def _local_server_ready(port, api_key, alias=""):
    """Comprueba health, /v1/models con clave y rechazo sin clave/clave falsa."""
    alive, health_status, _body = server_health(port, timeout=STATUS_HEALTH_TIMEOUT)
    if not alive:
        return False, f"health={health_status}"
    ids = served_model_ids(port, api_key, timeout=STATUS_MODELS_TIMEOUT)
    if not ids:
        return False, "models no responde con la clave configurada"
    if alias and alias not in ids:
        return False, f"el modelo {alias!r} no aparece en /v1/models"
    base = f"http://127.0.0.1:{int(port)}/v1"
    auth_state = _auth_status(base, api_key, timeout=STATUS_MODELS_TIMEOUT)
    if auth_state == "open":
        return False, "el motor no exige la API key (responde sin clave o con clave falsa)"
    if auth_state != "enforced":
        return False, "no se pudo comprobar la API key (timeout o error)"
    return True, ""


def _is_open_auth_failure(detail):
    text = str(detail or "")
    return ("no exige la API key" in text or text.startswith("auth abierta")
            or "200 sin clave" in text)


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
    """Descarga cloudflared en temporal, valida SHA-256/ejecutable y renombra atomico."""
    if CLOUDFLARED_BIN.is_file():
        try:
            existing_ok = (sha256_file(CLOUDFLARED_BIN).lower() == CLOUDFLARED_SHA256.lower()
                           and _cloudflared_valid(CLOUDFLARED_BIN))
        except OSError:
            existing_ok = False
        if existing_ok:
            return CLOUDFLARED_BIN
        try:
            CLOUDFLARED_BIN.unlink()
        except OSError:
            pass
    work = Path(CLOUDFLARED_BIN).parent
    work.mkdir(parents=True, exist_ok=True)
    tmp = Path(CLOUDFLARED_BIN).with_name(Path(CLOUDFLARED_BIN).name + f".tmp-{os.getpid()}")
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    log(f"Descargando cloudflared {CLOUDFLARED_VERSION} (tunel alternativo)...")
    try:
        with Heartbeat("Descargando cloudflared"):
            run(["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "3",
                 "--connect-timeout", "20", "-sS", "-o", str(tmp), CLOUDFLARED_URL],
                quiet=True, timeout=600)
        actual_hash = sha256_file(tmp).lower()
        if actual_hash != CLOUDFLARED_SHA256.lower():
            raise RuntimeError(
                f"SHA-256 no coincide para cloudflared: esperado "
                f"{CLOUDFLARED_SHA256}, obtenido {actual_hash}.")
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
    ready, ready_detail = False, ""
    open_auth = False
    for attempt in range(3):
        ready, ready_detail = _local_server_ready(
            port, api_key, str(cfg.get("alias") or ""))
        if ready:
            break
        if _is_open_auth_failure(ready_detail):
            open_auth = True
            break
        if attempt < 2:
            time.sleep(0.5)
    if not ready:
        if not open_auth:
            # Un timeout o un hipo local no justifica destruir el tunel existente.
            raise RuntimeError(
                f"El servidor remoto no esta sano ({ready_detail}); "
                "no se abre ni reutiliza cloudflared y se conserva el tunel existente.")
        # Si habia un cloudflared nuestro apuntando a este puerto, no dejar la
        # URL publica viva cuando el motor no valida (p. ej. sin auth).
        cleanup_error = None
        if (cf_pid and pid_alive(cf_pid) and cf_identity
                and pid_matches(cf_pid, cf_identity, ("cloudflared",))):
            result = terminate_pid(cf_pid, "cloudflared", cf_identity, ("cloudflared",))
            if not terminate_succeeded(result):
                cleanup_error = "no se pudo detener el cloudflared anterior"
            else:
                state["cloudflared_pid"] = None
                state["cloudflared_identity"] = None
                state["tunnel_url"] = None
                write_json(STATE_PATH, state)
        if cleanup_error is None:
            try:
                stopped_orphan = stop_orphan_cloudflared(port)
            except RuntimeError as exc:
                cleanup_error = str(exc)
            else:
                if stopped_orphan:
                    state["cloudflared_pid"] = None
                    state["cloudflared_identity"] = None
                    state["tunnel_url"] = None
                    write_json(STATE_PATH, state)
        if cleanup_error:
            raise RuntimeError(
                f"El servidor remoto no valida ({ready_detail}) y {cleanup_error}; "
                "se conserva el estado.")
        raise RuntimeError(
            f"El servidor remoto no esta sano o no exige la API key ({ready_detail}); "
            "no se abre ni reutiliza cloudflared.")
    if (cf_pid and pid_alive(cf_pid)
            and cf_identity and pid_matches(cf_pid, cf_identity, ("cloudflared",))
            and old_url and _trusted_url(old_url)):
        for attempt in range(3):
            if _url_works(old_url, api_key):
                remember_secrets(old_url)
                log(f"cloudflared ya esta en marcha: {old_url}")
                return {"action": "cloudflared", "reused": True, "tunnel_url": old_url,
                        "port": port, "instance_id": state.get("instance_id"),
                        "config_hash": current_hash}
            if attempt < 2:
                time.sleep(0.5)
    if cf_pid and pid_alive(cf_pid):
        result = terminate_pid(cf_pid, "cloudflared", cf_identity, ("cloudflared",))
        if not terminate_succeeded(result):
            if result == TERMINATE_NOT_OURS:
                detail = "no coincide con la identidad guardada"
            else:
                detail = "no se pudo detener"
            raise RuntimeError(
                f"El cloudflared anterior {detail}; se conserva el estado.")
        state["cloudflared_pid"] = None
        state["cloudflared_identity"] = None
        state["tunnel_url"] = None
        write_json(STATE_PATH, state)

    # Un cloudflared huerfano (p. ej. de un server.json perdido) no debe quedar
    # publico en paralelo al tunel que se va a abrir.
    stop_orphan_cloudflared(port)
    ensure_cloudflared_bin()

    log(f"Abriendo tunel Cloudflare hacia http://127.0.0.1:{port} ...")
    prepare_log(TUNNEL_LOG)
    proc = subprocess.Popen(
        [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--protocol", "http2",
         "--http-host-header", f"localhost:{port}", "--url", f"http://127.0.0.1:{port}"],
        env=_env_without_hf_token(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    start_log_pump(proc, TUNNEL_LOG)
    reap_async(proc)
    tunnel_url = None
    try:
        deadline = time.monotonic() + 60
        last_note = 0.0
        while time.monotonic() < deadline:
            if not pid_alive(proc.pid):
                raise RuntimeError("cloudflared termino antes de publicar una URL.\n"
                                   + redact(tail_file(TUNNEL_LOG, 25)))
            tunnel_url = _cloudflared_url()
            if tunnel_url and _trusted_url(tunnel_url):
                break
            now = time.monotonic()
            if now - last_note >= 10:
                log(f"  esperando la URL de cloudflared... ({int(60 - (deadline - now))} s)")
                last_note = now
            time.sleep(0.7)
        if not tunnel_url:
            raise RuntimeError("cloudflared no publico una URL en 60 s.\n"
                               + redact(tail_file(TUNNEL_LOG, 25)))
        remember_secrets(tunnel_url)
        state["cloudflared_pid"] = proc.pid
        state["cloudflared_identity"] = process_identity(proc.pid)
        state["tunnel_url"] = tunnel_url
        write_json(STATE_PATH, state)
        if not _wait_url_works(tunnel_url, api_key):
            raise RuntimeError(
                "El tunel Cloudflare se abrio pero el endpoint publico no valido "
                "(health/models/API key); se detiene el tunel recien creado.")
    except BaseException:
        stopped_new = False
        try:
            result = terminate_pid(proc.pid, "cloudflared",
                                   process_identity(proc.pid), ("cloudflared",))
            stopped_new = terminate_succeeded(result)
        finally:
            if stopped_new:
                state["cloudflared_pid"] = None
                state["cloudflared_identity"] = None
                state["tunnel_url"] = None
            else:
                # No se pudo parar el cloudflared recien creado: conservar su
                # registro para que stop/down puedan reintentarlo.
                state["cloudflared_pid"] = proc.pid
                state["cloudflared_identity"] = process_identity(proc.pid)
                state["tunnel_url"] = tunnel_url
                log("Aviso: el cloudflared recien creado no se pudo detener; se conserva su registro.")
            try:
                write_json(STATE_PATH, state)
            except Exception:
                pass
        raise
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
        "server_running": bool(alive and state.get("pid") and pid_alive(state.get("pid"))
                               and pid_matches(state.get("pid"),
                                               state.get("pid_identity"), ())),
        "health_status": health_status,
        "model_ids": ids,
        "context": served_context(port, api_key, cfg.get("context"),
                                  timeout=STATUS_PROPS_TIMEOUT) if alive else None,
        "server_pid": state.get("pid"),
        "cloudflared_running": bool(state.get("cloudflared_pid")
                                    and pid_alive(state.get("cloudflared_pid"))
                                    and pid_matches(state.get("cloudflared_pid"),
                                                    state.get("cloudflared_identity"),
                                                    ("cloudflared",))),
        "tunnel_url": state.get("tunnel_url"),
        "instance_id": state.get("instance_id"),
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
    print(redact(tail_log_rotated(SERVER_LOG, lines), [secret, tunnel_url]), flush=True)
    if Path(TUNNEL_LOG).exists() or Path(str(TUNNEL_LOG) + ".1").exists():
        log("===== cloudflared.log (ultimas 40 lineas) =====")
        print(redact(tail_log_rotated(TUNNEL_LOG, 40), [secret, tunnel_url]), flush=True)
    return {"action": "logs", "lines": lines}


def action_stop(params):
    port_hint = params.get("port")
    if port_hint in (None, "") and isinstance(params.get("config"), dict):
        port_hint = params["config"].get("port")
    stop_server(port_hint=port_hint)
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
        elif action == "secure_hf_token":
            with action_lock():
                result = action_secure_hf_token(params)
        elif action == "cleanup_hf_token":
            with action_lock():
                result = action_cleanup_hf_token(params)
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
        token_path = params.get("hf_token_file")
        if action == "bootstrap" and _valid_hf_token_path(token_path):
            try:
                Path(token_path).unlink(missing_ok=True)
            except OSError:
                pass
        payload = {"action": action, "error": redact(message)}
        if nonce:
            payload["_nonce"] = nonce
        emit_result(payload, ok=False)


if __name__ == "__main__":
    main()
