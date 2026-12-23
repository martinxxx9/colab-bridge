#!/usr/bin/env python3
"""colab-t3: GPU de Google Colab (via colab-grab) + multimotor + OpenCode/T3 Code.

Motores: llama.cpp para GGUF, vLLM para Safetensors estandar y el fork
oficial de vLLM de Mistral para checkpoints nativos Mistral (NemoChonk).

Flujo principal (`colab-t3 up`):
  1. Usa el CLI oficial de Colab y `colab-grab` (GodGMN/colab-grab) para
     conseguir una sesion con GPU (por defecto A100).
  2. Ejecuta `remote/agent.py` dentro del kernel de Colab: descarga llama.cpp
     precompilado (CUDA 12.8), descarga el GGUF desde Hugging Face y levanta
     `llama-server` con API compatible con OpenAI.
  3. Abre un tunel SSH local con `colab ssh --proxy-mode` (sin exponer nada a
     Internet). Si se pide `--tunnel cloudflared` de forma explicita, usa
     cloudflared; `--tunnel auto` no cae a una URL publica en silencio.
  4. Registra el proveedor en la configuracion de OpenCode para que T3 Code
     pueda seleccionar el modelo.

Solo usa la biblioteca estandar de Python (3.10+; se recomienda 3.12+).
"""

import argparse
import base64
import codecs
import contextlib
import http.client
import json
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
import zlib
from pathlib import Path

try:
    import backends
except ImportError:  # ejecucion como script suelto sin el resto del paquete
    backends = None  # type: ignore[assignment]

VERSION = "1.6.4"
# Si no se conoce la KV real del modelo (p. ej. GGUF externo sin metadatos),
# margen conservador en KiB/token, alineado con models.UNKNOWN_KV_KIB.
UNKNOWN_KV_KIB = 512
TOOL_DIR = Path(__file__).resolve().parent
REMOTE_AGENT = TOOL_DIR / "remote" / "agent.py"

DEFAULT_SESSION = "colab-bridge"
DEFAULT_GPU = "A100,H100,G4"
# colab-grab fija 60 s como suelo de cortesia (con jitter de hasta +50 %).
# Usamos 60 s como base por defecto (rondas de 60-90 s) en vez de los 90 s
# historicos, sin bajar nunca del suelo.
MIN_EVERY = 60
DEFAULT_EVERY = 60
LEGACY_DEFAULT_EVERY = 90
# Tope de la base del backoff, antes del jitter: la espera real llega a 1,5 veces
# la base (120-180 s). Un --every mayor que este valor pasa a ser la base.
MAX_GRAB_BACKOFF = 120
# Pausa entre dos `colab new` de una misma ronda (tambien entre --high-mem y su
# reintento estandar), para no lanzar rafagas de peticiones.
GRAB_REQUEST_SPACING = 15
# Tras un HTTP 429 la espera base es la maxima del backoff normal multiplicada
# por 2, 4 y, como tope, 6 (240, 480 y 720 s con el --every por defecto).
RATE_LIMIT_MAX_FACTOR = 6
VALID_GPUS = ("T4", "L4", "G4", "H100", "A100")
# Aceleradores de forma unica en Colab (google-colab-cli 0.8.1 solo omite
# shape=hm en L4/V5E1/V6E1 y deja pasar shape=hm en G4/H100 -> HTTP 400).
SINGLE_SHAPE_GPUS = frozenset({"G4", "H100", "L4"})
# Orden de fallback cuando se activa --fallback y la GPU pedida no tiene cupo.
GPU_FALLBACK_ORDER = {
    "G4": ("A100", "H100"),
    "H100": ("A100", "G4"),
    "A100": ("H100", "G4"),
    "L4": ("T4",),
    "T4": (),
}
# Alias para pedir las tres GPU grandes en un solo --gpu. Colab puede asignar
# una GPU distinta de la solicitada (p. ej. responder a G4 con una A100/H100).
GPU_ALIASES = {
    "PREMIUM": "A100,H100,G4",
    "A100-H100-G4": "A100,H100,G4",
}
DEFAULT_REPO = "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF"
DEFAULT_QUANT = "Q4_K_M"
DEFAULT_MODEL_FILE = "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
DEFAULT_MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"
DEFAULT_ALIAS = "qwen4-35b-a3b-cyber"
DEFAULT_DISPLAY_NAME = "Qwen4 35B A3B Cyber Q4_K_M (Colab A100)"
DEFAULT_PROVIDER = "colab"
DEFAULT_CLIENT = "T3 Code"
DEFAULT_LOCAL_PORT = 18080
# En las VM de Colab el puerto 8080 lo ocupa un proceso `node` de la propia
# plataforma (comprobado en una sesion T4 real); 8090 esta libre.
DEFAULT_REMOTE_PORT = 8090
DEFAULT_OUTPUT = 16384
DEFAULT_LLAMA_TAG = "b13489"
DEFAULT_OPENCODE_MODEL = "colab/qwen4-35b-a3b-cyber"

COLAB_CLI_SPEC = "google-colab-cli==0.8.1"
# El token HF se sube a la VM como archivo temporal (nunca en PARAMS/codigo)
# y el agente remoto lo consume y borra al iniciar el bootstrap.
REMOTE_HF_TOKEN_UPLOAD = "/content/.colab-t3-hf-token"
REMOTE_HF_TOKEN_FILE = "/content/.colab-t3-hf-token"
KNOWN_LLAMA_TAGS = frozenset({"b13335", "b13489"})
MIN_MMPROJ_LLAMA_TAG = "b13489"
MAX_HTTP_RESPONSE = 4 * 1024 * 1024
MAX_LOG_LINES = 2000
KEYRING_SERVICE = "Colab Bridge"
HF_TOKEN_ACCOUNT = "hf_token"
REPO_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
QUANT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,31}")
LLAMA_TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
SESSION_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+\S+\s+\|\s+Hardware:\s*(?P<hardware>[^|]+?)\s+"
    r"\|\s+Shape:\s*(?P<shape>[^|]+?)\s+\|\s+Variant:\s*(?P<variant>[^|]+?)"
    r"(?:\s+\|\s+Status:\s*(?P<status>.*?))?\s*$"
)
# `colab sessions` avisa explicitamente cuando no quedan asignaciones activas.
NO_SESSIONS_RE = re.compile(r"^\[colab\]\s+No active sessions found on server\.?\s*$", re.I)
RESULT_RE = re.compile(r"COLAT3_RESULT=(\{.*\})\s*$")
SESSION_TIMEOUT = 60
BOOTSTRAP_IDLE_TIMEOUT = 300
DRIVE_TIMEOUT = 600
STOP_TIMEOUT = 60
STREAM_OUTPUT_LIMIT = 256 * 1024
STREAM_PENDING_LIMIT = 16 * 1024
CAPTURE_OUTPUT_LIMIT = 256 * 1024
LOCAL_TIMEOUT_GRACE = 30
TUNNEL_RETRY_ATTEMPTS = 3
GRAB_COMMAND_TIMEOUT = 180
OAUTH_WINDOW = 600.0
LOGIN_IDLE_TIMEOUT = 600
LOGIN_TIMEOUT = 900
VISION_SMOKE_TIMEOUT = 120.0


class ToolError(RuntimeError):
    """Error esperado con un mensaje claro para el usuario."""


# ---------------------------------------------------------------------------
# Salida y utilidades
# ---------------------------------------------------------------------------

# El registro del CLI se mantiene en espanol para la UI en es/gl. La UI en
# ingles envia COLAB_T3_LANG=en y conserva el diccionario EN parcial historico.
CLI_LANG = str(os.environ.get("COLAB_T3_LANG", "es") or "es").lower()

_EN_TEXT = {
    "Solicitando": "Requesting", "no disponible para esta cuenta": "not available for this account",
    "sin capacidad": "no capacity", "Colab limita el ritmo de peticiones": "Colab is rate limiting requests", "sin cupo temporal (limite de sesiones": "temporarily out of quota (session limit",
    "fallo con --high-mem": "failed with --high-mem", "reintentando forma estandar...": "retrying the standard shape...", "Esperando disponibilidad en Colab": "Waiting for Colab capacity",
    "Preparando la VM de Colab": "Preparing the Colab VM", "Esto puede tardar varios minutos la primera vez.": "This may take several minutes the first time.",
    "GPU conseguida": "GPU acquired", "sesion": "session", "Sesion": "Session",
    "Iniciando sesion en Colab (si ya tienes token, se reutiliza)...": "Starting the Colab session (an existing token is reused)...",
    "Sesion de Colab lista.": "Colab session ready.", "Montando Google Drive. Autoriza el acceso solo si confías en esta VM.": "Mounting Google Drive. Authorize access only if you trust this VM.",
    "Configuracion de OpenCode actualizada": "OpenCode configuration updated", "OpenCode reconoce el modelo": "OpenCode recognizes the model",
    "Endpoint operativo": "Endpoint is ready", "Probando una peticion de chat minima (smoke test)...": "Testing a minimal chat request (smoke test)...",
    "Smoke test correcto": "Smoke test passed", "Validando herramientas...": "Validating tools...",
    "Abriendo tunel SSH local": "Opening local SSH tunnel", "Tunel SSH local activo": "Local SSH tunnel active",
    "Cerrando tunel SSH local": "Closing local SSH tunnel", "Liberando GPU": "Releasing GPU",
    "Sesión de Colab detenida.": "Colab session stopped.", "Sesion de Colab detenida.": "Colab session stopped.",
    "Listo. La GPU ya no deberia estar consumiendo unidades.": "Done. The GPU should no longer consume units.",
    "No hay ningun servidor remoto en marcha.": "No remote server is running.", "El servidor remoto ya estaba levantado": "The remote server was already running",
    "El servidor ya esta configurado con estos parametros; comprobando salud...": "The server is already configured with these parameters; checking health...",
    "Servidor reutilizado; no hace falta descargar ni reiniciar nada.": "Reusing the server; no download or restart is needed.",
    "Disco:": "Disk:", "Poco espacio en disco": "Not enough disk space", "GPU:": "GPU:", "VRAM:": "VRAM:",
    "Iniciando vLLM...": "Starting vLLM...", "Iniciando llama-server...": "Starting llama-server...",
    "Servidor listo en": "Server ready at", "El servidor no estuvo listo tras": "The server was not ready after",
    "Tiempo de espera agotado; comando terminado.": "Timed out; command stopped.",
    "Interrumpido por el usuario.": "Interrupted by the user.", "Consejo: si Colab no tiene cupo, esto puede tardar; puedes dejar la ventana abierta.": "Tip: if Colab has no capacity, this may take a while; you can leave the window open.",
    "No se ha descargado el modelo.": "The model was not downloaded.", "El tunel SSH no esta disponible": "The SSH tunnel is unavailable",
    "Abriendo tunel Cloudflare hacia el servidor del modelo...": "Opening a Cloudflare tunnel to the model server...",
    "Esperando a que el tunel publico responda...": "Waiting for the public tunnel to respond...",
    "Tunel Cloudflare activo": "Cloudflare tunnel active", "Leyendo logs remotos": "Reading remote logs",
    "Túnel SSH comprobado.": "SSH tunnel checked.", "OpenCode configurado en": "OpenCode configured at",
    "OpenCode no tiene el proveedor": "OpenCode does not have provider",
    "Consultando el servicio": "Contacting the service", "Preparando la máquina": "Preparing the machine",
    "Conectando con Google": "Connecting to Google", "Clave copiada durante 45 s. Puede permanecer en el historial del portapapeles.": "Key copied for 45 s. It may remain in the clipboard history.",
    "Actividad copiada al portapapeles.": "Activity copied to the clipboard.", "Copiado al portapapeles.": "Copied to the clipboard.",
}

def _localize(text):
    if CLI_LANG != "en":
        return str(text)
    out = str(text)
    for source, target in sorted(_EN_TEXT.items(), key=lambda item: len(item[0]), reverse=True):
        out = out.replace(source, target)
    return out

_PUBLIC_TUNNEL_URL_RE = re.compile(
    r"https?://[a-z0-9-]+\.trycloudflare\.com(?::\d+)?(?:/[^\s\"'<>]*)?", re.I)


def redact_public_url(text):
    """Enmascara URLs publicas trycloudflare como cualquier otro secreto."""
    return _PUBLIC_TUNNEL_URL_RE.sub("***", str(text or ""))


def _clean(text):
    text = redact_public_url(text)
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    return str(text).encode(enc, errors="replace").decode(enc, errors="replace")


def emit(text="", end="\n"):
    raw = str(text)
    if not any(raw.startswith(prefix) for prefix in ("GPU_INFO=", "COLAT3_RESULT=", "SPEED=", "TRANSFER_GIB=", "TOOLS=")):
        raw = _localize(raw)
    sys.stdout.write(_clean(raw) + end)
    sys.stdout.flush()


def step(text):
    emit("[..] " + text)


def ok(text):
    emit("[ok] " + text)


def warn(text):
    emit("[!] " + text)


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _tail(text, lines=12):
    rows = [r for r in str(text or "").splitlines() if r.strip()]
    return "\n".join(rows[-lines:])


def _child_process_flags(new_group=False):
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if PORTABLE else 0
        if new_group:
            flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        return flags
    return 0


def _hf_token_valid(token):
    return (isinstance(token, str) and bool(token) and len(token) <= 512
            and not any(ch.isspace() or ord(ch) < 32 for ch in token))


def _keyring_enabled():
    return os.environ.get("BRIDGE_NO_KEYRING") != "1"


def save_hf_token(token):
    """Guarda el token de Hugging Face en el llavero del sistema."""
    cleaned = str(token or "").strip() if token is not None else ""
    if not _hf_token_valid(cleaned):
        raise ToolError("Token de Hugging Face no valido.")
    if not _keyring_enabled():
        raise ToolError("El llavero esta deshabilitado (BRIDGE_NO_KEYRING=1).")
    try:
        import keyring
        keyring.set_password(KEYRING_SERVICE, HF_TOKEN_ACCOUNT, cleaned)
    except Exception as exc:
        raise ToolError("Desbloquea el llavero del sistema o instala keyring.") from exc
    return True


def load_hf_token():
    """Lee el token de Hugging Face del llavero del sistema (vacio si no esta)."""
    if not _keyring_enabled():
        return ""
    try:
        import keyring
        secret = keyring.get_password(KEYRING_SERVICE, HF_TOKEN_ACCOUNT)
    except Exception:
        return ""
    if not isinstance(secret, str):
        return ""
    cleaned = secret.strip()
    return cleaned if _hf_token_valid(cleaned) else ""


def clear_hf_token():
    """Borra el token de Hugging Face del llavero del sistema."""
    if not _keyring_enabled():
        return False
    ok_del, _err = _keyring_delete(HF_TOKEN_ACCOUNT)
    return bool(ok_del)


def _local_hf_token():
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
             or "").strip()
    if token:
        if not _hf_token_valid(token):
            raise ToolError("HF_TOKEN no valido: revisa el valor del entorno.")
        return token
    return load_hf_token()


def _upload_hf_token(colab, session, token):
    """Sube el token a un archivo unico temporal, fija 0600 remoto y lo borra local.

    El contenido no va en argv, PARAMS, codigo ejecutado ni historial del CLI.
    Devuelve la ruta remota unica para el bootstrap y la limpieza posterior.
    """
    token = str(token or "").strip()
    if not token or len(token) > 512 or any(ch.isspace() or ord(ch) < 32 for ch in token):
        raise ToolError("Token de Hugging Face no valido.")
    owner = secrets.token_hex(16)
    remote_path = f"{REMOTE_HF_TOKEN_UPLOAD}.{owner}"
    tmp_dir = state_dir() / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="hf-token-", suffix=".txt", dir=str(tmp_dir))
    upload_started = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(token + "\n")
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        upload_started = True
        try:
            res = run_capture(
                colab_command(colab, "upload", "-s", session, tmp_name, remote_path),
                timeout=60, env=colab_env())
        except subprocess.TimeoutExpired as exc:
            raise ToolError("Tiempo agotado enviando el token HF a la VM.") from exc
        if res.returncode != 0:
            raise ToolError("No se pudo enviar el token HF a la VM para la descarga gated.")
        if not _secure_remote_hf_token(colab, session, remote_path):
            raise ToolError("No se pudieron fijar permisos 0600 al token HF en la VM.")
        return remote_path
    except BaseException:
        if upload_started:
            try:
                if not _cleanup_remote_hf_token(colab, session, remote_path):
                    warn("No se pudo confirmar el borrado del token HF temporal en la VM.")
            except Exception as exc:
                warn(f"No se pudo borrar el token HF temporal en la VM: {exc}")
        raise
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def _start_bounded_reader(stream, limit):
    """Drena el pipe en segundo plano reteniendo solo los ultimos `limit` chars.

    Devuelve (leer, hilo): `leer()` da lo retenido aunque el hilo siga vivo. El
    hilo es el unico que cierra el pipe.
    """
    chunks = deque()
    total = [0]
    lock = threading.Lock()

    def remember(text):
        if not text:
            return
        with lock:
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

    def snapshot():
        with lock:
            return "".join(chunks)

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
            with contextlib.suppress(Exception):
                stream.close()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return snapshot, thread


def run_capture(cmd, timeout=None, env=None, cwd=None):
    """Ejecuta un comando sin mostrar salida; devuelve CompletedProcess (texto).

    El proceso tiene su propio grupo/sesion para poder matar tambien a sus
    descendientes (pip, git, etc.) cuando vence el timeout. La salida se
    drena siempre pero se retiene acotada para no agotar la memoria.
    """
    if env is None:
        env = colab_env()
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=str(cwd) if cwd else None,
        creationflags=_child_process_flags(new_group=True),
        start_new_session=(os.name != "nt"),
    )
    try:
        output, reader = _start_bounded_reader(proc.stdout, CAPTURE_OUTPUT_LIMIT)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_process_tree(proc.pid)
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
            reader.join(timeout=5)
            raise
        # Un nieto puede heredar el pipe y mantenerlo abierto: no se cierra desde
        # aqui, porque en Windows close() espera a la lectura en curso y colgaria.
        reader.join(timeout=5)
    except subprocess.TimeoutExpired:
        raise  # el arbol ya se termino arriba
    except BaseException:
        # Como en run_stream: el hijo vive en su propio grupo y cancelar lo dejaria
        # huerfano (p. ej. `colab upload` enviando el token HF tras la limpieza).
        # Con returncode ya esta recogido y su PID puede ser de otro: no se toca.
        if proc.returncode is None:
            with contextlib.suppress(Exception):
                kill_process_tree(proc.pid)
                proc.wait(timeout=10)
        raise
    return subprocess.CompletedProcess([str(c) for c in cmd], proc.returncode,
                                       output(), None)


def run_stream(cmd, env=None, cwd=None, echo=True, timeout=None, idle_timeout=None,
               hide_prefixes=()):
    """Ejecuta un comando mostrando su salida en vivo (stdin heredado).

    Se lee en bruto para poder mostrar tambien prompts sin salto de linea
    (por ejemplo el prompt de autenticacion OAuth de `colab`).
    `timeout` limita el tiempo total y `idle_timeout` el tiempo sin salida.
    La salida devuelta se conserva acotada para no crecer sin limite en memoria.
    Devuelve (returncode, salida_reciente).
    """
    if env is None:
        env = colab_env()
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdin=None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=str(cwd) if cwd else None,
        creationflags=_child_process_flags(new_group=True),
        start_new_session=(os.name != "nt"),
        bufsize=0,
    )
    chunks = deque()
    total = [0]
    output_lock = threading.Lock()
    last_activity = [time.monotonic()]
    interactive = [False]
    interactive_until = [0.0]
    prompt_window = [""]
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    auth_prompts = ("Enter the authorization code:", "Press Enter after you have granted access",
                    "https://accounts.google.com/")

    def remember(text):
        if not text:
            return
        with output_lock:
            chunks.append(text)
            total[0] += len(text)
            excess = total[0] - STREAM_OUTPUT_LIMIT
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

    hidden = tuple(hide_prefixes or ())
    pending = ""
    pending_over = False

    abandoned = threading.Event()

    def show_line(line):
        clean = ANSI_RE.sub("", line)
        if hidden and any(clean.startswith(prefix) for prefix in hidden):
            return
        sys.stdout.write(_clean(line))
        sys.stdout.flush()

    def feed_pending(text):
        nonlocal pending, pending_over
        index = 0
        while index < len(text):
            if text[index] == "\n":
                if pending_over:
                    pending += "... [linea larga omitida]"
                    pending_over = False
                show_line(pending + "\n")
                pending = ""
                index += 1
                continue
            if pending_over:
                next_newline = text.find("\n", index)
                if next_newline < 0:
                    return
                index = next_newline
                continue
            next_newline = text.find("\n", index)
            end = len(text) if next_newline < 0 else next_newline
            part = text[index:end]
            room = STREAM_PENDING_LIMIT - len(pending)
            if len(part) > room:
                pending += part[:max(0, room)]
                pending_over = True
                index = end
            else:
                pending += part
                index = end

    def reader():
        nonlocal pending, pending_over
        try:
            while True:
                data = os.read(proc.stdout.fileno(), 4096)
                if not data:
                    break
                text = decoder.decode(data)
                if text:
                    last_activity[0] = time.monotonic()
                    prompt_window[0] = (prompt_window[0] + text)[-128:]
                    if not interactive[0] and any(marker in prompt_window[0] for marker in auth_prompts):
                        interactive[0] = True
                        interactive_until[0] = time.monotonic() + OAUTH_WINDOW
                    remember(text)
                    if echo and not abandoned.is_set():
                        if hidden:
                            feed_pending(text)
                        else:
                            sys.stdout.write(_clean(text))
                            sys.stdout.flush()
            tail = decoder.decode(b"", final=True)
            if tail:
                last_activity[0] = time.monotonic()
                remember(tail)
                if echo:
                    if hidden:
                        feed_pending(tail)
                    else:
                        sys.stdout.write(_clean(tail))
                        sys.stdout.flush()
            if echo and not abandoned.is_set() and hidden and (pending or pending_over):
                if pending_over:
                    pending += "... [linea larga omitida]"
                show_line(pending)
                pending = ""
        except Exception:
            pass
        finally:
            if abandoned.is_set():
                with contextlib.suppress(Exception):
                    proc.stdout.close()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    started = time.monotonic()
    timed_out = False
    rc = None
    try:
        while True:
            try:
                rc = proc.wait(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                if interactive[0]:
                    if now >= interactive_until[0]:
                        timed_out = True
                        break
                    continue
                if timeout is not None and now - started >= timeout:
                    timed_out = True
                    break
                if idle_timeout is not None and now - last_activity[0] >= idle_timeout:
                    timed_out = True
                    break
    except BaseException:
        # El hijo vive en su propio grupo: sin esto, cancelar dejaria
        # `colab new` pidiendo una GPU en segundo plano.
        kill_process_tree(proc.pid)
        raise
    if timed_out:
        kill_process_tree(proc.pid)
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            rc = 124
        if echo:
            emit()
            warn("Tiempo de espera agotado; comando terminado.")
    thread.join(timeout=5)
    if thread.is_alive():
        # Un nieto conserva el pipe: en Windows close() esperaria a la lectura
        # en curso. El lector lo cierra cuando llegue el EOF.
        abandoned.set()
    else:
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except OSError:
            pass
    if timed_out:
        rc = 124
    with output_lock:
        output = "".join(chunks)
    return rc, output


def _starttime_key(value):
    if value in (None, ""):
        return ""
    return urllib.parse.quote(str(value), safe="")


def _ps_starttime(pid):
    """Inicio estable via ps (macOS/POSIX sin /proc); se normaliza sin ':'."""
    try:
        # lstart depende del idioma y la zona horaria del proceso que pregunta:
        # la app abierta desde Finder y una terminal deben obtener el mismo token.
        env = dict(colab_env(), LC_ALL="C", TZ="UTC0")
        out = run_capture(["ps", "-p", str(int(pid)), "-o", "lstart="], timeout=5,
                          env=env).stdout or ""
    except Exception:
        return None
    value = " ".join(out.split())
    return value or None


from win32_proc import (  # noqa: F401
    _WIN32_PROCESS_QUERY_LIMITED_INFORMATION,
    _WIN32_STILL_ACTIVE,
    _WIN32_ERROR_ACCESS_DENIED,
    _WIN32_EPOCH_OFFSET_100NS,
    _win32_kernel32,
    _win32_pid_alive,
    _win32_process_starttime,
)


_ORIG_RUN_CAPTURE = run_capture


def _process_starttime(pid):
    """Inicio del proceso como token comparable (sin ':' para el lock)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if os.name == "nt":
        if run_capture is _ORIG_RUN_CAPTURE:
            return _win32_process_starttime(pid)
        info = _windows_process_info(pid)
        return (info or {}).get("starttime") or None
    if sys.platform == "darwin":
        return _ps_starttime(pid)
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return stat_text.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        if not Path("/proc").is_dir():
            return _ps_starttime(pid)
        return None


_OWN_START_CACHE = (None, "")


def _own_starttime_key():
    """Starttime del proceso propio cacheado (evita PowerShell repetido en Windows)."""
    global _OWN_START_CACHE
    func = _process_starttime
    if _OWN_START_CACHE[0] is func:
        return _OWN_START_CACHE[1]
    value = _starttime_key(func(os.getpid()) or "")
    _OWN_START_CACHE = (func, value)
    return value


def pid_alive(pid, starttime=None):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        if run_capture is _ORIG_RUN_CAPTURE:
            if not _win32_pid_alive(pid):
                return False
        else:
            try:
                res = run_capture(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], timeout=15)
            except Exception:
                return False
            if f'"{pid}"' not in (res.stdout or ""):
                return False
    else:
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.exists():
            try:
                stat = stat_path.read_text(encoding="utf-8", errors="replace")
                if stat.rsplit(")", 1)[1].split()[0] == "Z":
                    return False
            except (OSError, IndexError):
                pass
        elif sys.platform == "darwin":
            # Sin /proc, un zombi sigue aceptando la senal 0: preguntar a ps.
            try:
                state = run_capture(["ps", "-p", str(pid), "-o", "stat="], timeout=5).stdout
            except Exception:
                state = ""
            if str(state or "").strip().startswith("Z"):
                return False
    if starttime:
        current = _process_starttime(pid)
        if current is not None and _starttime_key(current) != str(starttime):
            return False
    return True


def _process_cmdline(pid):
    """Linea de comandos del proceso (mejor esfuerzo, stdlib)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return ""
    if os.name == "nt":
        script = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"
        try:
            res = run_capture(["powershell", "-NoProfile", "-Command", script], timeout=15)
            return (res.stdout or "").strip()
        except Exception:
            return ""
    try:
        if sys.platform == "darwin":
            return run_capture(["ps", "-p", str(pid), "-o", "command="], timeout=5).stdout or ""
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return b" ".join(part for part in raw.split(b"\x00") if part).decode("utf-8", "replace")
    except OSError:
        return ""


def _windows_process_info(pid):
    pid = int(pid)
    if run_capture is _ORIG_RUN_CAPTURE and not _win32_pid_alive(pid):
        return None
    script = (
        f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}' "
        "-ErrorAction SilentlyContinue; "
        "if ($p) { Write-Output $p.Name; Write-Output $p.CommandLine; "
        "if ($p.CreationDate) { Write-Output "
        "$p.CreationDate.ToUniversalTime().ToString('o') } }"
    )
    try:
        res = run_capture(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            timeout=15,
        )
    except Exception:
        return None
    lines = [line.strip() for line in (res.stdout or "").splitlines()]
    if res.returncode != 0 or len(lines) < 2:
        return None
    return {
        "name": lines[0].lower(),
        "cmdline": lines[1],
        "starttime": lines[2] if len(lines) > 2 else "",
    }


def _local_process_info(pid):
    pid = int(pid)
    if os.name == "nt":
        return _windows_process_info(pid)
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        tokens = [part.decode("utf-8", "replace") for part in raw.split(b"\x00") if part]
    except OSError:
        tokens = []
    if not tokens and sys.platform == "darwin":
        try:
            cmdline = run_capture(["ps", "-p", str(pid), "-o", "command="], timeout=5).stdout.strip()
        except Exception:
            cmdline = ""
        tokens = shlex.split(cmdline) if cmdline else []
    if not tokens:
        return None
    starttime = None
    if Path(f"/proc/{pid}/stat").exists():
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
            starttime = stat_text.rsplit(")", 1)[1].split()[19]
        except (OSError, IndexError, ValueError):
            starttime = None
    return {
        "name": Path(tokens[0]).name.lower(),
        "cmdline": " ".join(tokens),
        "starttime": starttime,
    }


def _local_process_identity(pid):
    info = _local_process_info(pid)
    if not info:
        return {"starttime": None, "cmdline": ""}
    return {"starttime": info.get("starttime"), "cmdline": info.get("cmdline", "")[:500]}


def _is_ssh_pid(pid, session=None, expected=None):
    """Comprueba que el PID sea realmente el proceso ssh antes de matarlo."""
    if not pid_alive(pid):
        return False
    info = _local_process_info(pid)
    if not info:
        return False
    if info.get("name") not in ("ssh", "ssh.exe"):
        return False
    cmdline = info.get("cmdline", "")
    if "colab-runtime" not in cmdline or "--proxy-mode" not in cmdline:
        return False
    if session and not re.search(r"--proxy-mode\s+-s\s+" + re.escape(str(session))
                                 + r"(?:\s|$)", cmdline):
        return False
    if expected:
        expected_start = expected.get("starttime")
        if expected_start and info.get("starttime") and info["starttime"] != expected_start:
            return False
    return True


def _ssh_tunnel_matches(pid, local_port=None, session=None, expected=None):
    """True solo si el PID es un tunel SSH del bridge para ese puerto/sesion."""
    if not _is_ssh_pid(pid, session=session, expected=expected):
        return False
    info = _local_process_info(pid)
    cmdline = (info or {}).get("cmdline", "")
    if local_port is not None:
        pattern = rf"-L\s+127\.0\.0\.1:{int(local_port)}:"
        if not re.search(pattern, cmdline):
            return False
    return True


def _descendant_pids(pid):
    """Descendientes vivos de `pid` en POSIX (/proc; mejor esfuerzo)."""
    children = {}
    proc = Path("/proc")
    try:
        entries = [entry for entry in proc.iterdir() if entry.name.isdigit()]
    except OSError:
        return set()
    for entry in entries:
        try:
            stat = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            after = stat.rsplit(")", 1)[1].split()
            parent = int(after[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(parent, []).append(int(entry.name))
    found = set()
    stack = [int(pid)]
    while stack:
        current = stack.pop()
        for child in children.get(current, []):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def _proc_starttime(pid):
    """Starttime POSIX (/proc/<pid>/stat) para distinguir reutilizacion de PID."""
    try:
        stat_text = Path(f"/proc/{int(pid)}/stat").read_text(
            encoding="utf-8", errors="replace")
        after = stat_text.rsplit(")", 1)[1].split()
        return after[19]
    except (OSError, IndexError, ValueError):
        return None


def kill_process_tree(pid, grace=4.0):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return True
    if pid <= 1:
        return True
    if os.name == "nt":
        try:
            run_capture(["taskkill", "/PID", str(pid), "/T", "/F"], timeout=15)
        except Exception:
            pass
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if not pid_alive(pid):
                return True
            time.sleep(0.2)
        return not pid_alive(pid)
    try:
        getpgid = getattr(os, "getpgid", None)
        pgid = getpgid(pid) if getpgid else None
    except OSError:
        pgid = None
    own_group = pgid == pid
    targets = _descendant_pids(pid) | {pid}
    identities = {}

    def record_identities(items):
        for item in items:
            if item not in identities:
                identities[item] = _proc_starttime(item)

    def identity_ok(target):
        expected = identities.get(target)
        if expected is None:
            return True
        current = _proc_starttime(target)
        return current is not None and current == expected

    record_identities(targets)

    def same_group(target):
        if not own_group:
            return False
        getpgid_fn = getattr(os, "getpgid", None)
        if not getpgid_fn:
            return False
        try:
            return getpgid_fn(target) == pid
        except OSError:
            return False

    def signal_targets(sig):
        if own_group:
            try:
                os.killpg(pid, sig)
            except OSError:
                pass
        for target in list(targets):
            if not identity_ok(target):
                continue
            if own_group and same_group(target):
                continue
            try:
                os.kill(target, sig)
            except OSError:
                pass

    def any_alive():
        return {target for target in targets
                if identity_ok(target) and pid_alive(target)}

    def refresh_targets():
        # Recalcula descendientes desde todos los objetivos vivos: si el PID
        # raiz muere y sus hijos quedan reparentados, siguen en targets y sus
        # nuevos descendientes se descubren a partir de ellos. Si un PID fue
        # reutilizado por otro proceso, su identidad no coincide y se ignora.
        for root in list(targets):
            if not identity_ok(root):
                continue
            try:
                if not pid_alive(root):
                    continue
                found = _descendant_pids(root)
            except Exception:
                continue
            if found:
                record_identities(found)
                targets.update(found)

    signal_targets(signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        refresh_targets()
        alive = any_alive()
        if not alive:
            return True
        targets |= alive
        time.sleep(0.2)
    refresh_targets()
    signal_targets(signal.SIGKILL)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        refresh_targets()
        alive = any_alive()
        if not alive:
            return True
        for target in alive:
            if not identity_ok(target):
                continue
            if own_group and same_group(target):
                continue
            try:
                os.kill(target, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.2)
    return not any_alive()


# ---------------------------------------------------------------------------
# Rutas y estado local
# ---------------------------------------------------------------------------

STATE_SCHEMA_VERSION = 1
LEGACY_MIGRATION_FILES = ("state.json", "studio.ini", "catalog.json",
                          "catalog_safetensors.json")
LEGACY_MIGRATION_MARKER = ".legacy-migrated"
STATE_NOTICE = None
_STATE_DIR_CACHE: dict[tuple, Path] = {}


def last_state_notice():
    """Ultimo aviso de estado (cuarentena, esquema futuro, lectura fallida)."""
    return STATE_NOTICE


def _set_state_notice(message):
    global STATE_NOTICE
    STATE_NOTICE = message
    try:
        warn(message)
    except Exception:
        pass


def _resolve_state_dir_raw():
    override = os.environ.get("COLAB_T3_HOME")
    if override:
        key = ("override", override)
        if key not in _STATE_DIR_CACHE:
            _STATE_DIR_CACHE[key] = Path(override).expanduser().resolve()
        return _STATE_DIR_CACHE[key]
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        key = ("nt", local)
        if key not in _STATE_DIR_CACHE:
            _STATE_DIR_CACHE[key] = (Path(local).expanduser() / "ColabBridge").resolve()
        return _STATE_DIR_CACHE[key]
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    key = ("posix", base)
    if key not in _STATE_DIR_CACHE:
        _STATE_DIR_CACHE[key] = (Path(base).expanduser() / "colab-t3").resolve()
    return _STATE_DIR_CACHE[key]


def _atomic_write_bytes(path, data, mode=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            try:
                os.chmod(tmp, mode)
            except OSError:
                pass
        os.replace(tmp, path)
        tmp = None
        if mode is not None:
            try:
                os.chmod(path, mode)
            except OSError:
                pass
        if os.name != "nt":
            try:
                fd = os.open(str(path.parent), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError:
                pass
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _ensure_private_file(path, mode=0o600):
    """POSIX: asegura modo privado en un archivo regular sin seguir symlinks."""
    if os.name == "nt":
        return True
    path = Path(path)
    try:
        info = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode):
        return False
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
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


def _migrate_legacy_state(target=None):
    """Copia una sola vez el estado legacy ~/.colab-t3 al directorio nuevo.

    No migra venv/ ni colab-grab/ (rutas absolutas internas). Deja el legacy
    intacto para rollback y no migra si hay override COLAB_T3_HOME.
    """
    if os.environ.get("COLAB_T3_HOME"):
        return False
    target = (Path(target) if target is not None else _resolve_state_dir_raw())
    legacy = (Path.home() / ".colab-t3").resolve()
    if target == legacy:
        return False
    if (target / LEGACY_MIGRATION_MARKER).exists():
        return False
    if not (legacy / "state.json").is_file():
        return False
    try:
        target.mkdir(parents=True, exist_ok=True)
        for name in LEGACY_MIGRATION_FILES:
            source = legacy / name
            destination = target / name
            if source.is_file() and not destination.exists():
                mode = 0o600 if name == "state.json" else None
                _atomic_write_bytes(destination, source.read_bytes(), mode=mode)
        state_file = target / "state.json"
        # Un estado preexistente de una migracion parcial tambien debe quedar
        # privado; sin pisar su contenido y sin seguir symlinks.
        if _ensure_private_file(state_file) and state_file.is_file():
            _atomic_write_bytes(target / LEGACY_MIGRATION_MARKER,
                                b"migrated from ~/.colab-t3\n")
            return True
    except OSError:
        return False
    return False


def state_dir():
    target = _resolve_state_dir_raw()
    _migrate_legacy_state(target)
    return target


def state_path():
    return state_dir() / "state.json"


_STATE_INT_BOUNDS = {
    "every": (MIN_EVERY, 86400),
    "context_requested": (0, 1048576),
    "output": (1, 1048576),
    "local_port": (1, 65535),
    "remote_port": (1, 65535),
    "kv_kib": (0, 1048576),
    "kv_full_kib": (0, 1048576),
    "kv_sliding_kib": (0, 1048576),
    "kv_window": (0, 65536),
    "context_limit": (0, 1048576),
    "context": (0, 1048576),
    "tunnel_pid": (1, 2**31 - 1),
    "top_k": (0, 1000000),
}
_STATE_FLOAT_BOUNDS = {
    "download_gib": (0.0, 1_000_000.0),
    "model_size_gb": (0.0, 1_000_000.0),
    "size_gib": (0.0, 1_000_000.0),
    "projection_gib": (0.0, 1_000_000.0),
    "vram_gib": (0.0, 1_000_000.0),
    "remote_vram_mib": (0.0, 1_000_000_000.0),
    "session_started_at": (0.0, 4102444800.0),
    "temperature": (0.0, 5.0),
    "top_p": (0.0, 1.0),
    "min_p": (0.0, 1.0),
}
KV_CACHE_CHOICES = ("auto", "f16", "q8_0", "q4_0", "fp8")
_STATE_INT_KEYS = set(_STATE_INT_BOUNDS)
_STATE_FLOAT_KEYS = set(_STATE_FLOAT_BOUNDS)
_STATE_BOOL_KEYS = {
    "high_mem", "secure", "active", "vision", "configured", "tools_ok",
    "chat_ok", "tools_supported", "kv_known", "reasoning", "vision_ok",
    "cpu_offload", "drive", "configure", "secure_pending",
}
_STATE_STR_KEYS = {
    "session", "repo", "quant", "model_file", "mmproj_file", "alias",
    "provider", "display_name", "gpu", "max_wait", "tunnel_pref", "tunnel_mode",
    "llama_tag", "opencode_config", "api_key", "identity", "backend", "format",
    "architecture", "model_type", "resolved_model_id", "client", "updated_at", "gpu_name",
    "kv_cache",
    "driver", "credential", "gpu_grabbed", "tunnel_url", "reasoning_parser",
    "remote_instance_id", "remote_config_hash",
}
_STATE_STR_LIMITS = {
    "api_key": 512, "display_name": 300, "session": 128, "alias": 128,
    "provider": 128, "opencode_config": 4096, "tunnel_url": 2048,
    "identity": 4096, "model_file": 512, "mmproj_file": 512,
    "remote_instance_id": 256, "remote_config_hash": 256,
}
_STATE_KNOWN_KEYS = (set(_STATE_INT_KEYS) | set(_STATE_FLOAT_KEYS)
                     | _STATE_BOOL_KEYS | _STATE_STR_KEYS
                     | {"model_files", "model_sizes", "model_hashes",
                        "orphaned_credentials", "tunnel_identity",
                        "schema_version"})


def _state_int(value, default=None):
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _state_float(value, default=None):
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else default
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return default
        return number if math.isfinite(number) else default
    return default


def _state_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "si", "sí"):
            return True
        if lowered in ("false", "0", "no", ""):
            return False
    return None


def _state_string_list(value):
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, str) and item.strip()]
    return []


def _state_int_list(value):
    items = [] if value is None else (
        value.split(",") if isinstance(value, str)
        else list(value) if isinstance(value, (list, tuple)) else None)
    if items is None:
        return []
    result = []
    for item in items:
        number = _state_int(item)
        if number is None or number <= 0:
            return []
        result.append(number)
    return result


def _state_hash_list(value):
    items = [] if value is None else (
        value.split(",") if isinstance(value, str)
        else list(value) if isinstance(value, (list, tuple)) else None)
    if items is None:
        return []
    result = []
    for item in items:
        text = "" if item is None else str(item)
        if text and not re.fullmatch(r"[0-9a-fA-F]{64}", text):
            return []
        result.append(text.lower())
    return result


def _state_has_control(value):
    """True si hay caracteres de control C0, DEL o C1 (incluye ESC/ANSI)."""
    return any(ord(ch) < 32 or 0x7f <= ord(ch) < 0xa0 for ch in str(value or ""))


def _normalize_state(data):
    """Valida, normaliza y acota el estado para no romper con ediciones manuales."""
    if not isinstance(data, dict):
        return {}
    result = dict(data)
    for key in ("credential_error", "credential_missing"):
        result.pop(key, None)
    for key, (low, high) in _STATE_INT_BOUNDS.items():
        if key in result and result[key] is not None:
            number = _state_int(result[key])
            if number is None:
                result.pop(key, None)
            elif key == "tunnel_pid":
                if number <= 0 or number > high:
                    result.pop(key, None)
                else:
                    result[key] = number
            else:
                result[key] = max(low, min(high, number))
    for key, (low, high) in _STATE_FLOAT_BOUNDS.items():
        if key in result and result[key] is not None:
            number = _state_float(result[key])
            if number is None:
                result.pop(key, None)
            else:
                result[key] = max(low, min(high, number))
    for key in _STATE_BOOL_KEYS:
        if key in result and result[key] is not None:
            value = _state_bool(result[key])
            if value is None:
                result.pop(key, None)
            else:
                result[key] = value
    for key in _STATE_STR_KEYS:
        if key not in result:
            continue
        value = result[key]
        if not isinstance(value, str):
            result.pop(key, None)
            continue
        value = value.strip()
        limit = _STATE_STR_LIMITS.get(key, 1024)
        if len(value) > limit or _state_has_control(value):
            result.pop(key, None)
            continue
        if key == "api_key" and value and (
                len(value) > 512 or any(ch.isspace() or _state_has_control(ch) for ch in value)):
            result.pop(key, None)
            continue
        if key == "tunnel_url" and value and not _trusted_endpoint_url(value):
            result.pop(key, None)
            continue
        if key == "tunnel_mode" and value and value not in ("ssh", "cloudflared"):
            result.pop(key, None)
            continue
        if key == "tunnel_pref" and value and value not in ("auto", "ssh", "cloudflared"):
            result.pop(key, None)
            continue
        if key == "llama_tag" and value and value not in KNOWN_LLAMA_TAGS:
            result.pop(key, None)
            continue
        # No se fuerzan claves desconocidas: pueden venir de ediciones futuras.
        if key == "format" and value and value not in ("gguf", "safetensors"):
            result.pop(key, None)
            continue
        result[key] = value
    if "model_files" in result:
        files = []
        for item in _state_string_list(result["model_files"]):
            item = item.strip()
            if (item and len(item) <= 512 and not _state_has_control(item)):
                files.append(item)
        result["model_files"] = files
    if "model_sizes" in result:
        result["model_sizes"] = _state_int_list(result["model_sizes"])
    if "model_hashes" in result:
        result["model_hashes"] = _state_hash_list(result["model_hashes"])
    if "orphaned_credentials" in result:
        raw = result["orphaned_credentials"]
        items = raw if isinstance(raw, (list, tuple)) else []
        orphans = []
        for item in items:
            if not isinstance(item, str):
                continue
            item = item.strip()
            if (item and len(item) <= 128 and not _state_has_control(item)
                    and item not in orphans):
                orphans.append(item)
        if orphans:
            result["orphaned_credentials"] = orphans
        else:
            result.pop("orphaned_credentials", None)
    if "tunnel_identity" in result:
        raw = result["tunnel_identity"]
        identity = {}
        if isinstance(raw, dict):
            for key, value in raw.items():
                if (isinstance(key, str) and isinstance(value, str)
                        and len(key) <= 128 and len(value) <= 1024
                        and not _state_has_control(key)
                        and not _state_has_control(value)):
                    identity[key] = value
        if identity:
            result["tunnel_identity"] = identity
        else:
            result.pop("tunnel_identity", None)
    result["schema_version"] = STATE_SCHEMA_VERSION
    return result


def _quarantine_state(path, kind):
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    target = path.with_name(f"{path.name}.{kind}-{stamp}")
    counter = 1
    while target.exists():
        target = path.with_name(f"{path.name}.{kind}-{stamp}-{counter}")
        counter += 1
    try:
        os.replace(path, target)
        if os.name != "nt":
            try:
                fd = os.open(str(path.parent), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError:
                pass
        return target
    except OSError:
        return None


def _corrupt_state(path, reason="state.json corrupto"):
    target = _quarantine_state(path, "corrupt")
    if target is not None:
        _set_state_notice(f"{reason}; copia en cuarentena: {target}")
    else:
        _set_state_notice(f"{reason}; no se pudo mover a cuarentena")



_LOCK_STATE = threading.local()


def _thread_locks():
    depths = getattr(_LOCK_STATE, "depths", None)
    if depths is None:
        depths = {}
        _LOCK_STATE.depths = depths
    return depths


# Antiguedad de referencia historica: un lock con dueño vivo ya no se rompe
# por edad (un `up --max-wait 12h` legitimo conserva su lock).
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


def _lock_owner_start(raw):
    parts = str(raw or "").split(":")
    return parts[4] if len(parts) >= 5 and parts[4] else None


def _lock_is_stale(path):
    snapshot = _lock_snapshot(path)
    if snapshot is None:
        return False
    raw, pid, created = snapshot
    if pid is None:
        return bool(raw) or (created is not None and time.time() - created > 5)
    owner_start = _lock_owner_start(raw)
    if pid == os.getpid():
        if owner_start:
            current = _own_starttime_key()
            if current and current != owner_start:
                return True
        return False
    # Un dueño vivo nunca pierde el lock por antiguedad; solo un PID muerto
    # o reutilizado por otro proceso (starttime distinto).
    return not pid_alive(pid, owner_start)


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


def _unlink_lock_file(path):
    """Borra un lock insistiendo si Windows lo niega porque otro lo esta leyendo."""
    deadline = time.monotonic() + 5.0
    while True:
        try:
            path.unlink()
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def _release_lock_file(path, token):
    """Libera solo el token propio, aunque un breaker lo haya movido a un claim."""
    path = Path(path)
    try:
        if path.read_text(encoding="ascii", errors="ignore").strip() == token:
            _unlink_lock_file(path)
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
            _unlink_lock_file(path)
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
def file_lock(path, timeout=15.0):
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
    owner_start = _own_starttime_key()
    token = (f"{os.getpid()}:{threading.get_ident()}:{secrets.token_hex(8)}:"
             f"{time.time():.6f}:{owner_start}")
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
                raise ToolError(
                    "Otra operacion de colab-t3 (up/down/configure/reconnect) esta en curso; "
                    f"espera a que termine o revisa el bloqueo {path}.")
            time.sleep(0.05)
        except PermissionError:
            # Windows: el lock anterior esta pendiente de borrado.
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)
    depths[key] = 1
    try:
        yield
    finally:
        depths.pop(key, None)
        _release_lock_file(path, token)


def operation_lock(name="operation", timeout=2.0):
    return file_lock(state_dir() / f"{name}.lock", timeout=timeout)


def _keyring_delete(session):
    try:
        import keyring
    except Exception as exc:
        return False, "keyring no disponible: " + str(exc)
    try:
        keyring.delete_password(KEYRING_SERVICE, str(session))
        return True, None
    except Exception as exc:
        if "PasswordDeleteError" in exc.__class__.__name__:
            return True, None
        return False, str(exc)


def _cleanup_orphaned_credentials(state, announce=True):
    orphans = state.get("orphaned_credentials")
    if not isinstance(orphans, list) or not orphans:
        state.pop("orphaned_credentials", None)
        return False
    protected = set()
    for key in ("session", "credential"):
        value = state.get(key)
        if isinstance(value, str) and value:
            protected.add(value)
    remaining = []
    seen = set()
    for credential_id in orphans:
        if not isinstance(credential_id, str):
            continue
        credential_id = credential_id.strip()
        if not credential_id or credential_id in seen:
            continue
        seen.add(credential_id)
        # Solo se borra lo que se identifica con seguridad como huerfano: nunca
        # la sesion/credencial activa ni identificadores con formato inesperado.
        if (credential_id in protected
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", credential_id)):
            if announce:
                warn(f"Se omite la credencial huerfana '{credential_id}': no se puede "
                     "identificar con seguridad.")
            continue
        ok, err = _keyring_delete(credential_id)
        if not ok:
            remaining.append(credential_id)
            if announce:
                warn(f"No se pudo borrar la credencial huerfana '{credential_id}' del llavero: {err}")
    if remaining:
        state["orphaned_credentials"] = remaining
    else:
        state.pop("orphaned_credentials", None)
    return True

def _apply_stored_credential(data):
    """Resuelve la credencial del llavero conservando los avisos de seguridad de la parte 1."""
    credential = data.get("credential")
    if not credential:
        return data
    plain = data.get("api_key")
    if plain and not data.get("secure"):
        # La clave en claro es la vigente en modo no-secure; la entrada
        # antigua del llavero se ignora y se borra si se puede.
        ok, err = _keyring_delete(credential)
        if ok:
            data.pop("credential", None)
        else:
            data["credential_error"] = err
        return data
    try:
        import keyring
        secret = keyring.get_password(KEYRING_SERVICE, credential)
    except Exception as exc:
        data["api_key"] = None
        data["credential_error"] = str(exc) or "llavero bloqueado"
        return data
    if secret is None:
        data["api_key"] = None
        data["credential_missing"] = True
        data["credential_error"] = "La credencial ya no existe en el llavero."
    else:
        data["api_key"] = secret
    return data


def _load_state_locked(path, resolve_credentials):
    try:
        # utf-8-sig: un editor de Windows puede anadir BOM al retocarlo a mano.
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except UnicodeError:
        _corrupt_state(path, "state.json ilegible (codificacion no valida)")
        return {}
    except OSError as exc:
        _set_state_notice(f"No se pudo leer state.json; no se modifica: {exc}")
        return {}
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError):
        _corrupt_state(path)
        return {}
    if not isinstance(data, dict):
        _corrupt_state(path, "state.json no contiene un objeto JSON")
        return {}
    version = data.get("schema_version", 0)
    if type(version) is not int or version < 0:
        _corrupt_state(path, "state.json tiene schema_version no valido")
        return {}
    if version > STATE_SCHEMA_VERSION:
        # No se mueve ni se sobrescribe: un rollback a la version que lo
        # escribio debe seguir encontrandolo intacto.
        _set_state_notice(
            f"state.json pertenece a una version mas nueva (esquema {version} > "
            f"{STATE_SCHEMA_VERSION}); actualiza la aplicacion. No se modifica.")
        return {}
    data = _normalize_state(data)
    if not resolve_credentials:
        return data
    return _apply_stored_credential(data)


def load_state(resolve_credentials=True):
    path = state_path()
    if not path.parent.is_dir():
        return {}
    with file_lock(path.parent / "state.lock", timeout=15.0):
        return _load_state_locked(path, resolve_credentials)


def _replace_json(path, data, mode=None):
    # Resolve symlinks so dotfile links are preserved; a unique sibling keeps
    # replacement atomic even across CLI processes.
    path = Path(path)
    target = path.resolve(strict=False) if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                         delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            try:
                os.chmod(tmp, mode)
            except OSError:
                pass
        os.replace(tmp, target)
        tmp = None
        if mode is not None:
            try:
                os.chmod(target, mode)
            except OSError:
                pass
        if os.name != "nt":
            try:
                fd = os.open(str(target.parent), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError:
                pass
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def save_state(state, *, persist_secret=True):
    directory = state_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with file_lock(directory / "state.lock", timeout=15.0):
        path = state_path()
        if path.is_file():
            try:
                existing = json.loads(path.read_text(encoding="utf-8-sig"))
            except FileNotFoundError:
                existing = None
            except (UnicodeError, ValueError):
                existing = None
            except OSError as exc:
                raise ToolError(
                    f"No se pudo leer state.json; no se sobrescribe: {exc}") from exc
            if isinstance(existing, dict):
                version = existing.get("schema_version", 0)
                if type(version) is int and version > STATE_SCHEMA_VERSION:
                    raise ToolError(
                        "Hay un estado guardado por una version mas nueva de Colab Bridge "
                        "(esquema {0} > {1}); actualiza la aplicacion para no sobrescribirlo.".format(
                            version, STATE_SCHEMA_VERSION))
        disk = dict(state)
        disk["schema_version"] = STATE_SCHEMA_VERSION
        disk.pop("credential_error", None)
        disk.pop("credential_missing", None)
        if disk.get("secure") and disk.get("api_key"):
            secret = disk.pop("api_key")
            if persist_secret:
                try:
                    import keyring
                    keyring.set_password(KEYRING_SERVICE, disk["session"], secret)
                    disk["credential"] = disk["session"]
                except Exception as exc:
                    raise ToolError("Desbloquea el llavero del sistema o instala keyring.") from exc
        elif not disk.get("secure"):
            disk["secure"] = False
            stale = disk.pop("credential", None)
            if stale:
                ok, _err = _keyring_delete(stale)
                if not ok:
                    disk["credential"] = stale
        else:
            # Secure sin clave en memoria: conservar la referencia existente
            # (por ejemplo si el borrado del llavero fallo en `down`).
            pass
        _replace_json(path, disk, mode=0o600)


def check_keyring(session):
    """Comprueba el llavero antes de reservar una GPU si se usara --secure."""
    try:
        import keyring
        keyring.get_password("Colab Bridge", session)
    except Exception as exc:
        raise ToolError("Desbloquea el llavero del sistema o instala keyring.") from exc


def venv_dir():
    return state_dir() / "venv"


def venv_bin_dir():
    return venv_dir() / ("Scripts" if os.name == "nt" else "bin")


PORTABLE = (TOOL_DIR / "runtime" / "python.exe").is_file()


def colab_command(exe, *args):
    if PORTABLE:
        return [str(exe), "-m", "colab_cli.cli", *args]
    return [str(exe), *args]


def venv_python():
    if PORTABLE:
        return TOOL_DIR / "runtime" / "python.exe"
    return venv_bin_dir() / ("python.exe" if os.name == "nt" else "python")


def colab_exe():
    if PORTABLE:
        return venv_python()
    return venv_bin_dir() / ("colab.exe" if os.name == "nt" else "colab")


def colab_grab_script():
    return state_dir() / "colab-grab" / "colab-grab"


def default_opencode_config():
    explicit = os.environ.get("OPENCODE_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    config_dir = os.environ.get("OPENCODE_CONFIG_DIR")
    if config_dir:
        base = Path(config_dir).expanduser()
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        root = Path(xdg).expanduser() if xdg else Path.home() / ".config"
        base = root / "opencode"
    jsonc = base / "opencode.jsonc"
    plain = base / "opencode.json"
    if jsonc.exists() or not plain.exists():
        return jsonc
    return plain


# ---------------------------------------------------------------------------
# JSONC y configuracion de OpenCode
# ---------------------------------------------------------------------------

def strip_jsonc(text):
    """Quita comentarios // y /* */ y comas finales (respetando cadenas)."""
    no_comments = []
    i = 0
    n = len(text)
    in_string = False
    escaped = False
    while i < n:
        ch = text[i]
        if in_string:
            no_comments.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            no_comments.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] not in "\r\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] in "\r\n":
                    no_comments.append(text[i])
                i += 1
            i += 2
            continue
        no_comments.append(ch)
        i += 1
    clean = "".join(no_comments)
    # Comas finales antes de } o ] (de nuevo, sin tocar el interior de cadenas).
    out = []
    in_string = False
    escaped = False
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and clean[j] in " \t\r\n":
                j += 1
            if j < n and clean[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def load_opencode_doc(path):
    path = Path(path)
    if not path.exists():
        return {"$schema": "https://opencode.ai/config.json"}
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ToolError(f"No se pudo leer {path}: {exc}") from exc
    if not raw.strip():
        return {"$schema": "https://opencode.ai/config.json"}
    try:
        data = json.loads(raw)
    except ValueError:
        try:
            data = json.loads(strip_jsonc(raw))
        except ValueError as exc:
            raise ToolError(
                f"No se pudo interpretar {path} como JSON/JSONC: {exc}. "
                "Revisa la configuracion de OpenCode a mano."
            ) from exc
    if not isinstance(data, dict):
        raise ToolError(f"La raiz de {path} debe ser un objeto JSON.")
    return data


def _has_api_key_secret(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if (isinstance(key, str) and key.lower() in ("apikey", "api_key")
                    and isinstance(item, str) and item):
                return True
            if _has_api_key_secret(item):
                return True
    elif isinstance(value, list):
        return any(_has_api_key_secret(item) for item in value)
    return False


def _redact_api_keys(value):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if (isinstance(key, str) and key.lower() in ("apikey", "api_key")
                    and isinstance(item, str) and item):
                result[key] = "[redacted]"
            else:
                result[key] = _redact_api_keys(item)
        return result
    if isinstance(value, list):
        return [_redact_api_keys(item) for item in value]
    return value


def _sanitize_existing_backup(backup_path):
    """Redacta/elimina un .bak antiguo que pueda conservar una apiKey en claro."""
    backup_path = Path(backup_path)
    try:
        info = os.lstat(backup_path)
    except OSError:
        return
    if stat.S_ISLNK(info.st_mode):
        # Nunca seguir enlaces: se retira el enlace del backup, no su destino.
        try:
            backup_path.unlink(missing_ok=True)
        except OSError:
            pass
        return
    if not stat.S_ISREG(info.st_mode):
        return
    try:
        raw = backup_path.read_text(encoding="utf-8-sig")
    except OSError:
        return
    except UnicodeError:
        raw = ""  # p. ej. UTF-16: no verificable, se elimina mas abajo.
    doc = None
    try:
        doc = json.loads(raw)
    except ValueError:
        try:
            doc = json.loads(strip_jsonc(raw))
        except ValueError:
            doc = None
    if isinstance(doc, dict):
        if _has_api_key_secret(doc):
            clean = json.dumps(_redact_api_keys(doc), indent=2,
                               ensure_ascii=False) + "\n"
            try:
                _atomic_write_bytes(backup_path, clean.encode("utf-8"), mode=0o600)
            except OSError:
                pass
        else:
            _ensure_private_file(backup_path, 0o600)
    else:
        # No se puede verificar que no tenga una clave antigua: se elimina.
        try:
            backup_path.unlink(missing_ok=True)
        except OSError:
            pass


def update_opencode_provider(path, provider_id, entry=None, backup_enabled=True):
    """Anade/actualiza (entry != None) o elimina (entry is None) un proveedor.

    Devuelve (cambiado, ruta_backup|None). Conserva el resto del archivo, pero
    reescribe el JSON sin comentarios (hace copia de seguridad antes; si la
    configuracion anterior tenia claves apiKey, la copia las redacta para no
    conservar la clave vieja durante la sesion).
    """
    path = Path(path).expanduser()
    backup_path = path.with_name(path.name + ".colab-t3.bak")
    with file_lock(path.with_name(path.name + ".lock"), timeout=15.0):
        doc = load_opencode_doc(path)
        original = json.loads(json.dumps(doc))
        providers = doc.get("providers")
        if providers is None:
            providers = {}
            doc["providers"] = providers
        if not isinstance(providers, dict):
            raise ToolError(f"'providers' en {path} no es un objeto JSON.")
        doc.setdefault("$schema", "https://opencode.ai/config.json")

        if entry is None:
            if provider_id not in providers:
                if not backup_enabled:
                    try:
                        backup_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                else:
                    _sanitize_existing_backup(backup_path)
                return False, None
            del providers[provider_id]
        else:
            if providers.get(provider_id) == entry:
                if backup_enabled:
                    _sanitize_existing_backup(backup_path)
                return False, None
            providers[provider_id] = entry

        backup = None
        if path.exists() and backup_enabled:
            backup = backup_path
            try:
                if _has_api_key_secret(original):
                    clean = json.dumps(_redact_api_keys(original), indent=2,
                                       ensure_ascii=False) + "\n"
                    _atomic_write_bytes(backup, clean.encode("utf-8"), mode=0o600)
                else:
                    shutil.copy2(str(path), str(backup))
                try:
                    os.chmod(backup, 0o600)
                except OSError:
                    pass
            except OSError as exc:
                raise ToolError(f"No se pudo respaldar {path}: {exc}") from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        _replace_json(path, doc, mode=0o600)
        if not backup_enabled:
            try:
                backup_path.unlink(missing_ok=True)
            except OSError:
                pass
        return True, backup


def remove_opencode_backup(path):
    path = Path(path).expanduser()
    backup = path.with_name(path.name + ".colab-t3.bak")
    try:
        backup.unlink(missing_ok=True)
    except OSError:
        pass


def build_provider_entry(*, base_url, api_key, model_key, served_model_id, display_name,
                         context, output, has_vision, has_reasoning=False, sampling=None,
                         tools=True):
    capabilities = {
        "tools": bool(tools),
        "input": ["text", "image"] if has_vision else ["text"],
        "output": ["text"],
    }
    if has_reasoning:
        # Esquema vigente de OpenCode: capabilities.reasoning es un objeto.
        capabilities["reasoning"] = {"supported": True}
    model = {
        "modelID": served_model_id,
        "name": display_name,
        "capabilities": capabilities,
        "limit": {
            "context": int(context),
            "output": int(output),
        },
    }
    body = {}
    for key in ("temperature", "top_p", "top_k", "min_p"):
        value = (sampling or {}).get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if key == "temperature" and value < 0:
                continue
            if key in ("top_p", "min_p") and not 0 <= value <= 1:
                continue
            if key == "top_k" and value < 0:
                continue
            body[key] = int(value) if key == "top_k" else float(value)
    if body:
        # Campos del cuerpo de la peticion (esquema Config.ModelEncoded.body).
        model["body"] = body
    entry = {
        "name": "Google Colab (Colab Bridge)",
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": {
            "baseURL": base_url,
            "apiKey": api_key,
        },
        "models": {
            model_key: model,
        },
    }
    return entry


def verify_opencode_model(provider_id, model_key):
    """Devuelve True/False/None (None = OpenCode no esta instalado).

    Prueba primero con `--standalone` (servidor privado que lee la config tal
    cual esta en disco) y luego con el servicio en segundo plano, que puede
    tardar un instante en recargar. Tambien recarga el servicio si se puede.
    """
    exe = shutil.which("opencode")
    if not exe:
        return None
    env = colab_env()
    # OPENCODE_CONFIG_CONTENT (si existe) tiene prioridad sobre el archivo y
    # podria ocultar la configuracion que acabamos de escribir.
    env.pop("OPENCODE_CONFIG_CONTENT", None)
    expected = f"{provider_id}/{model_key}"
    for extra in (["--standalone", "models"], ["models"]):
        try:
            res = run_capture([exe] + extra, timeout=45, env=env)
        except Exception:
            continue
        lines = [ANSI_RE.sub("", ln).strip() for ln in (res.stdout or "").splitlines()]
        if expected in lines:
            return True
    return False


def reload_opencode_service():
    """Best-effort: pide al servicio de fondo de OpenCode que recargue la config."""
    exe = shutil.which("opencode")
    if not exe:
        return
    env = colab_env()
    env.pop("OPENCODE_CONFIG_CONTENT", None)
    try:
        run_capture([exe, "reload"], timeout=20, env=env)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# HTTP (endpoint local o publico)
# ---------------------------------------------------------------------------

def _http_url(url):
    try:
        parts = urllib.parse.urlsplit(str(url))
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname)


def _trusted_endpoint_url(url):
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


def _is_trycloudflare_url(url):
    try:
        parts = urllib.parse.urlsplit(str(url))
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return (parts.scheme == "https" and not parts.username and not parts.password
            and bool(re.fullmatch(r"[a-z0-9-]+\.trycloudflare\.com", host)))


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _trusted_endpoint_url(newurl):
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


def _read_http_body(resp, deadline):
    chunks = []
    total = 0
    # read1 vuelve tras cada recepcion; read(n) esperaria a juntar n bytes y un
    # servidor que gotea renovaria el timeout del socket sin fin.
    read = getattr(resp, "read1", None) or resp.read
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("tiempo total agotado")
        try:
            sock = resp.fp.raw._sock
            sock.settimeout(max(0.001, remaining))
        except Exception:
            pass
        try:
            chunk = read(65536)
        except Exception as exc:
            if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
                raise TimeoutError("tiempo total agotado") from None
            raise
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_HTTP_RESPONSE:
            raise ValueError("respuesta HTTP demasiado grande")
        chunks.append(chunk)
    # read1 no avisa de un cuerpo cortado antes de Content-Length; read si.
    missing = getattr(resp, "length", None)
    if isinstance(missing, int) and missing > 0:
        raise http.client.IncompleteRead(b"".join(chunks), missing)
    return b"".join(chunks).decode("utf-8", "replace")


def http_json(url, api_key=None, timeout=6, method="GET", payload=None):
    """Devuelve (status|None, data|None, raw_text)."""
    if api_key and not _trusted_endpoint_url(url):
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
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    timeout_value = max(0.05, float(timeout))
    deadline = time.monotonic() + timeout_value
    try:
        with _open_with_deadline(opener, req, deadline, timeout_value) as resp:
            if time.monotonic() > deadline:
                raise TimeoutError("tiempo total agotado")
            raw = _read_http_body(resp, deadline)
            try:
                body = json.loads(raw) if raw.strip() else None
            except ValueError:
                body = None
            return resp.status, body, raw
    except urllib.error.HTTPError as exc:
        if time.monotonic() > deadline:
            return None, None, "tiempo total agotado"
        try:
            raw = _read_http_body(exc, deadline)
        except Exception as body_exc:
            if isinstance(body_exc, TimeoutError) or time.monotonic() >= deadline:
                return None, None, "tiempo total agotado"
            raw = ""
        try:
            body = json.loads(raw) if raw.strip() else None
        except ValueError:
            body = None
        return exc.code, body, raw
    except Exception as exc:  # URLError, timeout, conexion rechazada...
        if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
            return None, None, "tiempo total agotado"
        return None, None, str(exc)


def base_url_from_port(port):
    return f"http://127.0.0.1:{int(port)}/v1"


def _root_from_v1(base_url):
    url = base_url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def _endpoint_auth_status(base_url, timeout=5):
    """Comprueba que /v1/models rechace peticiones sin clave y con clave falsa."""
    base = base_url.rstrip("/")
    fake_key = "colab-t3-invalid-" + secrets.token_hex(12)
    unauth_status, _ubody, _uraw = http_json(base + "/models", None, timeout=timeout)
    bad_key_status, _bbody, _braw = http_json(base + "/models", fake_key, timeout=timeout)
    enforced = unauth_status in (401, 403) and bad_key_status in (401, 403)
    return enforced, unauth_status, bad_key_status


def check_endpoint(base_url, api_key, model_id=None, timeout=6):
    """Comprueba /health, /v1/models con clave, presencia del modelo y auth obligatoria."""
    base = base_url.rstrip("/")
    if not _trusted_endpoint_url(base):
        return {
            "ok": False,
            "health_status": None,
            "models_status": None,
            "auth_required": False,
            "unauth_status": None,
            "bad_key_status": None,
            "models": [],
            "detail": "URL de endpoint no permitida.",
        }
    root = _root_from_v1(base)
    health_status, _hbody, _hraw = http_json(root + "/health", timeout=min(timeout, 5))
    models_status, mbody, mraw = http_json(base + "/models", api_key, timeout=timeout)
    ids = []
    if models_status == 200 and isinstance(mbody, dict):
        for item in mbody.get("data") or []:
            if isinstance(item, dict) and item.get("id"):
                ids.append(str(item["id"]))
    models_ok = models_status == 200 and bool(ids) and (model_id is None or model_id in ids)
    auth_required = False
    unauth_status = bad_key_status = None
    if models_ok:
        auth_required, unauth_status, bad_key_status = _endpoint_auth_status(
            base, timeout=min(timeout, 5))
    detail = _tail(mraw, 3)
    if models_ok and not auth_required:
        detail = (
            "El motor no exige la API key en /v1/models "
            f"(sin clave={unauth_status}, clave falsa={bad_key_status})."
        )
    return {
        "ok": health_status == 200 and models_ok and auth_required,
        "health_status": health_status,
        "models_status": models_status,
        "auth_required": auth_required,
        "unauth_status": unauth_status,
        "bad_key_status": bad_key_status,
        "models": ids,
        "detail": detail,
    }


def wait_endpoint(base_url, api_key, model_id, timeout=45, interval=2.0):
    deadline = time.monotonic() + timeout
    last = None
    while True:
        last = check_endpoint(base_url, api_key, model_id, timeout=5)
        if last["ok"]:
            return last
        if time.monotonic() >= deadline:
            return last
        time.sleep(interval)


def report_speed(body):
    timings = body.get("timings") or {}
    speed = timings.get("predicted_per_second")
    if (timings.get("predicted_n") or 0) > 1 and isinstance(speed, (int, float)) and 0.05 <= speed < 1e6:
        emit(f"SPEED={speed:.1f}")


def _message_text(message):
    """Texto de un mensaje OpenAI: cadena o lista de partes de contenido."""
    if not isinstance(message, dict):
        return ""
    value = message.get("content")
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list):
        parts = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text") if isinstance(part.get("text"), str) else part.get("content")
                if isinstance(text, str):
                    parts.append(text)
        joined = "".join(parts).strip()
        if joined:
            return joined
    return ""


def _make_vision_png_b64():
    """PNG 64x64 rojo solido (sin dependencias externas)."""
    width = height = 64
    raw = (b"\x00" + b"\xff\x00\x00" * width) * height

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw))
           + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


_VISION_TEST_PNG_B64 = _make_vision_png_b64()


def _smoke_sampling(backend):
    if backend == "vllm-mistral-fork":
        # El default de reasoning es ambiguo en la doc oficial: explicito.
        return {"reasoning_effort": "low", "temperature": 1.0,
                "top_p": 1.0, "min_p": 0.005}
    return {"temperature": 0}


def _smoke_messages():
    return [{"role": "user", "content": "Responde solo con: OK"}]


def smoke_stream(base_url, api_key, model_id, timeout=600, backend="llamacpp"):
    """Valida una respuesta SSE real (stream=true) con content en deltas."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_id,
        "messages": _smoke_messages(),
        "max_tokens": 256,
        "stream": True,
    }
    payload.update(_smoke_sampling(backend))
    status, _body, raw = http_json(url, api_key, timeout=timeout, method="POST", payload=payload)
    if status != 200:
        return False, f"HTTP {status} (stream): {_tail(raw, 6)[:400]}"
    content_parts = []
    events = 0
    done = False
    for line in str(raw or "").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        if not isinstance(chunk, dict):
            continue
        events += 1
        choices = chunk.get("choices") or []
        if choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta") or {}
            value = delta.get("content")
            if isinstance(value, str):
                content_parts.append(value)
    if not events:
        return False, "stream sin eventos SSE validos"
    if not done:
        return False, "stream sin marca [DONE]"
    text = "".join(content_parts).strip()
    if not text:
        return False, "stream sin content"
    return True, "stream OK"


def smoke_vision(base_url, api_key, model_id, timeout=600, backend="llamacpp"):
    """Valida que el modelo declarado con vision acepte una imagen minima."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_id,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is the main color of this square? Reply with one English color word."},
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + _VISION_TEST_PNG_B64}},
            ],
        }],
        "max_tokens": 64,
        "stream": False,
    }
    payload.update(_smoke_sampling(backend))
    status, body, raw = http_json(url, api_key, timeout=timeout, method="POST", payload=payload)
    if status != 200 or not isinstance(body, dict):
        return False, f"HTTP {status} (vision): {_tail(raw, 6)[:400]}"
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return False, "vision: respuesta sin 'choices'"
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return False, "vision: respuesta sin content"
    text = content.strip().lower()
    red_words = frozenset({
        "red", "reddish", "rojo", "roja", "rojos", "rojas",
        "vermello", "vermella", "crimson", "scarlet", "ruby", "carmine",
    })
    other_colors = frozenset({
        "blue", "green", "yellow", "orange", "purple", "pink", "brown",
        "grey", "gray", "black", "white", "cyan", "magenta", "violet",
        "turquoise", "gold", "golden", "silver", "beige", "navy", "maroon",
        "azul", "verde", "amarillo", "amarilla", "naranja", "morado", "morada",
        "violeta", "rosa", "rosado", "rosada", "marrón", "marron", "gris",
        "negro", "negra", "blanco", "blanca", "celeste", "dorado", "plateado",
    })
    all_colors = red_words | other_colors
    # Rechaza respuestas que admiten que no ven la imagen o que adivinan.
    if re.search(
            r"\b(?:cannot|can['’]?t|unable|no puedo|no veo|not sure|unsure|"
            r"no estoy seguro|might be|may be|maybe|perhaps|possibly|"
            r"probablemente|quizas|quizás|tal vez|puede que|creo que|i think)\b",
            text):
        return False, f"vision: la respuesta no es una observacion directa ({content.strip()[:80]!r})"
    negated_before = re.compile(
        r"(?:^|[^a-záéíóúüñ])(?:not|no|nunca|never|non|isn['’]?t|aren['’]?t|"
        r"doesn['’]?t|don['’]?t|cannot|can['’]?t)\s+(?:\w+\s+){0,3}$")
    first_color = ""
    first_negated = ""
    for match in re.finditer(r"[a-záéíóúüñ]+", text):
        word = match.group(0)
        if word not in all_colors:
            continue
        if negated_before.search(text[:match.start()]):
            if word in red_words and not first_negated:
                first_negated = word
            continue
        first_color = word
        break
    if first_color not in red_words:
        if first_negated:
            return False, f"vision: la respuesta niega el color rojo ({content.strip()[:80]!r})"
        return False, f"vision: la respuesta no identifica el color rojo ({content.strip()[:80]!r})"
    return True, "vision OK"


def smoke_chat(base_url, api_key, model_id, timeout=600, backend="llamacpp",
               has_vision=False, vision_report=None):
    """Peticion minima (no-stream + SSE + vision si se declara) para validar la inferencia.

    Si el modelo declara vision pero la prueba de imagen falla, se avisa y se
    continua con el smoke de texto: un fallo de vision degrada la sesion a
    texto en vez de tumbar `up`. El resultado de vision se puede consultar en
    `vision_report` (dict opcional con ok/detail).

    El timeout es amplio a proposito: la primera inferencia de una VM nueva
    puede tardar minutos mientras CUDA compila PTX para la GPU (JIT); despues
    queda en cache y las siguientes respuestas son rapidas.
    """
    started = time.time()
    deadline = time.monotonic() + max(1.0, float(timeout))

    def remaining():
        return max(1.0, deadline - time.monotonic())

    vision_ok = None
    vision_detail = ""
    if has_vision:
        vision_budget = min(VISION_SMOKE_TIMEOUT, max(1.0, remaining() * 0.5))
        vision_ok, vision_detail = smoke_vision(
            base_url, api_key, model_id, timeout=vision_budget, backend=backend)
        if isinstance(vision_report, dict):
            vision_report["ok"] = bool(vision_ok)
            vision_report["detail"] = vision_detail
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_id,
        "messages": _smoke_messages(),
        "max_tokens": 256,
        "stream": False,
    }
    payload.update(_smoke_sampling(backend))
    status, body, raw = http_json(url, api_key, timeout=remaining(), method="POST", payload=payload)
    if status != 200 or not isinstance(body, dict):
        return False, f"HTTP {status}: {_tail(raw, 6)[:600]}"
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return False, "respuesta sin 'choices': " + _tail(raw, 3)[:300]
    message = choices[0].get("message") or {}
    text = _message_text(message)
    if not text:
        return False, "respuesta de chat sin content"
    # http_json devuelve raw siempre que haya respuesta real; si un cliente/mock
    # entrega solo el cuerpo ya parseado no se puede inspeccionar el SSE.
    if isinstance(raw, str) and raw.strip():
        stream_ok, stream_detail = smoke_stream(
            base_url, api_key, model_id, timeout=remaining(), backend=backend)
        if not stream_ok:
            return False, stream_detail
    report_speed(body)
    elapsed = time.time() - started
    sample = text.replace("\n", " ")[:90]
    detail = f"{elapsed:.1f}s" + (f"; respuesta: {sample!r}" if sample else "")
    if has_vision and not vision_ok:
        detail += (f"; aviso: vision no disponible ({str(vision_detail)[:200]}); "
                   "se continua en modo texto")
    return True, detail


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", int(port))) == 0


# ---------------------------------------------------------------------------
# Prerrequisitos locales
# ---------------------------------------------------------------------------

def _python312():
    if sys.version_info >= (3, 12):
        return sys.executable
    candidates = [["py", "-3.12"], ["python3.12"], ["python3"], ["/usr/bin/python3.12"]]
    for cand in candidates:
        if not shutil.which(cand[0]) and not os.path.isabs(cand[0]):
            continue
        try:
            res = run_capture(cand + ["-c", "import sys; print(sys.executable); print(sys.version_info >= (3, 12))"], timeout=15)
        except Exception:
            continue
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        if res.returncode == 0 and lines and lines[-1] == "True":
            return lines[-2]
    raise ToolError(
        "google-colab-cli necesita Python 3.12 o superior. "
        "Instala Python 3.12 y vuelve a ejecutar la herramienta."
    )


def colab_env(keep_hf_token=False):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if not keep_hf_token:
        # Solo el orquestador que lanza la VM necesita leer el token para
        # pasarlo en memoria; pip/colab/git no deben heredarlo.
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.pop(key, None)
    return env


def ensure_colab_cli():
    """Instala google-colab-cli en ~/.colab-t3/venv si hace falta."""
    exe = colab_exe()
    if exe.exists():
        try:
            res = run_capture(colab_command(exe, "version"), timeout=30, env=colab_env())
            if res.returncode == 0:
                return exe
        except Exception:
            pass
        warn("El CLI de Colab parecia roto; se reinstalara en el entorno aislado.")
    if PORTABLE:
        raise ToolError("El cliente integrado de Colab no responde. Vuelve a extraer el ZIP completo.")
    base_python = _python312()
    vdir = venv_dir()
    if not venv_python().exists():
        step(f"Creando entorno Python aislado en {vdir} ...")
        res = run_capture([base_python, "-m", "venv", str(vdir)], timeout=300)
        if res.returncode != 0:
            raise ToolError(
                "No se pudo crear el entorno con `python -m venv`:\n" + _tail(res.stdout, 8)
            )
    step("Instalando google-colab-cli (CLI oficial de Colab) en el entorno aislado...")
    res = run_capture(
        [str(venv_python()), "-m", "pip", "install", "--disable-pip-version-check", "-q", COLAB_CLI_SPEC],
        timeout=600,
        env=colab_env(),
    )
    if res.returncode != 0 or not exe.exists():
        raise ToolError(
            "No se pudo instalar google-colab-cli:\n" + _tail(res.stdout, 10)
        )
    ok(f"CLI de Colab listo: {exe}")
    return exe


def find_bash():
    override = os.environ.get("COLAB_T3_BASH")
    if override and Path(override).exists():
        return override
    if os.name != "nt":
        return shutil.which("bash") or ("/bin/bash" if Path("/bin/bash").exists() else None)
    candidates = []
    for var, rel in (
        ("ProgramFiles", r"Git\bin\bash.exe"),
        ("ProgramFiles(x86)", r"Git\bin\bash.exe"),
        ("LOCALAPPDATA", r"Programs\Git\bin\bash.exe"),
    ):
        base = os.environ.get(var)
        if base:
            candidates.append(Path(base) / rel)
    git = shutil.which("git")
    if git:
        gp = Path(git).resolve()
        candidates += [
            gp.parent.parent / "bin" / "bash.exe",
            gp.parent.parent / "usr" / "bin" / "bash.exe",
            gp.parent.parent.parent / "bin" / "bash.exe",
        ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    fallback = shutil.which("bash")
    if fallback and "windowsapps" not in fallback.lower():
        return fallback
    return None


def _normalize_lf(path):
    try:
        data = Path(path).read_bytes()
        fixed = data.replace(b"\r\n", b"\n")
        if fixed != data:
            Path(path).write_bytes(fixed)
    except OSError:
        pass


def _ssh_keygen():
    exe = shutil.which("ssh-keygen")
    if exe:
        return exe
    if os.name == "nt":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH" / "ssh-keygen.exe"
        if cand.exists():
            return str(cand)
    return None


def _ssh_exe():
    exe = shutil.which("ssh")
    if exe:
        return exe
    if os.name == "nt":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH" / "ssh.exe"
        if cand.exists():
            return str(cand)
    return None


def _ssh_key_pub_ok(key):
    pub = Path(str(key) + ".pub")
    try:
        return pub.is_file() and pub.stat().st_size > 0
    except OSError:
        return False


def _ssh_key_unencrypted(key):
    keygen = _ssh_keygen()
    if not keygen:
        return False
    try:
        res = run_capture([keygen, "-y", "-P", "", "-f", str(key)], timeout=15)
    except Exception:
        return False
    return res.returncode == 0


def _ssh_key_acl_ok(key):
    if os.name != "nt":
        return True
    try:
        res = run_capture(["icacls", str(key)], timeout=15)
    except Exception:
        return False
    if res.returncode != 0:
        return False
    # icacls repite la ruta: una carpeta "metodos" no es el grupo "Todos".
    text = (res.stdout or "").lower().replace(str(key).lower(), "")
    broad = ("everyone", "todos", "builtin\\users", "usuarios",
             "authenticated users", "usuarios autenticados",
             "s-1-1-0", "s-1-5-11", "s-1-5-32-545")
    return not any(item in text for item in broad)


def validate_ssh_identity(key):
    key = Path(key).expanduser()
    if not key.is_file():
        raise ToolError(f"No existe la clave SSH indicada: {key}")
    if not _ssh_key_pub_ok(key):
        raise ToolError(f"Falta la clave publica asociada: {key}.pub")
    if not _ssh_key_unencrypted(key):
        raise ToolError(
            f"La clave SSH {key} tiene passphrase o no es valida para el tunel no interactivo. "
            "Genera una clave sin passphrase o usa --identity con otra clave.")
    if not _ssh_key_acl_ok(key):
        raise ToolError(
            f"Los permisos de {key} son demasiado amplios. Restringe la ACL solo a tu usuario.")
    return key


def ensure_ssh_identity(explicit=None):
    """Devuelve una clave SSH valida para `colab ssh --proxy-mode`; la crea si falta."""
    if explicit:
        key = Path(explicit).expanduser()
        if key.exists():
            return validate_ssh_identity(key)
        warn(f"La clave SSH indicada no existe: {key}; se busca la clave por defecto.")
    ssh_dir = Path.home() / ".ssh"
    for name in ("id_ed25519", "id_ecdsa"):
        key = ssh_dir / name
        if key.exists():
            return validate_ssh_identity(key)
    keygen = _ssh_keygen()
    if not keygen:
        raise ToolError(
            "No se encontro ssh-keygen (OpenSSH). Instala el cliente OpenSSH o indica --identity."
        )
    ssh_dir.mkdir(parents=True, exist_ok=True)
    key = ssh_dir / "id_ed25519"
    step("Generando clave SSH ed25519 para el tunel de Colab (sin passphrase)...")
    res = run_capture([keygen, "-t", "ed25519", "-f", str(key), "-N", "", "-C", "colab-t3"], timeout=60)
    if res.returncode != 0 or not key.exists():
        raise ToolError("No se pudo generar la clave SSH:\n" + _tail(res.stdout, 8))
    try:
        if os.name != "nt":
            os.chmod(key, 0o600)
    except OSError:
        pass
    ok(f"Clave SSH creada: {key}")
    return validate_ssh_identity(key)


# ---------------------------------------------------------------------------
# Colab CLI: sesiones, colab-grab, ejecucion remota
# ---------------------------------------------------------------------------

def get_sessions_with_output(colab, echo=True, timeout=None):
    """Lista sesiones activas y devuelve tambien la salida cruda de `colab sessions`."""
    budget = (SESSION_TIMEOUT if timeout is None
              else min(SESSION_TIMEOUT, max(0.05, float(timeout))))
    rc, out = run_stream(colab_command(colab, "sessions"), env=colab_env(), echo=echo,
                         timeout=budget)
    if rc != 0:
        raise ToolError(
            "No se pudo consultar Colab (`colab sessions`). "
            "Comprueba tu conexion/inicio de sesion y reintenta.\n" + _tail(out, 6)
        )
    return parse_sessions(out), out


def get_sessions(colab, echo=True, timeout=None):
    """Lista sesiones activas. Si no hay sesion OAuth, `colab` pide el codigo."""
    return get_sessions_with_output(colab, echo=echo, timeout=timeout)[0]


def sessions_confirm_empty(output):
    """True solo si la salida trae el aviso explicito de que no hay sesiones."""
    for line in ANSI_RE.sub("", str(output or "")).splitlines():
        if NO_SESSIONS_RE.match(line.strip()):
            return True
    return False


def parse_sessions(output):
    """Extrae {nombre: {hardware, shape, variant, status}} de `colab sessions`."""
    sessions = {}
    for line in (output or "").splitlines():
        clean = ANSI_RE.sub("", line).strip()
        match = SESSION_RE.match(clean)
        if match:
            sessions[match.group("name")] = {
                "hardware": match.group("hardware").strip(),
                "shape": match.group("shape").strip(),
                "variant": match.group("variant").strip(),
                "status": (match.group("status") or "").strip(),
            }
    return sessions


def parse_gpus(value):
    raw = str(value or "").strip()
    if raw.upper() in GPU_ALIASES:
        return GPU_ALIASES[raw.upper()]
    parts = [p.strip().upper() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ToolError("--gpu no puede estar vacio.")
    bad = [p for p in parts if p not in VALID_GPUS]
    if bad:
        raise ToolError(
            f"GPU no valida: {', '.join(bad)}. Valores: {', '.join(VALID_GPUS)}."
        )
    return ",".join(dict.fromkeys(parts))


def expand_gpu_fallback(gpus):
    """Añade GPUs de respaldo ordenadas tras la seleccion inicial, sin duplicados."""
    base = parse_gpus(gpus).split(",")
    ordered = list(base)
    for gpu in base:
        for alt in GPU_FALLBACK_ORDER.get(gpu, ()):
            if alt not in ordered:
                ordered.append(alt)
    return ",".join(ordered)


# El CLI no imprime "HTTP 429" al reservar: deja escapar una excepcion que acaba
# en "Too Many Requests", a veces partida en varias lineas.
RATE_LIMIT_RE = re.compile(
    r"\bHTTP\s*429\b|\b429\s+Client\s+Error\b|\btoo\s+many\s+(?:429|requests)\b", re.I)


# Adapted from GodGMN/colab-grab (MIT, (c) 2026 Sergio) -- see licenses/colab-grab.txt
def _gpu_failure_kind(out):
    """Clasifica el fallo de `colab new --gpu`: cuota, auth, limite, ritmo, capacidad u otro."""
    text = ANSI_RE.sub("", str(out or ""))
    low = text.lower()
    if re.search(r"\bHTTP\s*40[13]\b", text) or "invalid_grant" in low:
        return "auth"
    if "Backend rejected accelerator" in text or re.search(r"\bHTTP\s*400\b", text):
        return "quota"
    if re.search(r"\bHTTP\s*412\b", text):
        return "limit"
    if RATE_LIMIT_RE.search(text):
        return "rate"
    if "too many" in low or "precondition failed" in low:
        return "limit"
    if re.search(r"\bHTTP\s*50[234]\b", text) or any(marker in text for marker in (
            "ReadTimeout", "ConnectTimeout", "timed out", "Timeout", "ConnectionError",
            "Connection refused", "Connection aborted", "ConnectionReset",
            "RemoteDisconnected", "Max retries exceeded", "Temporary failure",
            "NameResolutionError", "SSLError", "Tiempo de espera agotado")):
        return "capacity"
    return "other"


# Adapted from GodGMN/colab-grab (MIT, (c) 2026 Sergio) -- see licenses/colab-grab.txt
def _gpu_failure_ambiguous(out):
    """Timeout o corte de conexion: `colab new` pudo crear la sesion igualmente."""
    text = ANSI_RE.sub("", str(out or ""))
    return any(marker in text for marker in (
        "ReadTimeout", "ConnectTimeout", "timed out", "Timeout", "ConnectionError",
        "Connection refused", "Connection aborted", "ConnectionReset",
        "RemoteDisconnected", "Max retries exceeded", "Temporary failure",
        "NameResolutionError", "SSLError", "Tiempo de espera agotado"))


def _gpu_failure_detail(out, *, local_timeout=False, used_high_mem=False):
    """Resume el motivo real del fallo de `colab new` (codigo HTTP, timeout, --high-mem)."""
    text = ANSI_RE.sub("", str(out or ""))
    match = re.search(r"\bHTTP\s*(\d{3})\b", text)
    if match:
        reason = f"HTTP {match.group(1)}"
    elif not local_timeout and RATE_LIMIT_RE.search(text):
        reason = "HTTP 429"
    elif local_timeout or any(m in text for m in ("ReadTimeout", "ConnectTimeout", "timed out", "Timeout", "Tiempo de espera agotado")):
        reason = "timeout"
    elif "Backend rejected accelerator" in text:
        reason = "HTTP 400"
    elif "too many" in text.lower() or "precondition failed" in text.lower():
        reason = "HTTP 412"
    else:
        reason = "error"
    if used_high_mem:
        return f"{reason}, --high-mem"
    return reason


def _grab_pause(deadline):
    """Espacia dos `colab new` seguidos; False (sin esperar) si la pausa no cabe en el plazo."""
    if deadline - time.monotonic() <= GRAB_REQUEST_SPACING:
        return False
    time.sleep(GRAB_REQUEST_SPACING)
    return True


# Adapted from GodGMN/colab-grab (MIT, (c) 2026 Sergio) -- see licenses/colab-grab.txt
def portable_grab(session, gpus, every, max_wait, high_mem):
    """Reserva integrada (adaptacion de GodGMN/colab-grab; ver THIRD_PARTY.md)."""
    unit = {"h": 3600, "m": 60, "s": 1}.get(max_wait[-1], 1)
    now = time.monotonic()
    deadline = now + int(max_wait.rstrip("hms")) * unit
    candidates = gpus.split(",")
    # GPUs en las que --high-mem fue rechazado con HTTP 400 (no repetir shape=hm).
    high_mem_disabled = set()
    # GPUs cuyo reintento estandar ya se gasto en esta busqueda.
    standard_tried = set()
    # Sin reintentos internos del CLI (cada ronda la marca el backoff) y con
    # un timeout acotado para que una peticion colgada no bloquee la busqueda.
    env = dict(colab_env(), COLAB_CLI_ASSIGN_RETRIES="0")
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "90")
    fail_streak = 0
    rate_streak = 0
    while candidates:
        rate_limited = False
        for index, gpu in enumerate(candidates.copy()):
            if index:
                if not _grab_pause(deadline):
                    break
                now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                break
            use_high_mem = bool(
                high_mem and gpu not in SINGLE_SHAPE_GPUS and gpu not in high_mem_disabled
            )
            step(f"Solicitando {gpu}...")
            cmd = colab_command(colab_exe(), "new", "-s", session, "--gpu", gpu)
            if use_high_mem:
                cmd.append("--high-mem")
            rc, out = run_stream(cmd, env=env, echo=False,
                                 timeout=min(GRAB_COMMAND_TIMEOUT, remaining))
            if rc == 0:
                return gpu
            local_timeout = rc == 124 or "Tiempo de espera agotado" in str(out or "")
            kind = _gpu_failure_kind(out)
            if local_timeout:
                # El watchdog local pudo matar `colab new` cuando la VM ya se
                # estaba creando en servidor: es un fallo ambiguo.
                kind = "capacity"
                ambiguous = True
            else:
                ambiguous = kind == "capacity" and _gpu_failure_ambiguous(out)
            if kind == "auth":
                raise ToolError(
                    "Sesion de Colab caducada o sin permisos (HTTP 401/403). "
                    "Ejecuta `colab-t3 login`."
                )
            # Fallback automatico de --high-mem a forma estandar si fallo por
            # rechazo (HTTP 400) o falta de capacidad (503) no ambiguo. Por falta de
            # capacidad, una sola vez por GPU y busqueda; tras un 400 la forma
            # estandar es la unica que queda.
            if use_high_mem and not ambiguous and (
                    kind == "quota" or (kind == "capacity" and gpu not in standard_tried)):
                detail = _gpu_failure_detail(out, local_timeout=local_timeout, used_high_mem=True)
                if kind == "quota":
                    high_mem_disabled.add(gpu)
                remaining = deadline - time.monotonic() if _grab_pause(deadline) else 0
                if remaining > 0:
                    standard_tried.add(gpu)
                    step(f"{gpu} fallo con --high-mem ({detail}); reintentando forma estandar...")
                    use_high_mem = False
                    cmd_std = colab_command(colab_exe(), "new", "-s", session, "--gpu", gpu)
                    rc, out = run_stream(cmd_std, env=env, echo=False,
                                         timeout=min(GRAB_COMMAND_TIMEOUT, remaining))
                    if rc == 0:
                        return gpu
                    local_timeout = rc == 124 or "Tiempo de espera agotado" in str(out or "")
                    kind = _gpu_failure_kind(out)
                    if local_timeout:
                        kind = "capacity"
                        ambiguous = True
                    else:
                        ambiguous = kind == "capacity" and _gpu_failure_ambiguous(out)
                    if kind == "auth":
                        raise ToolError(
                            "Sesion de Colab caducada o sin permisos (HTTP 401/403). "
                            "Ejecuta `colab-t3 login`."
                        )
            if ambiguous:
                # La peticion pudo completarse en servidor aunque el cliente
                # agotase el timeout: consultar antes de pedir otra GPU.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ToolError(
                        f"El fallo ambiguo de `colab new` agoto el tiempo de --max-wait; "
                        f"no se pudo confirmar si la sesion '{session}' existe y no se pide "
                        "otra GPU. Revisa `colab sessions` y reintenta."
                    )
                try:
                    sessions = get_sessions(colab_exe(), echo=False, timeout=remaining)
                except Exception as exc:
                    raise ToolError(
                        f"No se pudo confirmar si la sesion '{session}' se creo tras un "
                        f"fallo ambiguo de `colab new` ({exc}); no se pide otra GPU para "
                        "evitar una doble sesion facturando. Revisa `colab sessions` y reintenta."
                    ) from exc
                if session in sessions:
                    step(f"{gpu} asignada tras un timeout; se adopta la sesion existente.")
                    return gpu
            detail = _gpu_failure_detail(out, local_timeout=local_timeout, used_high_mem=use_high_mem)
            if kind == "quota" and use_high_mem:
                # Sin plazo para probar la forma estandar: el 400 no descarta la GPU.
                step(f"{gpu} sin capacidad ({detail}).")
            elif kind == "quota":
                candidates.remove(gpu)
                warn(f"{gpu} no disponible para esta cuenta ({detail}).")
            elif kind == "limit":
                step(f"{gpu} sin cupo temporal (limite de sesiones; {detail}).")
            elif kind == "rate":
                step(f"{gpu}: Colab limita el ritmo de peticiones ({detail}).")
                rate_limited = True
            elif kind == "capacity":
                step(f"{gpu} sin capacidad ({detail}).")
            else:
                raise ToolError(_tail(out))
            now = time.monotonic()
            if rate_limited:
                # Pedir otra GPU ahora solo alargaria el limite.
                break
        remaining = deadline - now
        if not candidates:
            raise ToolError("Ninguna GPU de la lista tiene cuota.")
        if remaining <= 0:
            break
        # Backoff acotado tras rondas fallidas: 60 s -> 120 s (max. 2-3 min con jitter).
        cap = max(every, MAX_GRAB_BACKOFF)
        if rate_limited:
            rate_streak += 1
            base = cap * min(RATE_LIMIT_MAX_FACTOR, 2 ** min(rate_streak, 4))
        else:
            rate_streak = 0
            base = min(cap, every * (2 ** min(fail_streak, 4)))
        delay = min(remaining, base + secrets.randbelow(base // 2 + 1))
        fail_streak += 1
        event = "GPU_RETRY" if delay < remaining else "GPU_TIMEOUT"
        step(f"Esperando disponibilidad en Colab... {event}={delay:.2f}")
        time.sleep(delay)
        now = time.monotonic()
        if now >= deadline:
            break
    raise ToolError("Se ha agotado la espera de GPU.")


def grab_gpu(session, gpus, every, max_wait, high_mem):
    """Consigue una GPU con la reserva integrada (adaptacion de colab-grab)."""
    if every < MIN_EVERY:
        raise ToolError(f"--every debe ser >= {MIN_EVERY} segundos (limite de cortesia de colab-grab).")
    return portable_grab(session, gpus, every, max_wait, high_mem)


def run_remote(agent_path, session, params, colab, timeout=0, echo=True, idle_timeout=None):
    """Ejecuta remote/agent.py en el kernel de Colab. Devuelve (rc, salida, resultado)."""
    nonce = secrets.token_hex(16)
    remote_params = dict(params)
    if remote_params.get("hf_token"):
        raise ValueError("El token HF no puede viajar en PARAMS; usa el archivo temporal de la VM.")
    remote_params["_nonce"] = nonce
    source = "import json as _colat3_json\nPARAMS = _colat3_json.loads(" + repr(json.dumps(remote_params, ensure_ascii=True)) + ")\n"
    source += agent_path.read_text(encoding="utf-8")
    tmp_dir = state_dir() / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="remote-", suffix=".py", dir=str(tmp_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(source)
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        cmd = colab_command(colab, "exec", "-s", session, "--timeout", str(timeout), "-f", tmp_name)
        local_timeout = (timeout + LOCAL_TIMEOUT_GRACE) if timeout and timeout > 0 else None
        if timeout == 0 and idle_timeout is None:
            idle_timeout = BOOTSTRAP_IDLE_TIMEOUT
        rc, out = run_stream(cmd, env=colab_env(), echo=echo,
                             timeout=local_timeout, idle_timeout=idle_timeout,
                             hide_prefixes=("COLAT3_RESULT=",))
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
    result = None
    for line in out.splitlines():
        clean = ANSI_RE.sub("", line).strip()
        match = RESULT_RE.search(clean)
        if match:
            try:
                parsed = json.loads(match.group(1))
            except ValueError:
                continue
            if isinstance(parsed, dict) and parsed.get("_nonce") == nonce:
                result = parsed
    if isinstance(result, dict) and result.get("api_key"):
        out = out.replace(str(result["api_key"]), "***")
    return rc, out, result


def remote_failure(result, out, rc):
    if isinstance(result, dict) and result.get("error"):
        return str(result["error"])
    return f"codigo {rc}: " + (_tail(out, 8) or "sin salida")


# ---------------------------------------------------------------------------
# Tunel SSH local (colab ssh --proxy-mode)
# ---------------------------------------------------------------------------

def ssh_null_device(ssh_path):
    if os.name != "nt":
        return os.devnull
    folder = Path(ssh_path).parent
    if (folder / "msys-2.0.dll").exists() or (folder / "cygwin1.dll").exists():
        return "/dev/null"
    return "nul"


def make_proxy_command(python_exe, session, identity, win=None, force=False):
    """Mismo ProxyCommand que usa `colab ssh` (ver googlecolab/google-colab-cli)."""
    if win is None:
        win = os.name == "nt"
    argv = [str(python_exe), "-m", "colab_cli.cli", "ssh", "--proxy-mode", "-s", session]
    if identity:
        argv += ["--identity", str(identity)]
    if force:
        argv.append("--force")
    if win:
        argv = [a.replace("\\", "/") for a in argv]
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def build_ssh_tunnel_args(ssh_exe, proxy_command, identity, local_port, remote_port):
    null = ssh_null_device(ssh_exe)
    args = [
        str(ssh_exe),
        "-N",
        "-T",
        "-o", f"ProxyCommand={proxy_command}",
        "-o", "StrictHostKeyChecking=no",
        "-o", f"UserKnownHostsFile={null}",
        "-o", "ControlMaster=no",
        "-o", "ControlPath=none",
        "-o", "LogLevel=ERROR",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-o", "BatchMode=yes",
    ]
    if identity:
        args += ["-i", str(identity), "-o", "IdentitiesOnly=yes"]
    args += ["-L", f"127.0.0.1:{int(local_port)}:127.0.0.1:{int(remote_port)}", "root@colab-runtime"]
    return args


def _local_listener_pid(port):
    """PID del proceso local que escucha en `port` (mejor esfuerzo, sin psutil)."""
    try:
        port = int(port)
    except (TypeError, ValueError):
        return None
    if os.name == "nt":
        try:
            res = run_capture(["netstat", "-ano"], timeout=10)
        except Exception:
            return None
        for line in (res.stdout or "").splitlines():
            parts = line.split()
            if len(parts) < 5 or parts[0].upper() != "TCP":
                continue
            local = parts[1]
            if local.rsplit(":", 1)[-1] != str(port):
                continue
            if "LISTEN" not in parts[3].upper():
                continue
            try:
                return int(parts[4])
            except ValueError:
                continue
        return None
    inodes = set()
    try:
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
    except Exception:
        return None
    if not inodes:
        return None
    proc = Path("/proc")
    try:
        pids = [entry for entry in proc.iterdir() if entry.name.isdigit()]
    except OSError:
        return None
    for entry in pids:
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


def _orphan_proxy_pids(session):
    """PIDs de ProxyCommand `colab_cli ... --proxy-mode -s <session>` huerfanos."""
    if not session:
        return []
    session = str(session)
    if os.name == "nt":
        pattern = "(?<!\\S)-s\\s+" + re.escape(session).replace("'", "''") + "(?!\\S)"
        script = (
            "Get-CimInstance Win32_Process | Where-Object { "
            # CommandLine es nulo en procesos elevados o que acaban de terminar.
            "$_.CommandLine -and "
            "$_.ProcessId -ne $PID -and $_.Name -match '^(python|py)' -and "
            "$_.CommandLine.Contains('colab_cli') -and "
            "$_.CommandLine.Contains('--proxy-mode') -and "
            f"$_.CommandLine -match '{pattern}' }} | "
            "ForEach-Object { 'COLAT3_PID=' + $_.ProcessId }"
        )
        try:
            res = run_capture(["powershell", "-NoProfile", "-Command", script], timeout=15)
        except Exception:
            return []
        # La salida mezcla stderr: un mensaje de error trae numeros de linea y
        # columna que no son PIDs. Solo valen las lineas con prefijo propio.
        if res.returncode != 0:
            return []
        matches = (re.fullmatch(r"COLAT3_PID=(\d+)", line.strip())
                   for line in (res.stdout or "").splitlines())
        return [int(match.group(1)) for match in matches if match]
    pids = []
    proc = Path("/proc")
    try:
        entries = [entry for entry in proc.iterdir() if entry.name.isdigit()]
    except OSError:
        return []
    for entry in entries:
        try:
            if int(entry.name) == os.getpid():
                continue
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        parts = [part.decode("utf-8", "replace") for part in raw.split(b"\x00") if part]
        if not parts:
            continue
        joined = " ".join(parts)
        if "colab_cli.cli" not in joined or "--proxy-mode" not in joined:
            continue
        if "-s" in parts and parts.index("-s") + 1 < len(parts) and parts[parts.index("-s") + 1] == session:
            pids.append(int(entry.name))
    return pids


def _kill_orphan_proxies(session):
    for pid in _orphan_proxy_pids(session):
        kill_process_tree(pid, grace=1.0)


def _owned_local_tunnel(port, state=None, session=None):
    """True si el puerto local lo ocupa un tunel SSH nuestro (con o sin PID)."""
    session = session or (state or {}).get("session")
    pid = (state or {}).get("tunnel_pid")
    if pid and _ssh_tunnel_matches(pid, port, session):
        return True
    if port_in_use(port):
        candidate = _local_listener_pid(port)
        if candidate and _ssh_tunnel_matches(candidate, port, session):
            return True
    return False


def tunnel_log_path(session):
    return state_dir() / f"tunnel-{session}.log"


def open_ssh_tunnel(state, colab, session, identity, local_port, remote_port, api_key, model_id,
                    force_ssh=False):
    """Abre (o reutiliza) un tunel SSH local. Devuelve (base_url, pid|None)."""
    base_url = base_url_from_port(local_port)
    existing = {"ok": False}
    for attempt in range(TUNNEL_RETRY_ATTEMPTS):
        existing = check_endpoint(base_url, api_key, model_id, timeout=4)
        if existing["ok"] or attempt == TUNNEL_RETRY_ATTEMPTS - 1:
            break
        time.sleep(1)
    if existing["ok"]:
        pid = state.get("tunnel_pid")
        if not (pid and _ssh_tunnel_matches(pid, local_port, session,
                                           expected=state.get("tunnel_identity"))):
            candidate = _local_listener_pid(local_port)
            if candidate and _ssh_tunnel_matches(candidate, local_port, session):
                pid = candidate
                state["tunnel_identity"] = _local_process_identity(candidate)
            else:
                pid = None
        if pid and _ssh_tunnel_matches(pid, local_port, session,
                                       expected=state.get("tunnel_identity")):
            state["tunnel_pid"] = pid
            ok(f"Tunel SSH ya activo en {base_url} (PID {pid}).")
            return base_url, pid
        raise ToolError(
            f"El puerto local {local_port} responde pero no es un tunel SSH verificable "
            f"de la sesion '{session}'. Usa otro --local-port o cierra ese proceso."
        )
    old_pid = state.get("tunnel_pid")
    if old_pid and pid_alive(old_pid):
        if _ssh_tunnel_matches(old_pid, local_port, session,
                               expected=state.get("tunnel_identity")):
            if not kill_process_tree(old_pid):
                raise ToolError(
                    f"No se pudo cerrar el tunel SSH anterior (PID {old_pid}); se conserva el estado.")
            state["tunnel_pid"] = None
            state.pop("tunnel_identity", None)
            _kill_orphan_proxies(session)
            time.sleep(0.5)
        elif port_in_use(local_port):
            raise ToolError(
                f"El puerto local {local_port} esta ocupado por otro proceso. "
                "Elige otro con --local-port."
            )
    if port_in_use(local_port):
        raise ToolError(
            f"El puerto local {local_port} esta ocupado por otro proceso. "
            "Elige otro con --local-port."
        )
    ssh_exe = _ssh_exe()
    if not ssh_exe:
        raise ToolError("No se encontro el cliente `ssh` (OpenSSH).")
    if not colab.exists():
        raise ToolError("El CLI de Colab no esta instalado en el entorno aislado.")
    _kill_orphan_proxies(session)
    proxy = make_proxy_command(venv_python(), session, identity, force=force_ssh)
    args = build_ssh_tunnel_args(ssh_exe, proxy, identity, local_port, remote_port)
    log_path = tunnel_log_path(session)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    creationflags = 0
    if os.name == "nt":
        creationflags = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                         | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    backup_log = Path(str(log_path) + ".1")
    try:
        info = os.lstat(log_path)
        if stat.S_ISREG(info.st_mode) and info.st_size > 0:
            os.replace(str(log_path), str(backup_log))
            _ensure_private_file(backup_log, 0o600)
    except OSError:
        pass
    try:
        log_file = _open_private_log(log_path)
    except OSError as exc:
        raise ToolError(f"No se pudo abrir el log del tunel SSH: {exc}") from exc
    with log_file:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=colab_env(),
            creationflags=creationflags if os.name == "nt" else 0,
            start_new_session=(os.name != "nt"),
        )
    try:
        state["tunnel_pid"] = proc.pid
        state["tunnel_identity"] = _local_process_identity(proc.pid)
        save_state(state)
    except BaseException:
        try:
            kill_process_tree(proc.pid)
        finally:
            state["tunnel_pid"] = None
            state.pop("tunnel_identity", None)
        raise
    step(f"Abriendo tunel SSH local 127.0.0.1:{local_port} -> Colab:127.0.0.1:{remote_port} ...")
    deadline = time.monotonic() + 35
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            # Matar el grupo completo limpia tambien un ProxyCommand huerfano.
            kill_process_tree(proc.pid)
            _kill_orphan_proxies(session)
            tail = ""
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass
            state["tunnel_pid"] = None
            state.pop("tunnel_identity", None)
            save_state(state)
            hint = ""
            if "429" in tail:
                hint = (
                    "\nParece que otra sesion SSH sigue conectada a esta VM (HTTP 429). "
                    "Reintenta con --force-ssh (cierra esas sesiones SSH y reconecta)."
                )
            raise ToolError(
                "El tunel SSH termino antes de abrirse."
                + (f"\nSalida de ssh:\n{_tail(tail, 10)}" if tail else "")
                + hint
            )
        if check_endpoint(base_url, api_key, model_id, timeout=3)["ok"]:
            ok(f"Tunel SSH local activo: {base_url} (PID {proc.pid})")
            return base_url, proc.pid
        time.sleep(1.5)
    kill_process_tree(proc.pid)
    _kill_orphan_proxies(session)
    state["tunnel_pid"] = None
    state.pop("tunnel_identity", None)
    save_state(state)
    tail = ""
    try:
        tail = log_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        pass
    raise ToolError(
        f"El tunel SSH no respondio en 35 s (revisa {log_path})."
        + (f"\n{_tail(tail, 10)}" if tail else "")
    )


def stop_local_tunnel(state, session=None):
    pid = state.get("tunnel_pid")
    local_port = state.get("local_port")
    session = session or state.get("session")
    if not (pid and _ssh_tunnel_matches(pid, local_port, session,
                                        expected=state.get("tunnel_identity"))):
        pid = None
        if local_port and port_in_use(local_port):
            candidate = _local_listener_pid(local_port)
            if candidate and _ssh_tunnel_matches(candidate, local_port, session):
                pid = candidate
    if pid and _ssh_tunnel_matches(pid, local_port, session,
                                   expected=state.get("tunnel_identity")):
        step(f"Cerrando tunel SSH local (PID {pid})...")
        if not kill_process_tree(pid):
            warn(f"No se pudo cerrar el tunel SSH local (PID {pid}); se conserva el estado.")
            return False
    state["tunnel_pid"] = None
    state.pop("tunnel_identity", None)
    _kill_orphan_proxies(session)
    return True


# ---------------------------------------------------------------------------
# Resolucion de opciones y estado
# ---------------------------------------------------------------------------

def _safe_slug(value, label):
    value = str(value or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ToolError(
            f"{label} no valido: {value!r}. Usa solo letras, numeros, punto, guion y guion bajo."
        )
    return value


def _validate_repo(value):
    repo = str(value or "").strip()
    if (not REPO_RE.fullmatch(repo) or ".." in repo
            or any(part in ("", ".", "..") for part in repo.split("/"))):
        raise ToolError(
            f"Repositorio no valido: {repo!r}. Usa el formato organizacion/modelo.")
    return repo


def _validate_remote_filename(filename, fmt, label="Archivo de modelo"):
    value = str(filename or "")
    pattern = (r"[\w.+/-]+\.(safetensors|json|txt|model|jinja)" if fmt == "safetensors"
               else r"[\w.+/-]+\.gguf")
    if (not re.fullmatch(pattern, value, re.I)
            or value.startswith(("/", "-", ".")) or ".." in value or "\\" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        detail = ("Solo pesos Safetensors y configuracion/tokenizador; "
                  "nunca codigo de un repositorio." if fmt == "safetensors"
                  else "Solo archivos GGUF, sin rutas absolutas ni codigo de un repositorio.")
        raise ToolError(f"{label} no permitido: {value!r}. {detail}")
    return value


def _validate_quant(value):
    quant = str(value or "").strip()
    if not QUANT_RE.fullmatch(quant) or ".." in quant:
        raise ToolError(
            f"--quant no valido: {quant!r}. Usa solo letras, numeros, punto, guion y guion bajo.")
    return quant


def _validate_llama_tag(value):
    tag = str(value or "").strip()
    if not LLAMA_TAG_RE.fullmatch(tag) or tag not in KNOWN_LLAMA_TAGS:
        raise ToolError(
            f"--llama-tag no valido o no fijado: {tag!r}. Releases admitidos: "
            + ", ".join(sorted(KNOWN_LLAMA_TAGS)) + ".")
    return tag


def _llama_tag_supports_mmproj(tag):
    def number(value):
        match = re.fullmatch(r"b(\d+)", str(value or ""))
        return int(match.group(1)) if match else -1
    return number(tag) >= number(MIN_MMPROJ_LLAMA_TAG)


def _valid_saved_opencode_config(value):
    try:
        path = Path(str(value)).expanduser()
    except (TypeError, ValueError):
        return False
    return path.is_absolute() and path.is_file()


def saved_up_flags(state, session):
    """secure, drive, configure y client guardados por esa misma sesion.

    Solo devuelve lo que el estado sabe: los de versiones anteriores pueden no
    tener alguna clave y cada llamador aplica entonces su valor por defecto.
    """
    if not isinstance(state, dict) or not session or state.get("session") != session:
        return {}
    flags = {}
    for key in ("secure", "drive", "configure"):
        value = _state_bool(state.get(key))
        if value is not None:
            flags[key] = value
    if "configure" not in flags and (
            flags.get("secure") or (_state_bool(state.get("active")) and state.get("tunnel_url"))):
        # Hasta 1.6.4 solo quedaba `configured`, que sin --secure se escribia al
        # terminar bien: tras un `up` fallido es el de otro anterior. `active` no
        # basta: un `down` sin confirmar lo repone, pero sin URL.
        configured = _state_bool(state.get("configured"))
        if configured is not None:
            flags["configure"] = configured
    if _state_bool(state.get("secure_pending")):
        # Migracion a --secure a medias: la clave sigue en disco, no la intencion.
        flags["secure"] = True
    client = state.get("client")
    if isinstance(client, str) and client:
        flags["client"] = client
    return flags


def resolve_up_options(args, previous):
    st = previous if isinstance(previous, dict) else {}

    def sval(key, default=""):
        value = st.get(key)
        return value if isinstance(value, str) and value else default

    session = _safe_slug(args.session or sval("session") or DEFAULT_SESSION, "session")
    same = st.get("session") == session
    base = st if same else {}

    def bval(key, default=""):
        value = base.get(key)
        return value if isinstance(value, str) and value else default

    repo = _validate_repo(args.repo or bval("repo") or DEFAULT_REPO)
    quant = _validate_quant(args.quant or bval("quant") or DEFAULT_QUANT)
    raw_files = getattr(args, "model_files", None)
    base_files = _state_string_list(base.get("model_files"))
    if raw_files:
        model_files = [f for f in str(raw_files).split(",") if f]
    else:
        model_files = base_files
    same_repo = repo == base.get("repo")
    architecture = (getattr(args, "architecture", None)
                    or (bval("architecture") if same_repo else "") or "")
    model_type = (getattr(args, "model_type", None)
                  or (bval("model_type") if same_repo else "") or "")
    if model_type and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", str(model_type)):
        raise ToolError(f"--model-type no valido: {model_type!r}")
    # El manifiesto, el formato y el motor guardados solo valen para el mismo
    # modelo: arrastrarlos a otro repo o archivo descarga shards ajenos o falla.
    # Un estado sin `repo` (editado o antiguo) no permite saber si es otro modelo.
    other_repo = bool(base.get("repo")) and repo != base.get("repo")
    asked_format = getattr(args, "format", None)
    if base.get("format") == "safetensors" and (asked_format == "gguf" or (
            not asked_format and str(args.model_file or "").lower().endswith(".gguf"))):
        other_repo = True  # mismo repo, pero se pasa de Safetensors a GGUF
    other_gguf = base.get("format") != "safetensors" and (
        (args.model_file and args.model_file not in base_files)
        or (args.quant and bval("quant") and args.quant != bval("quant")))
    if not raw_files and (other_repo or other_gguf):
        model_files = base_files = []
    fmt = getattr(args, "format", None) or ("" if other_repo else bval("format")) or (
        "safetensors" if model_files and any(not f.lower().endswith(".gguf") for f in model_files)
        else "gguf")
    if fmt not in ("gguf", "safetensors"):
        raise ToolError(f"--format no valido: {fmt!r}")
    for filename in model_files:
        _validate_remote_filename(filename, fmt)
    backend = getattr(args, "backend", None) or ("" if other_repo else bval("backend")) or "auto"
    if backend == "auto":
        if backends is not None:
            backend, reason = backends.choose_backend(
                fmt, architecture, model_type, model_files, repo)
        else:
            backend = "llamacpp" if fmt == "gguf" else ""
        if not backend:
            raise ToolError("Sin motor compatible conocido para este modelo "
                            f"({architecture or repo}). No se simula soporte: "
                            "revisa la arquitectura o elige otro modelo.")
    if backends is not None:
        motor = backends.BACKENDS.get(backend)
        if motor is None or not motor.available:
            raise ToolError(f"Motor no disponible: {backend!r}. "
                            + (motor.reason if motor else ""))
        if motor.format != fmt:
            raise ToolError(f"El motor {backend} es para {motor.format}, no para {fmt}.")
    if fmt == "safetensors" and not model_files and repo != "mistralai/NemoChonk-Nano-95B-A7B-Preview":
        raise ToolError("Para Safetensors indica --model-files con los shards y "
                        "la configuracion/tokenizador a descargar en la VM.")
    if repo == "mistralai/NemoChonk-Nano-95B-A7B-Preview" and not model_files:
        model_files = list(backends.NEMOCHONK_FILES) if backends else []
    same_manifest = bool(model_files) and repo == bval("repo") and model_files == base_files
    raw_sizes = getattr(args, "model_sizes", None)
    if raw_sizes is None:
        raw_sizes = base.get("model_sizes") if same_manifest else None
    raw_hashes = getattr(args, "model_hashes", None)
    if raw_hashes is None:
        raw_hashes = base.get("model_hashes") if same_manifest else None
    model_sizes = _state_int_list(raw_sizes)
    model_hashes = _state_hash_list(raw_hashes)
    if raw_sizes and not model_sizes:
        raise ToolError("--model-sizes no valido.")
    if raw_hashes and not model_hashes:
        raise ToolError("--model-hashes no valido.")
    if model_sizes and len(model_sizes) != (len(model_files) if model_files else (1 if fmt == "gguf" else 0)):
        raise ToolError("--model-sizes debe tener un tamano por archivo de --model-files.")
    if model_hashes and len(model_hashes) != (len(model_files) if model_files else (1 if fmt == "gguf" else 0)):
        raise ToolError("--model-hashes debe tener un hash por archivo de --model-files.")

    if fmt == "safetensors":
        model_file = args.model_file or (model_files[0] if model_files else repo.split("/")[-1])
    elif args.model_file or model_files:
        model_file = args.model_file or model_files[0]
    elif repo == base.get("repo") and quant == base.get("quant") and bval("model_file"):
        model_file = bval("model_file")
    elif repo == DEFAULT_REPO and quant == DEFAULT_QUANT:
        model_file = DEFAULT_MODEL_FILE
    elif repo == DEFAULT_REPO:
        model_file = f"Qwen4-35B-A3B-Cyber-{quant}.gguf"
    else:
        raise ToolError(
            "Para un repositorio distinto del Qwen4-35B-A3B-Cyber por defecto indica "
            "--model-file (y --mmproj-file o --no-mmproj)."
        )
    model_file = _validate_remote_filename(model_file, fmt)
    catalog_model = (_catalog_model(repo, model_file, quant, fallback=False)
                     if fmt == "gguf" else None)
    gated = (_infer_gated(repo, model_file, quant, fmt, catalog_model)
             if getattr(args, "command", "up") != "reserve" else False)

    if fmt == "safetensors" or args.no_mmproj:
        mmproj_file = ""
    elif args.mmproj_file is not None:
        mmproj_file = args.mmproj_file
    elif same and repo == base.get("repo") and "mmproj_file" in base and isinstance(base.get("mmproj_file"), str):
        mmproj_file = base.get("mmproj_file") or ""
    elif repo == DEFAULT_REPO:
        mmproj_file = DEFAULT_MMPROJ_FILE
    else:
        mmproj_file = ""
    if mmproj_file:
        mmproj_file = _validate_remote_filename(mmproj_file, "gguf", "Archivo mmproj")

    alias = _safe_slug(args.alias or bval("alias") or DEFAULT_ALIAS, "alias")
    provider = _safe_slug(args.provider or bval("provider") or DEFAULT_PROVIDER, "provider")
    display_name = args.display_name or bval("display_name") or (
        f"Qwen4 35B A3B Cyber {quant} (Colab A100)" if repo == DEFAULT_REPO else f"{alias} (Colab A100)"
    )
    gpu = parse_gpus(args.gpu if args.gpu is not None else (bval("gpu") or DEFAULT_GPU))
    if getattr(args, "fallback", False):
        gpu = expand_gpu_fallback(gpu)
    if args.every is not None:
        every = _state_int(args.every, DEFAULT_EVERY)
    else:
        saved_every = _state_int(base.get("every"), None)
        if saved_every is not None and saved_every != LEGACY_DEFAULT_EVERY:
            every = saved_every
        else:
            # Estado nuevo o guardado con el antiguo valor por defecto (90 s).
            every = DEFAULT_EVERY
    if every < MIN_EVERY:
        raise ToolError(f"--every debe ser >= {MIN_EVERY} segundos (limite de cortesia de colab-grab).")
    max_wait = str(args.max_wait or bval("max_wait") or "3h")
    if not re.fullmatch(r"\d+[hms]?", max_wait):
        raise ToolError("--max-wait debe tener el formato 30m, 2h o 5400s (por ejemplo).")
    high_mem = bool(args.high_mem or (
        getattr(args, "command", "up") != "reserve" and _state_bool(base.get("high_mem"))))

    context_requested = (_state_int(args.context, 0) if args.context is not None
                         else _state_int(base.get("context_requested"), 0))
    if context_requested is None or context_requested < 0:
        raise ToolError("--context no puede ser negativo.")
    output = (_state_int(args.output, DEFAULT_OUTPUT) if args.output is not None
              else _state_int(base.get("output"), DEFAULT_OUTPUT))
    if output is None or output <= 0:
        raise ToolError("--output debe ser > 0.")
    if context_requested > 0 and output >= context_requested:
        output = max(1024, context_requested // 2)
        warn(f"--output era >= --context; se ajusta a {output}.")

    local_port = (_state_int(args.local_port, DEFAULT_LOCAL_PORT) if args.local_port is not None
                  else _state_int(base.get("local_port"), DEFAULT_LOCAL_PORT))
    remote_port = (_state_int(args.remote_port, DEFAULT_REMOTE_PORT) if args.remote_port is not None
                   else _state_int(base.get("remote_port"), DEFAULT_REMOTE_PORT))
    local_port = DEFAULT_LOCAL_PORT if local_port is None else local_port
    remote_port = DEFAULT_REMOTE_PORT if remote_port is None else remote_port
    for port_name, port_value in (("--local-port", local_port), ("--remote-port", remote_port)):
        if not 1 <= port_value <= 65535:
            raise ToolError(f"{port_name} fuera de rango (1-65535).")

    # `tunnel_pref` recuerda solo ssh/auto; el tunel publico cloudflared no se
    # hereda: cada `up` que lo quiera debe pedirlo explicitamente con --tunnel.
    # `tunnel_mode` guarda el que se uso realmente en la ultima conexion.
    if args.tunnel:
        tunnel = args.tunnel
    else:
        saved_pref = bval("tunnel_pref")
        tunnel = saved_pref if saved_pref in ("auto", "ssh") else "auto"
    if tunnel not in ("auto", "ssh", "cloudflared"):
        raise ToolError(f"--tunnel no valido: {tunnel!r}")
    llama_tag = _validate_llama_tag(args.llama_tag or bval("llama_tag") or DEFAULT_LLAMA_TAG)
    if mmproj_file and not _llama_tag_supports_mmproj(llama_tag):
        warn(f"llama.cpp {llama_tag} no soporta el proyector mmproj "
             f"(requiere >= {MIN_MMPROJ_LLAMA_TAG}); se usa {MIN_MMPROJ_LLAMA_TAG}.")
        llama_tag = MIN_MMPROJ_LLAMA_TAG
    if args.opencode_config:
        opencode_config = os.path.abspath(os.path.expanduser(str(args.opencode_config)))
    else:
        saved_config = bval("opencode_config")
        if saved_config and _valid_saved_opencode_config(saved_config):
            opencode_config = str(Path(saved_config).expanduser())
        else:
            opencode_config = str(default_opencode_config())
    if tunnel == "cloudflared":
        # El tunel publico usa una clave nueva en cada `up`.
        api_key = secrets.token_urlsafe(32)
    else:
        api_key = bval("api_key") or secrets.token_urlsafe(32)
    identity = args.identity or bval("identity") or ""

    reasoning_parser = getattr(args, "reasoning_parser", None)
    if getattr(args, "reasoning", None) is not None:
        reasoning = bool(args.reasoning)
    elif repo == base.get("repo"):
        reasoning = bool(base.get("reasoning"))
    else:
        reasoning = False
    if reasoning_parser is None:
        reasoning_parser = base.get("reasoning_parser", "") if repo == base.get("repo") else ""
    reasoning_parser = str(reasoning_parser or "") if reasoning else ""

    sampling = {}
    for key, kind, low, high in (("temperature", float, 0.0, 5.0),
                                 ("top_p", float, 0.0, 1.0),
                                 ("min_p", float, 0.0, 1.0),
                                 ("top_k", int, 0, 1_000_000)):
        value = getattr(args, key, None)
        if value is None:
            value = base.get(key) if repo == base.get("repo") else None
        if value is not None:
            try:
                value = kind(value)
            except (TypeError, ValueError) as exc:
                raise ToolError(f"--{key.replace('_', '-')} no valido.") from exc
            if value < low or value > high:
                raise ToolError(f"--{key.replace('_', '-')} fuera de rango.")
        sampling[key] = value
    context_limit = _state_int(getattr(args, "context_limit", None), None)
    if context_limit is None:
        context_limit = (_state_int(base.get("context_limit"), 0)
                         if repo == base.get("repo") else 0)
    if context_limit is None or context_limit < 0:
        context_limit = 0
    if context_limit <= 0 and fmt == "gguf":
        context_limit = _catalog_context_limit(repo, model_file, quant)
    raw_kv = getattr(args, "kv_kib", None)
    if getattr(args, "kv_unknown", False):
        kv_kib = UNKNOWN_KV_KIB
        kv_known = False
    elif raw_kv is None:
        if catalog_model is not None and catalog_model.kv > 0:
            kv_kib = int(catalog_model.kv)
            kv_known = bool(getattr(catalog_model, "kv_known", True))
            if not kv_known:
                kv_kib = max(kv_kib, UNKNOWN_KV_KIB)
        elif repo == base.get("repo"):
            inherited_kv = _state_int(base.get("kv_kib"), None)
            saved_known = base.get("kv_known")
            if inherited_kv is None or inherited_kv <= 0:
                kv_kib = UNKNOWN_KV_KIB
                kv_known = False
            elif isinstance(saved_known, bool):
                kv_known = saved_known
                kv_kib = inherited_kv if kv_known else max(inherited_kv, UNKNOWN_KV_KIB)
            elif catalog_model is not None and getattr(catalog_model, "kv_known", True):
                kv_kib = inherited_kv
                kv_known = True
            else:
                # Estado legado sin kv_known de un modelo externo: el 128
                # antiguo era relleno, no una KV real conocida.
                kv_kib = UNKNOWN_KV_KIB
                kv_known = False
        else:
            kv_kib = UNKNOWN_KV_KIB
            kv_known = False
    else:
        kv_kib = _state_int(raw_kv, None)
        if kv_kib is None or kv_kib <= 0:
            kv_kib = UNKNOWN_KV_KIB
            kv_known = False
        else:
            kv_known = True
    raw_size = getattr(args, "size_gib", None)
    if raw_size is None:
        if catalog_model is not None:
            size_gib = float(catalog_model.size)
        elif repo == base.get("repo"):
            size_gib = _state_float(base.get("size_gib"), 0.0) or 0.0
        else:
            size_gib = 0.0
    else:
        size_gib = _state_float(raw_size, 0.0) or 0.0
    raw_projection = getattr(args, "projection_gib", None)
    if raw_projection is None:
        if (catalog_model is not None and mmproj_file
                and catalog_model.projection == mmproj_file):
            projection_gib = float(catalog_model.projection_gib or 0.0)
        elif repo == base.get("repo"):
            projection_gib = _state_float(base.get("projection_gib"), 0.0) or 0.0
        else:
            projection_gib = 0.0
    else:
        projection_gib = _state_float(raw_projection, 0.0) or 0.0
    sliding = {}
    for key in ("kv_full_kib", "kv_sliding_kib", "kv_window"):
        raw = getattr(args, key, None)
        if raw is None and repo == base.get("repo"):
            raw = base.get(key)
        value = _state_int(raw, 0) or 0
        sliding[key] = value if value > 0 else 0
    same_repo = repo == base.get("repo")
    raw_kv_cache = getattr(args, "kv_cache", None)
    if raw_kv_cache is None:
        kv_cache = str((base.get("kv_cache") if same_repo else "") or "auto").strip().lower()
        if kv_cache not in KV_CACHE_CHOICES:
            kv_cache = "auto"
    else:
        kv_cache = str(raw_kv_cache).strip().lower()
        if kv_cache not in KV_CACHE_CHOICES:
            raise ToolError(f"--kv-cache no valido: {kv_cache!r}.")
    inherited_flags = {}
    # `vision` solo describe modelos Safetensors; en GGUF decide el mmproj.
    for key, applies in (("cpu_offload", True), ("vision", fmt == "safetensors")):
        raw = getattr(args, key, None)
        inherited_flags[key] = bool(raw if raw is not None
                                    else applies and same_repo and _state_bool(base.get(key)))
    session_flags = {"secure": False, "drive": False, "configure": True,
                     "client": DEFAULT_CLIENT, **saved_up_flags(st, session)}
    for key in session_flags:
        asked = getattr(args, key, None)
        if asked is not None:
            session_flags[key] = asked
    return {
        "session": session,
        "repo": repo,
        "quant": quant,
        "model_file": model_file,
        "mmproj_file": mmproj_file,
        "alias": alias,
        "provider": provider,
        "display_name": display_name,
        "gpu": gpu,
        "every": every,
        "max_wait": max_wait,
        "high_mem": high_mem,
        "context_requested": context_requested,
        "output": output,
        "local_port": local_port,
        "remote_port": remote_port,
        "tunnel": tunnel,
        "llama_tag": llama_tag,
        "opencode_config": opencode_config,
        "api_key": api_key,
        "identity": identity,
        **session_flags,
        "smoke": not args.no_smoke,
        "restart": bool(args.restart),
        "backend": backend,
        "format": fmt,
        "architecture": architecture,
        "model_type": model_type,
        "model_files": model_files,
        "model_sizes": model_sizes,
        "model_hashes": model_hashes,
        "kv_kib": kv_kib,
        "kv_known": kv_known,
        "kv_cache": kv_cache,
        "cpu_offload": inherited_flags["cpu_offload"],
        "kv_full_kib": sliding["kv_full_kib"],
        "kv_sliding_kib": sliding["kv_sliding_kib"],
        "kv_window": sliding["kv_window"],
        "size_gib": size_gib,
        "projection_gib": projection_gib,
        "context_limit": context_limit,
        "download_gib": (_state_float(getattr(args, "download_gib", None), None)
                         if getattr(args, "download_gib", None) is not None
                         else _state_float(base.get("download_gib"), 0.0)) or 0.0,
        "vision": inherited_flags["vision"],
        "gated": gated,
        "needs_hf_token": bool(getattr(args, "needs_hf_token", False) or gated),
        "force_ssh": bool(getattr(args, "force_ssh", False)),
        "reasoning": reasoning,
        "reasoning_parser": reasoning_parser,
        **sampling,
    }


def _provisional_state(opts, previous):
    st = dict(previous) if isinstance(previous, dict) and previous.get("session") == opts["session"] else {}
    for key in ("credential_error", "credential_missing", "secure_pending"):
        st.pop(key, None)
    st.update({
        "session": opts["session"],
        "repo": opts["repo"],
        "quant": opts["quant"],
        "model_file": opts["model_file"],
        "mmproj_file": opts["mmproj_file"],
        "alias": opts["alias"],
        "provider": opts["provider"],
        "display_name": opts["display_name"],
        "gpu": opts["gpu"],
        "every": opts["every"],
        "max_wait": opts["max_wait"],
        "high_mem": opts["high_mem"],
        "context_requested": opts["context_requested"],
        "output": opts["output"],
        "local_port": opts["local_port"],
        "remote_port": opts["remote_port"],
        "tunnel_pref": opts["tunnel"],
        "llama_tag": opts["llama_tag"],
        "opencode_config": opts["opencode_config"],
        "api_key": opts["api_key"],
        "identity": opts["identity"],
        "backend": opts.get("backend", "llamacpp"),
        "format": opts.get("format", "gguf"),
        "architecture": opts.get("architecture", ""),
        "model_type": opts.get("model_type", ""),
        "model_files": opts.get("model_files", []),
        "model_sizes": opts.get("model_sizes", []),
        "model_hashes": opts.get("model_hashes", []),
        "kv_kib": opts.get("kv_kib", UNKNOWN_KV_KIB),
        "kv_known": opts.get("kv_known", False),
        "kv_cache": opts.get("kv_cache", "auto"),
        "cpu_offload": bool(opts.get("cpu_offload", False)),
        "kv_full_kib": opts.get("kv_full_kib", 0),
        "kv_sliding_kib": opts.get("kv_sliding_kib", 0),
        "kv_window": opts.get("kv_window", 0),
        "size_gib": opts.get("size_gib", 0),
        "projection_gib": opts.get("projection_gib", 0),
        "context_limit": opts.get("context_limit", 0),
        "download_gib": opts.get("download_gib", 0),
        "vision": opts.get("vision", False),
        "reasoning": opts.get("reasoning", False),
        "reasoning_parser": opts.get("reasoning_parser", ""),
        "temperature": opts.get("temperature"),
        "top_p": opts.get("top_p"),
        "top_k": opts.get("top_k"),
        "min_p": opts.get("min_p"),
        "chat_ok": False,
        "tools_ok": False,
        "vision_ok": False,
        "updated_at": _utc_now(),
    })
    return st


def _merge_existing_body(entry, cfg_path, provider_id, model_key):
    """Conserva los campos de body que el usuario haya ajustado a mano."""
    try:
        if not Path(cfg_path).is_file():
            return entry
        doc = load_opencode_doc(cfg_path)
        old_model = ((doc.get("providers") or {}).get(provider_id) or {}).get("models", {}).get(model_key)
        if not isinstance(old_model, dict):
            return entry
        old_body = old_model.get("body")
        if not isinstance(old_body, dict):
            return entry
        model = entry["models"][model_key]
        body = dict(model.get("body") or {})
        body.update(old_body)
        if body:
            model["body"] = body
    except Exception:
        pass
    return entry


def _save_opencode(state, *, base_url, context, output, served_model_id):
    cfg_path = Path(state["opencode_config"]).expanduser()
    sampling = {key: state[key] for key in ("temperature", "top_p", "top_k", "min_p")
                if isinstance(state.get(key), (int, float)) and not isinstance(state.get(key), bool)}
    entry = build_provider_entry(
        base_url=base_url,
        api_key=state["api_key"],
        model_key=state["alias"],
        served_model_id=served_model_id,
        display_name=state["display_name"],
        context=context,
        output=output,
        has_vision=bool(state.get("vision_ok")),
        tools=bool(state.get("tools_ok")),
        has_reasoning=bool(state.get("reasoning")),
        sampling=sampling,
    )
    entry = _merge_existing_body(entry, cfg_path, state["provider"], state["alias"])
    changed, backup = update_opencode_provider(cfg_path, state["provider"], entry)
    if changed:
        ok(f"Configuracion de OpenCode actualizada: {cfg_path}")
        if backup:
            emit(f"     Copia de seguridad: {backup}")
    else:
        ok(f"Configuracion de OpenCode ya estaba al dia: {cfg_path}")
    if changed:
        reload_opencode_service()
    verified = verify_opencode_model(state["provider"], state["alias"])
    model_ref = f"{state['provider']}/{state['alias']}"
    if verified is True:
        ok(f"OpenCode reconoce el modelo: {model_ref}")
    elif verified is False:
        warn(
            f"`opencode models` no lista {model_ref}. En T3 Code prueba "
            "Settings -> Providers -> OpenCode -> Refresh provider status; "
            "si sigue sin aparecer, reinicia OpenCode/T3 Code."
        )
    else:
        warn("No se encontro el comando `opencode` en PATH; se actualizo el archivo igualmente.")


# ---------------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------------

def cmd_setup(args):
    emit("== colab-t3 setup ==")
    colab = ensure_colab_cli()
    identity = ensure_ssh_identity(None)
    ssh = _ssh_exe()
    opencode = shutil.which("opencode")
    ok(f"Colab CLI:    {colab}")
    ok("colab-grab:   integrado (sin Bash)")
    if find_bash():
        ok("Git Bash:     disponible (opcional)")
    if ssh:
        ok(f"SSH:          {ssh}")
    else:
        warn("Cliente ssh no encontrado: el tunel SSH no funcionara (podras usar --tunnel cloudflared).")
    ok(f"Clave SSH:    {identity}")
    if opencode:
        ok(f"OpenCode:     {opencode}")
    else:
        warn("Comando `opencode` no encontrado en PATH; T3 Code puede usar su propia copia.")
    emit("")
    emit("Siguiente paso:  colab-t3 login   (si es la primera vez)")
    emit("                 colab-t3 up      (conseguir A100 + instalar/levantar el modelo)")
    return 0


def cmd_login(args):
    colab = ensure_colab_cli()
    step("Iniciando sesion en Colab (si ya tienes token, se reutiliza)...")
    rc, out = run_stream(colab_command(colab, "sessions"), env=colab_env(), echo=True,
                         timeout=LOGIN_TIMEOUT, idle_timeout=LOGIN_IDLE_TIMEOUT)
    if rc != 0:
        raise ToolError("No se pudo completar el inicio de sesion en Colab.")
    ok("Sesion de Colab lista.")
    return 0


def cmd_doctor(args):
    emit("== colab-t3 doctor ==")
    problems = 0
    if sys.version_info >= (3, 12):
        ok(f"Python: {sys.version.split()[0]} ({sys.executable})")
    else:
        warn(f"Python {sys.version.split()[0]}: se recomienda 3.12+ para google-colab-cli.")
        problems += 1

    colab = colab_exe()
    if colab.exists():
        try:
            ver = run_capture(colab_command(colab, "version"), timeout=30, env=colab_env())
            line = _tail(ver.stdout, 1) or "instalado"
            ok(f"Colab CLI: {line} ({colab})")
        except Exception:
            warn("Colab CLI presente pero no responde.")
            problems += 1
    else:
        warn("Colab CLI no instalado en ~/.colab-t3/venv. Ejecuta `colab-t3 setup`.")
        problems += 1

    ok("Reserva integrada (sin Bash).")
    bash = find_bash()
    if bash:
        ok(f"Git Bash: {bash} (opcional)")

    ssh = _ssh_exe()
    if ssh:
        ok(f"SSH: {ssh}")
    else:
        warn("Cliente ssh no encontrado.")
        problems += 1
    identity_ok = False
    for name in ("id_ed25519", "id_ecdsa"):
        if (Path.home() / ".ssh" / name).exists():
            ok(f"Clave SSH: {Path.home() / '.ssh' / name}")
            identity_ok = True
            break
    if not identity_ok:
        warn("No hay clave SSH ed25519/ecdsa en ~/.ssh. Se creara al ejecutar `up`/`setup`.")
        problems += 1

    opencode = shutil.which("opencode")
    if opencode:
        ok(f"OpenCode: {opencode}")
    else:
        warn("Comando `opencode` no encontrado en PATH.")
        problems += 1
    cfg = default_opencode_config()
    if cfg.exists():
        ok(f"Config OpenCode: {cfg}")
    else:
        warn(f"Config OpenCode no existe aun ({cfg}); se creara al hacer `up`.")

    t3_settings = Path.home() / ".t3" / "userdata" / "settings.json"
    if t3_settings.exists():
        ok(f"T3 Code detectado: {t3_settings}")
    else:
        emit("[--] No se detecto T3 Code en ~/.t3 (no es necesario para usar solo OpenCode).")

    # Token OAuth guardado (sin lanzar el flujo interactivo).
    if venv_python().exists():
        try:
            res = run_capture(
                [str(venv_python()), "-c",
                 "import keyring; print('yes' if keyring.get_password('google-colab-cli','oauth_token') else 'no')"],
                timeout=30,
                env=colab_env(),
            )
            if "yes" in (res.stdout or ""):
                ok("Token OAuth de Colab guardado.")
            else:
                emit("[--] Token OAuth de Colab no detectado; ejecuta `colab-t3 login` o simplemente `up`.")
        except Exception:
            pass
    emit("")
    if problems:
        emit(f"Doctor termino con {problems} aviso(s). Ejecuta `colab-t3 setup` para instalar lo que falte.")
    else:
        ok("Todo listo.")
    return 0


def print_t3_instructions(state):
    model_ref = f"{state['provider']}/{state['alias']}"
    emit("")
    emit("=" * 72)
    emit(f"  Modelo listo en OpenCode: {model_ref}")
    emit(f"  Nombre visible:           {state['display_name']}")
    emit(f"  Endpoint:                 {state['tunnel_url']}")
    emit(f"  Contexto:                 {state.get('context')} tokens | salida max: {state.get('output')}")
    emit("")
    emit("  En T3 Code:")
    emit("    1) Settings -> Providers -> OpenCode -> Refresh provider status")
    emit("    2) En el selector de modelo elige:")
    emit(f"       {state['display_name']}  ({model_ref})")
    emit("")
    emit("  Para liberar la GPU cuando termines:  colab-t3 down")
    emit("=" * 72)


def test_tools(base_url, key, model):
    # La funcion es ficticia. Nunca ejecutamos las instrucciones del modelo.
    spec = {"name": "eco", "description": "Repite el valor", "parameters": {
        "type": "object", "properties": {"valor": {"type": "integer"}}, "required": ["valor"]}}
    payload = {"model": model, "messages": [{"role": "user", "content": "Call eco with valor 7."}],
               "tools": [{"type": "function", "function": spec}], "tool_choice": "required",
               "max_tokens": 512, "temperature": 0}
    status, data, _ = http_json(base_url.rstrip("/") + "/chat/completions", key,
                                timeout=120, method="POST", payload=payload)
    try:
        if isinstance(data, dict):
            report_speed(data)
        call = data["choices"][0]["message"]["tool_calls"][0]["function"]
        arguments = call["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        return status == 200 and call["name"] == "eco" and arguments == {"valor": 7}
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return False


def _mark_up_failed(state):
    state["active"] = False
    state["tunnel_url"] = None
    state["updated_at"] = _utc_now()
    try:
        save_state(state)
    except Exception:
        pass


def _cmd_up_locked(args):
    previous = load_state()
    if previous.get("orphaned_credentials"):
        _cleanup_orphaned_credentials(previous)
    opts = resolve_up_options(args, previous)
    session = opts["session"]
    needs_hf_token = bool(opts.get("needs_hf_token"))
    explicit_hf_flag = bool(getattr(args, "needs_hf_token", False))
    hf_token = _local_hf_token() if needs_hf_token else ""
    if needs_hf_token and not hf_token:
        if opts.get("gated") and not explicit_hf_flag:
            raise ToolError(
                "Este modelo es gated y requiere HF_TOKEN en el entorno antes de "
                "reservar GPU.")
        raise ToolError(
            "Este modelo es gated y requiere HF_TOKEN en el entorno antes de "
            "reservar GPU (ademas de --needs-hf-token).")
    if opts.get("gated") and not explicit_hf_flag:
        step("El modelo es gated: se exige HF_TOKEN y solo se envia a la VM para la descarga.")

    emit(f"== colab-t3 up  (sesion: {session}) ==")
    if opts.get("backend") == "vllm-mistral-fork" and opts["gpu"] != "H100":
        warn("NemoChonk/Mistral 5 solo es compatible con H100/H200 (SM90) o "
             "Blackwell SM100/103. Con otra GPU el agente rechazara el modelo "
             "antes de descargarlo; se recomienda --gpu H100.")
    colab = ensure_colab_cli()

    # Invalidar cuanto antes el estado activo anterior: si falla la reserva o
    # el montaje de Drive no debe quedar active=True con una URL muerta.
    secure_requested = bool(opts["secure"])
    if args.command != "reserve":
        prev_same_early = isinstance(previous, dict) and previous.get("session") == session
        if prev_same_early and (previous.get("active") or previous.get("tunnel_url")):
            early = dict(previous)
            early.update(active=False, tunnel_url=None, updated_at=_utc_now())
            saved_flags = saved_up_flags(previous, session)
            if "configure" in saved_flags:
                # Sin `active` ya no se podria deducir de un estado antiguo.
                early["configure"] = saved_flags["configure"]
            try:
                if early.get("secure"):
                    save_state(early, persist_secret=False)
                else:
                    save_state(early)
            except Exception as exc:
                warn(str(exc))

    # 2) Identidad SSH, llavero y puerto local antes de reservar GPU: un fallo
    # de validacion no debe dejar una VM consumiendo unidades.
    identity = None
    if args.command != "reserve" and opts["tunnel"] in ("auto", "ssh"):
        previous_same = previous if isinstance(previous, dict) and previous.get("session") == session else None
        busy = port_in_use(opts["local_port"])
        owned = busy and _owned_local_tunnel(opts["local_port"], previous_same, session)
        if busy and not owned:
            raise ToolError(
                f"El puerto local {opts['local_port']} esta ocupado por otro proceso. "
                "Elige otro con --local-port o, si aceptas una URL publica, usa --tunnel cloudflared."
            )
        identity = ensure_ssh_identity(opts["identity"] or None)
    if args.command != "reserve" and secure_requested:
        check_keyring(session)

    # 1) Sesion de Colab: reutilizar si existe; si no, captarla con colab-grab.
    sessions = get_sessions(colab, echo=True)
    new_vm = session not in sessions
    if session in sessions:
        info = sessions[session]
        ok(f"Sesion '{session}' ya activa en Colab (GPU: {info['hardware']}); se reutiliza.")
    elif getattr(args, "existing", False):
        raise ToolError("La VM ya no existe. Vuelve a buscar GPU.")
    else:
        grab_gpu(session, opts["gpu"], opts["every"], opts["max_wait"], opts["high_mem"])
        sessions = get_sessions(colab, echo=False)
        if session not in sessions:
            raise ToolError(
                f"colab-grab termino pero la sesion '{session}' no aparece en `colab sessions`."
            )

    if args.command == "reserve":
        rc, out, info = run_remote(REMOTE_AGENT, session, {"action": "status"}, colab, timeout=120)
        if not info or not info.get("ok") or not info.get("gpu_name"):
            raise ToolError((info or {}).get("gpu_error") or remote_failure(info, out, rc))
        emit("GPU_INFO=" + json.dumps(info))
        return 0

    token_uploaded = False
    token_path = ""
    bootstrap_succeeded = False
    try:
        if needs_hf_token and hf_token:
            step("Enviando el token de Hugging Face a la VM para la descarga...")
            uploaded_path = _upload_hf_token(colab, session, hf_token)
            token_path = (uploaded_path if isinstance(uploaded_path, str) and uploaded_path
                          else REMOTE_HF_TOKEN_FILE)
            token_uploaded = True

        # Si cambiamos de sesion, no dejar una credencial huerfana en el llavero.
        old_credential = previous.get("credential")
        orphaned_credentials = []
        if old_credential and previous.get("session") != session:
            ok_del, err = _keyring_delete(old_credential)
            if not ok_del:
                warn(f"No se pudo borrar la credencial anterior del llavero: {err}")
                orphaned_credentials.append(old_credential)

        if opts["drive"]:
            step("Montando Google Drive. Autoriza el acceso solo si confías en esta VM.")
            rc,_=run_stream(colab_command(colab,"drivemount","-s",session),env=colab_env(),timeout=DRIVE_TIMEOUT)
            if rc:
                raise ToolError("No se pudo montar Drive. Desactiva la caché y vuelve a instalar.")

        state = _provisional_state(opts, previous)
        # Lo que heredara el proximo `up` de esta sesion si no se indica nada.
        state.update(drive=opts["drive"], client=opts["client"], configure=opts["configure"])
        secure = secure_requested
        prev_same = isinstance(previous, dict) and previous.get("session") == session
        exposure_changed = False
        if prev_same:
            prev_pref = previous.get("tunnel_pref") or previous.get("tunnel_mode") or "auto"
            prev_mode = previous.get("tunnel_mode")
            if prev_pref != opts["tunnel"]:
                exposure_changed = True
            if opts["tunnel"] in ("ssh", "cloudflared") and prev_mode and prev_mode != opts["tunnel"]:
                exposure_changed = True
        transitioning_from_public = (
            opts["tunnel"] in ("auto", "ssh") and (
                previous.get("tunnel_mode") == "cloudflared"
                or _is_trycloudflare_url(previous.get("tunnel_url") or "")
            )
        )
        # La clave se rota con VM nueva, sin credencial previa, cambio de
        # exposicion o transicion desde un tunel publico; un reintento --secure
        # sobre la misma VM conserva la clave y permite reutilizar el servidor.
        rotate_key = bool(opts["tunnel"] == "cloudflared" or transitioning_from_public
                          or (secure and (new_vm or not (prev_same and previous.get("api_key"))
                                          or exposure_changed)))
        if secure:
            state.update(secure=True, active=False, tunnel_url=None,
                         configured=opts["configure"], chat_ok=False, tools_ok=False, vision_ok=False)
        else:
            state.update(active=False, tunnel_url=None, chat_ok=False, tools_ok=False)
            state["secure"] = False
            stale_credential = state.pop("credential", None)
            if stale_credential:
                ok_del, err = _keyring_delete(stale_credential)
                if not ok_del:
                    warn(f"No se pudo borrar la credencial anterior del llavero: {err}")
                    state["credential"] = stale_credential
        if new_vm or not prev_same or not previous.get("session_started_at"):
            state["session_started_at"] = time.time()
        had_started = bool(prev_same and previous.get("session_started_at"))
        if identity:
            state["identity"] = str(identity)
        if orphaned_credentials:
            existing_orphans = list(state.get("orphaned_credentials") or [])
            for credential_id in orphaned_credentials:
                if credential_id not in existing_orphans:
                    existing_orphans.append(credential_id)
            state["orphaned_credentials"] = existing_orphans
        state["gpu_grabbed"] = sessions.get(session, {}).get("hardware") or opts["gpu"]
        if secure:
            # No guardar aun la clave provisional en el llavero ni en claro en
            # state.json: se conserva el estado secure sin api_key y la referencia
            # de credencial anterior hasta que el bootstrap devuelva la clave real.
            provisional = dict(state)
            if (not rotate_key and prev_same and not previous.get("secure")
                    and previous.get("api_key")):
                # Migracion de una clave local a --secure: conservar la clave
                # existente en disco hasta que el bootstrap la confirme.
                provisional["secure"] = False
                provisional["secure_pending"] = True
                provisional["api_key"] = previous["api_key"]
                save_state(provisional)
            else:
                provisional.pop("api_key", None)
                save_state(provisional)
        else:
            save_state(state)

        # 3) Bootstrap remoto (llama.cpp + GGUF + llama-server).
        tunnel_param = opts["tunnel"]
        if tunnel_param == "auto":
            tunnel_param = "ssh"  # el bootstrap no levanta cloudflared; se decide despues
        params = {
            "action": "bootstrap",
            "drive": opts["drive"],
            "repo": opts["repo"],
            "model_file": opts["model_file"],
            "mmproj_file": opts["mmproj_file"],
            "alias": opts["alias"],
            "context": opts["context_requested"],
            "output": opts["output"],
            "port": opts["remote_port"],
            "rotate_key": rotate_key,
            "llama_tag": opts["llama_tag"],
            "tunnel_mode": tunnel_param,
            "restart": opts["restart"],
            "backend": opts.get("backend", "llamacpp"),
            "format": opts.get("format", "gguf"),
            "architecture": opts.get("architecture", ""),
            "model_type": opts.get("model_type", ""),
            "model_files": opts.get("model_files", []),
            "model_sizes": opts.get("model_sizes", []),
            "model_hashes": opts.get("model_hashes", []),
            "kv_kib": opts.get("kv_kib", UNKNOWN_KV_KIB),
            "kv_known": opts.get("kv_known", False),
            "kv_cache": opts.get("kv_cache", "auto"),
            "cpu_offload": bool(opts.get("cpu_offload", False)),
            "kv_full_kib": opts.get("kv_full_kib", 0),
            "kv_sliding_kib": opts.get("kv_sliding_kib", 0),
            "kv_window": opts.get("kv_window", 0),
            "projection_gib": opts.get("projection_gib", 0),
            "context_limit": opts.get("context_limit", 0),
            "download_gib": opts.get("download_gib", 0),
            "size_gib": opts.get("size_gib") or getattr(args, "size_gib", None),
            "reasoning": opts.get("reasoning", False),
            "reasoning_parser": opts.get("reasoning_parser", ""),
            "temperature": opts.get("temperature"),
            "top_p": opts.get("top_p"),
            "top_k": opts.get("top_k"),
            "min_p": opts.get("min_p"),
        }
        if (previous.get("session") == session and previous.get("remote_instance_id")
                and not rotate_key and not opts.get("restart")):
            params["_expected_instance_id"] = previous.get("remote_instance_id")
        if needs_hf_token:
            # El token se subio antes como archivo temporal unico; solo pasamos su ruta.
            params["hf_token_file"] = token_path or REMOTE_HF_TOKEN_FILE
        emit("")
        motor = {"llamacpp": "llama.cpp + modelo GGUF",
                 "vllm": "vLLM + modelo Safetensors",
                 "vllm-mistral-fork": "vLLM (fork Mistral) + modelo Safetensors"}.get(
                     opts.get("backend"), "modelo")
        step(f"Preparando la VM de Colab ({motor})...")
        step("Esto puede tardar varios minutos la primera vez.")
        rc, out, res = run_remote(REMOTE_AGENT, session, params, colab, timeout=0, echo=True)
        bootstrap_succeeded = isinstance(res, dict) and bool(res.get("ok"))
    finally:
        if token_uploaded and not bootstrap_succeeded:
            try:
                if not _cleanup_remote_hf_token(colab, session, token_path):
                    warn("No se pudo confirmar el borrado del token HF temporal en la VM.")
            except Exception as exc:
                warn(f"No se pudo borrar el token HF temporal en la VM: {exc}")
    if not isinstance(res, dict) or not res.get("ok"):
        detail = remote_failure(res, out, rc)
        extra = ""
        if transitioning_from_public:
            extra = ("\nEl tunel cloudflared anterior puede seguir activo; si no se pudo "
                     "detener, su URL publica puede seguir viva. Revisa `colab-t3 down`.")
        raise ToolError(
            "Fallo la preparacion remota: " + detail
            + f"\nLa sesion '{session}' sigue activa (si no la necesitas: colab-t3 down). "
              "Puedes reintentar `colab-t3 up` (no repite los archivos ya descargados) o ver logs con `colab-t3 logs`."
            + extra
        )

    context = int(res.get("context") or 0)
    output = int(res.get("output") or opts["output"])
    if output >= context and context > 0:
        output = max(1024, context // 2)
    served_id = str(res.get("served_model_id") or opts["alias"])
    if res.get("api_key"):
        opts["api_key"] = str(res["api_key"])
    state["api_key"] = opts["api_key"]
    if secure_requested:
        state["secure"] = True
    if not new_vm and res.get("uptime_seconds"):
        try:
            vm_start = time.time() - float(res["uptime_seconds"])
            # Una marca mucho mas vieja que la VM es de una sesion anterior.
            if not had_started or float(state.get("session_started_at") or 0) < vm_start - 600:
                state["session_started_at"] = vm_start
        except (TypeError, ValueError):
            pass
    state.update({
        "gpu_name": res.get("gpu_name") or state.get("gpu_grabbed"),
        "vram_gib": res.get("vram_gib"),
        "driver": res.get("driver"),
        "context": context,
        "output": output,
        "resolved_model_id": served_id,
        "remote_vram_mib": res.get("vram_gib"),
        "remote_instance_id": res.get("instance_id"),
        "remote_config_hash": res.get("config_hash"),
        "updated_at": _utc_now(),
    })
    if res.get("reused"):
        ok("El servidor remoto ya estaba levantado con esta configuracion; se reutiliza.")
    # Bootstrap confirmado: aqui (y no antes) se guarda la credencial segura.
    save_state(state)

    # 4) Tunel local (SSH) o publico con API key (cloudflared).
    emit("")
    base_url = None
    tunnel_mode = None
    if opts["tunnel"] in ("auto", "ssh"):
        try:
            base_url, tunnel_pid = open_ssh_tunnel(
                state, colab, session, identity, opts["local_port"], opts["remote_port"],
                opts["api_key"], served_id, force_ssh=opts.get("force_ssh", False),
            )
            state["tunnel_pid"] = tunnel_pid
            state["tunnel_mode"] = "ssh"
            state["tunnel_url"] = base_url
            tunnel_mode = "ssh"
        except ToolError as exc:
            state["tunnel_pid"] = None
            state.pop("tunnel_identity", None)
            save_state(state)
            if opts["tunnel"] == "ssh":
                raise ToolError(
                    str(exc)
                    + "\nEl servidor remoto sigue activo. Puedes reintentar con "
                      "`colab-t3 up --tunnel cloudflared` o parar con `colab-t3 down`."
                )
            # `auto` ya no cae en silencio a una URL publica: hay que pedirlo.
            raise ToolError(
                str(exc)
                + "\nEl tunel SSH no esta disponible y `--tunnel auto` no abre una URL "
                  "publica sin permiso. El servidor remoto sigue activo; si aceptas "
                  "exponerlo con Cloudflare, repite con `--tunnel cloudflared` o para "
                  "con `colab-t3 down`."
            )

    if base_url is None:
        # Si cambiamos de SSH a cloudflared, cerramos cualquier tunel SSH viejo.
        if state.get("tunnel_pid"):
            stop_local_tunnel(state, session=session)
            save_state(state)
        step("Abriendo tunel Cloudflare hacia el servidor del modelo...")
        rc2, out2, res2 = run_remote(
            REMOTE_AGENT, session,
            {"action": "cloudflared",
             "_expected_instance_id": state.get("remote_instance_id"),
             "_expected_config_hash": state.get("remote_config_hash")},
            colab, timeout=660, echo=True)
        if not isinstance(res2, dict) or not res2.get("ok"):
            save_state(state)
            raise ToolError(
                "No se pudo abrir el tunel cloudflared: " + remote_failure(res2, out2, rc2)
                + f"\nLa sesion '{session}' sigue activa; usa `colab-t3 logs` o `colab-t3 down`."
            )
        if (state.get("remote_instance_id") and
                res2.get("instance_id") != state.get("remote_instance_id")) or (
                state.get("remote_config_hash") and
                res2.get("config_hash") != state.get("remote_config_hash")):
            save_state(state)
            raise ToolError(
                "El tunel cloudflared no pertenece a la instancia esperada; no se reutiliza. "
                "Si reiniciaste la VM, repite con `colab-t3 up --restart`.")
        tunnel_root = res2.get("tunnel_url")
        if not isinstance(tunnel_root, str) or not _is_trycloudflare_url(tunnel_root):
            save_state(state)
            raise ToolError("cloudflared devolvio una URL de tunel no permitida.")
        base_url = tunnel_root.rstrip("/") + "/v1"
        step("Esperando a que el tunel publico responda...")
        check = wait_endpoint(base_url, opts["api_key"], served_id, timeout=60, interval=3)
        if not check["ok"]:
            save_state(state)
            raise ToolError(
                f"El tunel cloudflared no respondio correctamente ({check['detail'] or check['models_status']}). "
                "Reintenta `colab-t3 up` o revisa `colab-t3 logs`; la sesion sigue activa."
            )
        state["tunnel_pid"] = None
        state.pop("tunnel_identity", None)
        state["tunnel_mode"] = "cloudflared"
        state["tunnel_url"] = base_url
        tunnel_mode = "cloudflared"
        ok(f"Tunel Cloudflare activo: {base_url}")

    state["tunnel_url"] = base_url
    state["tunnel_mode"] = tunnel_mode
    save_state(state)

    # 5) Verificacion de extremo a extremo.
    emit("")
    check = check_endpoint(base_url, opts["api_key"], served_id, timeout=10)
    if not check["ok"]:
        _mark_up_failed(state)
        raise ToolError(
            f"El endpoint {base_url} no paso la comprobacion final "
            f"(health={check['health_status']}, models={check['models_status']}): {check['detail']}"
        )
    ok(f"Endpoint operativo: {base_url}  |  modelos: {', '.join(check['models'])}")
    # En GGUF la vision exige proyector mmproj: un --vision manual sin mmproj
    # no debe lanzar un smoke de imagen condenado a fallar. En Safetensors el
    # motor declara vision por arquitectura/config sin mmproj.
    has_vision_contract = bool(
        state.get("mmproj_file")
        or (state.get("vision") and state.get("format") != "gguf"))
    if opts["smoke"]:
        step("Probando una peticion de chat minima (smoke test)...")
        vision_report = {}
        good, detail = smoke_chat(base_url, opts["api_key"], served_id,
                                  backend=opts.get("backend", "llamacpp"),
                                  has_vision=has_vision_contract,
                                  vision_report=vision_report)
        if not good:
            _mark_up_failed(state)
            raise ToolError(
                "El modelo aparece en /v1/models pero fallo la peticion de chat: "
                + detail
                + "\nLa sesion y el tunel siguen activos. Revisa `colab-t3 logs`, "
                  "o prueba `colab-t3 up --no-smoke` para saltar esta prueba."
            )
        state["chat_ok"]=True
        if has_vision_contract and vision_report.get("ok") is False:
            state["vision_ok"] = False
            warn("La prueba de vision fallo ("
                 + str(vision_report.get("detail") or "sin detalle")
                 + "); se continua en modo texto sin anunciar vision.")
        else:
            state["vision_ok"] = has_vision_contract
        ok("Smoke test correcto (" + detail + ").")
    else:
        state["chat_ok"] = False
        state["vision_ok"] = False
        emit("[--] Smoke test omitido (--no-smoke).")

    tools_supported = res.get("tools_supported", True) is not False
    state["tools_supported"] = tools_supported
    if not tools_supported:
        state["tools_ok"] = False
    if getattr(args, "test_tools", False):
        if tools_supported:
            step("Validando herramientas...")
            state["tools_ok"] = test_tools(base_url, opts["api_key"], served_id)
            emit("TOOLS=" + ("ok" if state["tools_ok"] else "unknown"))
        else:
            state["tools_ok"] = False
            emit("TOOLS=unsupported")
            warn("El motor no tiene un parser de herramientas verificado; "
                 "las herramientas quedan desactivadas.")

    # 6) Configurar OpenCode.
    if opts["configure"]:
        emit("")
        try:
            _save_opencode(state, base_url=base_url, context=context, output=output, served_model_id=served_id)
            state["configured"] = True
        except BaseException:
            _mark_up_failed(state)
            raise
    else:
        state["configured"] = False
        emit("[--] Configuracion de OpenCode omitida (--no-configure).")

    state["updated_at"] = _utc_now()
    state["active"] = True
    save_state(state)
    if opts["configure"] and state.get("client")=="OpenCode":
        ok("OpenCode: opencode run -m "+state["provider"]+"/"+state["alias"]+' "Calcula 17 por 3"')
    elif opts["configure"]:
        print_t3_instructions(state)
    else:
        ok(f"API disponible en {base_url} | modelo {served_id}")
    return 0


def cmd_up(args):
    with operation_lock():
        return _cmd_up_locked(args)


def _resolve_opencode_config_path(state, explicit=None, announce=True):
    if explicit:
        return Path(explicit).expanduser()
    saved = state.get("opencode_config") if isinstance(state, dict) else None
    if saved and _valid_saved_opencode_config(saved):
        return Path(saved).expanduser()
    if saved and announce:
        warn("La ruta guardada de opencode_config no es valida; se usa la configuracion por defecto.")
    return Path(default_opencode_config()).expanduser()


def cmd_configure(args):
    with operation_lock():
        state = load_state()
        if not state or not state.get("tunnel_url"):
            raise ToolError("No hay ningun endpoint guardado. Ejecuta `colab-t3 up` primero.")
        if state.get("credential_error"):
            # Sin la clave se escribiria apiKey nula sobre una configuracion valida.
            raise ToolError(f"Llavero: {state['credential_error']}")
        if not _trusted_endpoint_url(state["tunnel_url"]):
            raise ToolError("El endpoint guardado no es una URL permitida.")
        if args.opencode_config:
            state["opencode_config"] = str(Path(args.opencode_config).expanduser())
        else:
            state["opencode_config"] = str(_resolve_opencode_config_path(state))
        _save_opencode(
            state,
            base_url=state["tunnel_url"],
            context=_state_int(state.get("context"), 0) or 0,
            output=_state_int(state.get("output"), DEFAULT_OUTPUT) or DEFAULT_OUTPUT,
            served_model_id=state.get("resolved_model_id") or state.get("alias"),
        )
        # Pedirlo a mano anula un --no-configure anterior para los proximos `up`.
        state["configured"] = state["configure"] = True
        save_state(state)
        return 0


def cmd_status(args):
    state = load_state()
    session = args.session or state.get("session") or DEFAULT_SESSION
    emit("== colab-t3 status ==")
    if state.get("credential_error"):
        warn(f"Llavero: {state['credential_error']}")
    orphans = state.get("orphaned_credentials")
    if isinstance(orphans, list) and orphans:
        warn("Credenciales huerfanas en el llavero: " + ", ".join(map(str, orphans)))
    # El endpoint guardado es de su sesion, no de la pedida con --session.
    other = bool(state.get("session")) and session != state.get("session")
    if not state or other or not state.get("tunnel_url"):
        sessions = get_sessions(ensure_colab_cli())
        if session in sessions:
            ok(f"Sesion activa: {session}. Aun no hay un tunel configurado.")
        else:
            emit(f"No aparece la sesion {session} en Colab.")
        return 0
    model_id = state.get("resolved_model_id") or state.get("alias")
    emit(f"Sesion:        {session}")
    emit(f"Proveedor:     {state.get('provider')}/{state.get('alias')}  (modelID: {model_id})")
    emit(f"Endpoint:      {state.get('tunnel_url') or '(sin tunel)'}")
    emit(f"Modo tunel:    {state.get('tunnel_mode') or '?'}")
    emit(f"GPU:           {state.get('gpu_name') or state.get('gpu')} ({state.get('vram_gib') or '?'} GiB)")
    emit(f"Motor:         {state.get('backend') or 'llamacpp'} ({state.get('format') or 'gguf'})")
    emit(f"Contexto:      {state.get('context') or '?'}  |  salida max: {state.get('output')}")
    emit(f"Actualizado:   {state.get('updated_at') or '?'}")
    emit("")

    url = state.get("tunnel_url")
    if url:
        check = check_endpoint(url, state.get("api_key"), model_id, timeout=8)
        if check["ok"]:
            ok(f"Endpoint responde y el modelo esta disponible: {', '.join(check['models'])}")
        else:
            warn(
                "El endpoint no responde o el modelo no esta disponible "
                f"(health={check['health_status']}, models={check['models_status']})."
            )
            emit("     Si la sesion ya no existe: `colab-t3 down` y luego `colab-t3 up`.")
    if state.get("tunnel_mode") == "ssh" and state.get("tunnel_pid"):
        alive = _is_ssh_pid(state["tunnel_pid"], session=session,
                            expected=state.get("tunnel_identity"))
        emit(f"Tunel SSH:     {'activo' if alive else 'detenido'} (PID {state['tunnel_pid']})")

    cfg_path = _resolve_opencode_config_path(state, announce=False)
    try:
        doc = load_opencode_doc(cfg_path)
        provider = (doc.get("providers") or {}).get(state.get("provider"))
        if not isinstance(provider, dict):
            warn(f"OpenCode no tiene el proveedor '{state.get('provider')}' en {cfg_path}. Ejecuta `colab-t3 configure`.")
        else:
            current_url = (provider.get("settings") or {}).get("baseURL")
            if current_url == url:
                ok(f"OpenCode configurado en {cfg_path}")
            else:
                warn(
                    f"OpenCode apunta a {current_url!r} en vez de {url!r}. "
                    "Ejecuta `colab-t3 configure`."
                )
    except ToolError as exc:
        warn(str(exc))
    return 0


def cmd_logs(args):
    lines = int(args.lines)
    if not 1 <= lines <= MAX_LOG_LINES:
        raise ToolError(f"--lines debe estar entre 1 y {MAX_LOG_LINES}.")
    colab = ensure_colab_cli()
    state = load_state()
    session = args.session or state.get("session") or DEFAULT_SESSION
    step(f"Leyendo logs remotos de la sesion '{session}'...")
    rc, out, res = run_remote(
        REMOTE_AGENT, session, {"action": "logs", "lines": lines}, colab, timeout=120, echo=True
    )
    if not isinstance(res, dict) or not res.get("ok"):
        raise ToolError("No se pudieron leer los logs remotos: " + remote_failure(res, out, rc))
    return 0


def _refresh_opencode_after_reconnect(state, base_url):
    """Re-guarda OpenCode tras reconnect, aunque la URL del tunel no cambie."""
    configured = state.get("configured")
    if configured is False:
        return
    if configured is not True:
        # Estados de versiones anteriores: solo si tienen datos completos de OpenCode.
        required = ("opencode_config", "provider", "display_name", "alias", "api_key")
        if not all(state.get(key) for key in required) or state.get("context") is None:
            return
    context = _state_int(state.get("context"), 0) or 0
    output = _state_int(state.get("output"), DEFAULT_OUTPUT) or DEFAULT_OUTPUT
    try:
        _save_opencode(
            state,
            base_url=base_url,
            context=context,
            output=output,
            served_model_id=state.get("resolved_model_id") or state.get("alias"),
        )
    except Exception as exc:
        raise ToolError(
            f"El tunel se recupero en {base_url}, pero no se pudo actualizar OpenCode: {exc}. "
            "Reintenta `colab-t3 reconnect` o ejecuta `colab-t3 configure`.")


def cmd_reconnect(args):
    with operation_lock():
        state = load_state()
        mode = state.get("tunnel_mode")
        if not state.get("active") or not state.get("api_key") or mode not in ("ssh", "cloudflared"):
            raise ToolError("Sin conexión recuperable. Vuelve a seleccionar la GPU y el modelo.")
        colab = ensure_colab_cli()
        session = state["session"]
        if session not in get_sessions(colab):
            raise ToolError("La VM ya no está disponible.")
        model_id = state.get("resolved_model_id") or state.get("alias")
        if mode == "ssh":
            identity = ensure_ssh_identity(state.get("identity") or None)
            url, pid = open_ssh_tunnel(state, colab, session, Path(identity),
                state["local_port"], state["remote_port"], state["api_key"], model_id)
            # Refrescar OpenCode antes de persistir la URL nueva: si falla, el
            # estado conserva old_url y un reconnect posterior lo reintenta.
            # Se repite aunque la URL no cambie para curar configuraciones rotas.
            _refresh_opencode_after_reconnect(state, url)
            state.update(tunnel_url=url, tunnel_mode="ssh", tunnel_pid=pid, updated_at=_utc_now())
            save_state(state)
            ok("Túnel SSH comprobado.")
            return 0
        rc, out, res = run_remote(
            REMOTE_AGENT, session,
            {"action": "cloudflared",
             "_expected_instance_id": state.get("remote_instance_id"),
             "_expected_config_hash": state.get("remote_config_hash")},
            colab, timeout=660, echo=False)
        if not isinstance(res, dict) or not res.get("ok") or not res.get("tunnel_url"):
            raise ToolError("No se pudo recuperar el túnel Cloudflare: " + remote_failure(res, out, rc))
        if (state.get("remote_instance_id") and
                res.get("instance_id") != state.get("remote_instance_id")) or (
                state.get("remote_config_hash") and
                res.get("config_hash") != state.get("remote_config_hash")):
            raise ToolError(
                "El túnel cloudflared no pertenece a la instancia esperada; no se reutiliza.")
        tunnel_root = res.get("tunnel_url")
        if not isinstance(tunnel_root, str) or not _is_trycloudflare_url(tunnel_root):
            raise ToolError("cloudflared devolvió una URL de túnel no permitida.")
        base_url = tunnel_root.rstrip("/") + "/v1"
        check = wait_endpoint(base_url, state["api_key"], model_id, timeout=60, interval=3)
        if not check["ok"]:
            raise ToolError(
                f"El túnel Cloudflare no respondió correctamente ({check['detail'] or check['models_status']}).")
        # Re-guardar siempre: tambien si la URL no cambio, para reparar OpenCode.
        _refresh_opencode_after_reconnect(state, base_url)
        state.update(tunnel_url=base_url, tunnel_mode="cloudflared", tunnel_pid=None,
                     updated_at=_utc_now())
        state.pop("tunnel_identity", None)
        save_state(state)
        ok(f"Túnel Cloudflare comprobado: {base_url}")
        return 0


STOP_CONFIRMED = "confirmed"
STOP_ALREADY_GONE = "already-gone"
STOP_UNCONFIRMED = "unconfirmed"


def _classify_colab_stop(colab, session):
    """Devuelve (estado, detalle) tras intentar `colab stop`.

    confirmed: rc 0. already-gone: fallo/timeout y `colab sessions` avisa
    explicitamente de que no quedan sesiones activas. unconfirmed: fallo/timeout
    y la sesion sigue activa o no se pudo verificar con un marcador explicito.
    """
    if not colab.exists():
        return STOP_UNCONFIRMED, "Sin cliente de Colab; no se pudo confirmar la parada."
    try:
        rc, out = run_stream(colab_command(colab, "stop", "-s", session),
                             env=colab_env(), echo=True, timeout=STOP_TIMEOUT)
    except Exception as exc:
        rc, out = 124, str(exc)
    if rc == 0:
        return STOP_CONFIRMED, ""
    timed_out = rc == 124 or "Tiempo de espera agotado" in str(out or "")
    motivo = ("agoto el tiempo" if timed_out else "fallo")
    try:
        sessions, sessions_out = get_sessions_with_output(colab, echo=False)
    except Exception as exc:
        return STOP_UNCONFIRMED, (
            f"`colab stop` {motivo} y no se pudo consultar `colab sessions` "
            f"para confirmar si la sesion '{session}' sigue activa: {exc}")
    if session in sessions:
        return STOP_UNCONFIRMED, (
            f"`colab stop` {motivo} y la sesion '{session}' sigue activa en Colab.")
    if not sessions_confirm_empty(sessions_out):
        return STOP_UNCONFIRMED, (
            f"`colab stop` {motivo} y `colab sessions` no confirmo explicitamente "
            f"que la sesion '{session}' ya no exista; se conserva la recuperacion.")
    return STOP_ALREADY_GONE, ""


def cmd_down(args):
    with operation_lock():
        state = load_state()
        if state.get("orphaned_credentials"):
            _cleanup_orphaned_credentials(state)
        session = args.session or state.get("session") or DEFAULT_SESSION
        emit(f"== colab-t3 down  (sesion: {session}) ==")
        colab = colab_exe()
        if colab.exists():
            step(f"Deteniendo la sesion '{session}' en Colab (libera la GPU)...")
        stop_status, stop_detail = _classify_colab_stop(colab, session)

        if stop_status == STOP_UNCONFIRMED:
            if session != state.get("session"):
                raise ToolError(stop_detail or "No se pudo confirmar la parada de la sesion.")
            # La VM puede seguir facturando: no destruir credencial, proveedor
            # de OpenCode ni estado recuperable. Dejar reconnect/down posibles.
            changed = False
            if (state.get("api_key") and state.get("tunnel_mode") in ("ssh", "cloudflared")
                    and not state.get("active")):
                state["active"] = True
                changed = True
            if changed:
                state["updated_at"] = _utc_now()
                try:
                    save_state(state, persist_secret=False)
                except Exception as exc:
                    warn(str(exc))
            raise ToolError(
                (stop_detail or "`colab stop` no confirmo la parada.")
                + "\nSe conservan la credencial, la configuracion de OpenCode y la conexion "
                  "local para no perder la recuperacion. Reintenta `colab-t3 down` o "
                  "recupera el tunel con `colab-t3 reconnect`.")

        if session != state.get("session"):
            if stop_status == STOP_ALREADY_GONE:
                warn(f"La sesion '{session}' ya no existia en Colab.")
            else:
                ok("Sesion de Colab detenida.")
            return 0

        if stop_status == STOP_CONFIRMED:
            ok("Sesion de Colab detenida.")
        else:
            warn("La sesion ya no existia en Colab; se limpia la conexion local.")

        # Parada confirmada o sesion ya inexistente: limpieza local completa.
        tunnel_stopped = stop_local_tunnel(state, session=state.get("session"))
        cfg_path = None
        if (args.remove_config and state.get("provider")) or state.get("secure"):
            cfg_path = _resolve_opencode_config_path(state)
        if args.remove_config and state.get("provider"):
            try:
                changed, _backup = update_opencode_provider(
                    cfg_path, state["provider"], None, backup_enabled=False)
                if changed:
                    ok(f"Proveedor '{state['provider']}' eliminado de {cfg_path}")
                else:
                    emit("[--] El proveedor no estaba en la configuracion de OpenCode.")
            except ToolError as exc:
                warn(str(exc))
        if state.get("secure"):
            cfg_value = state.get("opencode_config")
            path = cfg_path
            if state.get("configured"):
                try:
                    doc = load_opencode_doc(path)
                    providers = doc.get("providers") if isinstance(doc.get("providers"), dict) else {}
                    entry = providers.get(state.get("provider"), {})
                    settings = entry.get("settings") if isinstance(entry, dict) else {}
                    if (state.get("api_key") and isinstance(settings, dict)
                            and settings.get("apiKey") == state["api_key"]):
                        update_opencode_provider(path, state["provider"], None, backup_enabled=False)
                        reload_opencode_service()
                except (OSError, ToolError) as exc:
                    warn(str(exc))
            if state.get("configured") or cfg_value:
                remove_opencode_backup(path)
            ok_del, err = _keyring_delete(session)
            if not ok_del:
                warn("No se pudo borrar la credencial del llavero; se conserva la referencia. "
                     + (err or "Comprueba el llavero del sistema."))
                state["credential"] = state.get("credential") or session
                state.pop("api_key", None)
            else:
                state.pop("credential", None)
                state.pop("api_key", None)
        state.update({"tunnel_url": None, "active": False, "updated_at": _utc_now()})
        # La proxima VM con este nombre no debe heredar la antiguedad de esta.
        state.pop("session_started_at", None)
        if tunnel_stopped:
            state["tunnel_pid"] = None
            state.pop("tunnel_identity", None)
        save_state(state)
        emit("")
        ok("Listo. La GPU ya no deberia estar consumiendo unidades.")
        emit("Si T3 Code tiene un hilo usando este modelo, cambia el hilo a otro modelo o actualiza proveedores.")
        return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _catalog_model(repo, model_file, quant, fallback=True):
    """Modelo GGUF del catalogo local que coincide con repo/archivo.

    Con `fallback=False` exige coincidencia exacta del archivo: un perfil no
    puede prestar su tamano/KV a otro quant o archivo distinto del repo.
    """
    try:
        import models
        first = None
        for model in models.catalog(quant or DEFAULT_QUANT):
            if model.format != "gguf" or model.repo != repo:
                continue
            if model_file in (model.file, *model.files):
                return model
            if first is None:
                first = model
        return first if fallback else None
    except Exception:
        return None


def _infer_gated(repo, model_file, quant, fmt="gguf", catalog_model=None):
    """Deduce si el repo es gated desde el catalogo local o la API de HF."""
    model = catalog_model
    if model is None:
        try:
            import models
            if fmt == "safetensors":
                model = next((m for m in models.safetensors_catalog()
                              if m.repo == repo), None)
            else:
                model = _catalog_model(repo, model_file, quant, fallback=True)
        except Exception:
            model = None
    if model is not None:
        return bool(getattr(model, "gated", False))
    if str(os.environ.get("BRIDGE_OFFLINE") or "").strip().lower() in (
            "1", "true", "yes", "on"):
        return False
    try:
        import models
        data = models.hf_json("/" + repo)
    except Exception:
        return False
    return isinstance(data, dict) and data.get("gated") in (True, "auto", "manual")


def _catalog_context_limit(repo, model_file, quant):
    """Limite de contexto declarado en el catalogo local para un GGUF conocido."""
    model = _catalog_model(repo, model_file, quant, fallback=True)
    try:
        return int(model.limit or 0) if model is not None else 0
    except (TypeError, ValueError):
        return 0


def _secure_remote_hf_token(colab, session, token_path):
    rc, out, res = run_remote(
        REMOTE_AGENT, session,
        {"action": "secure_hf_token", "hf_token_file": token_path},
        colab, timeout=60, echo=False)
    return (isinstance(res, dict) and res.get("ok") is True
            and res.get("secured") is True and not res.get("error"))


def _cleanup_remote_hf_token(colab, session, token_path=""):
    """Pide al agente borrar solo el archivo temporal unico de este `up`."""
    params = {"action": "cleanup_hf_token"}
    if token_path:
        params["hf_token_file"] = token_path
    rc, out, res = run_remote(
        REMOTE_AGENT, session, params,
        colab, timeout=60, echo=False)
    return isinstance(res, dict) and res.get("ok") and not res.get("error")


def add_up_arguments(parser):
    parser.add_argument("--session", default=None, help=f"Nombre de la sesion de Colab (por defecto {DEFAULT_SESSION}).")
    parser.add_argument("--gpu", "--gpus", dest="gpu", default=None,
                        help=("GPU o lista ordenada separada por comas; alias 'premium' = A100,H100,G4 "
                              f"(por defecto {DEFAULT_GPU})."))
    parser.add_argument("--every", type=int, default=None,
                        help=f"Segundos base entre reintentos de colab-grab (min. {MIN_EVERY}, por defecto {DEFAULT_EVERY}; se suma hasta un 50 % aleatorio).")
    parser.add_argument("--max-wait", default=None, help="Tiempo maximo esperando GPU: 30m, 2h, 5400s (por defecto 3h).")
    parser.add_argument("--high-mem", action="store_true", help="Pasar --high-mem a colab new (requiere entitlement).")
    parser.add_argument("--fallback", action="store_true",
                        help="Si la GPU pedida no esta disponible, probar otras GPUs compatibles en orden.")
    parser.add_argument("--repo", default=None, help=f"Repo en Hugging Face, GGUF o Safetensors (por defecto {DEFAULT_REPO}).")
    parser.add_argument("--backend", default=None,
                        choices=("auto", "llamacpp", "vllm", "vllm-mistral-fork"),
                        help="Motor de inferencia (por defecto auto segun formato/arquitectura).")
    parser.add_argument("--format", default=None, choices=("gguf", "safetensors"),
                        help="Formato del modelo (por defecto gguf; safetensors si --model-files no es GGUF).")
    parser.add_argument("--architecture", default=None,
                        help="Arquitectura declarada en config.json (modelos Safetensors).")
    parser.add_argument("--model-type", dest="model_type", default=None,
                        help="model_type de config.json o metadatos GGUF (p. ej. qwen3, llama).")
    parser.add_argument("--model-files", default=None,
                        help="Shards GGUF o archivos Safetensors/configuracion, separados por comas.")
    parser.add_argument("--model-sizes", default=None,
                        help="Tamano esperado en bytes de cada archivo de --model-files, separado por comas.")
    parser.add_argument("--model-hashes", default=None,
                        help="SHA-256 esperado (LFS OID) de cada archivo, separado por comas.")
    parser.add_argument("--kv-kib", type=int, default=None,
                        help="Coste estimado de KV cache en KiB por token (GGUF y Safetensors).")
    parser.add_argument("--kv-unknown", action="store_true",
                        help="Marcar la KV como desconocida (512 KiB/token conservadores; prioridad sobre la herencia).")
    parser.add_argument("--kv-full-kib", type=int, default=None,
                        help="KV por token de las capas full-attention (modelos sliding/hibridos).")
    parser.add_argument("--kv-sliding-kib", type=int, default=None,
                        help="KV por token de las capas sliding-window (como maximo su ventana).")
    parser.add_argument("--kv-window", type=int, default=None,
                        help="Ventana maxima en tokens de las capas sliding-window.")
    parser.add_argument("--kv-cache", dest="kv_cache", default=None,
                        choices=KV_CACHE_CHOICES,
                        help="Cuantizacion de KV cache (GGUF: q8_0/q4_0; Safetensors: fp8; defecto: la guardada para ese repo o auto).")
    parser.add_argument("--cpu-offload", dest="cpu_offload", action=argparse.BooleanOptionalAction, default=None,
                        help="Permitir offload automatico de expertos MoE a CPU/RAM en llama.cpp.")
    parser.add_argument("--projection-gib", type=float, default=None,
                        help="Tamano del proyector mmproj en GiB (reserva de VRAM en GGUF).")
    parser.add_argument("--context-limit", type=int, default=None,
                        help="Contexto maximo del modelo en tokens (GGUF y Safetensors).")
    parser.add_argument("--download-gib", type=float, default=None,
                        help="Descarga total estimada en GiB, incluidos shards adicionales.")
    parser.add_argument("--vision", action=argparse.BooleanOptionalAction, default=None,
                        help="El modelo Safetensors acepta imagenes.")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Temperatura de muestreo recomendada por el perfil del modelo.")
    parser.add_argument("--top-p", dest="top_p", type=float, default=None,
                        help="top_p de muestreo recomendado por el perfil del modelo.")
    parser.add_argument("--top-k", dest="top_k", type=int, default=None,
                        help="top_k de muestreo recomendado (llama-server).")
    parser.add_argument("--min-p", dest="min_p", type=float, default=None,
                        help="min_p de muestreo recomendado por el perfil del modelo.")
    parser.add_argument("--reasoning", action=argparse.BooleanOptionalAction, default=None,
                        help="Declara y activa el parseo de razonamiento del modelo.")
    parser.add_argument("--reasoning-parser", dest="reasoning_parser", default=None,
                        help="Parser de razonamiento de vLLM (qwen3, openai_gptoss, deepseek_r1...).")
    parser.add_argument("--quant", default=None, help=f"Cuantizacion del repo Qwen4 (por defecto {DEFAULT_QUANT}).")
    parser.add_argument("--model-file", default=None, help=f"Archivo GGUF (por defecto {DEFAULT_MODEL_FILE}).")
    parser.add_argument("--mmproj-file", default=None, help=f"Archivo mmproj de vision (por defecto {DEFAULT_MMPROJ_FILE}).")
    parser.add_argument("--no-mmproj", action="store_true", help="No descargar/cargar el proyector de vision (menos VRAM).")
    parser.add_argument("--alias", default=None, help=f"ID del modelo servido/OpenCode (por defecto {DEFAULT_ALIAS}).")
    parser.add_argument("--provider", default=None, help=f"ID del proveedor en OpenCode (por defecto {DEFAULT_PROVIDER}).")
    parser.add_argument("--display-name", default=None, help="Nombre visible del modelo en T3 Code/OpenCode.")
    parser.add_argument("--context", type=int, default=None,
                        help="Contexto en tokens. 0 = automatico segun VRAM (A100 40GB: 32768; A100 80GB: 131072).")
    parser.add_argument("--output", type=int, default=None, help=f"Salida maxima en tokens (por defecto {DEFAULT_OUTPUT}).")
    parser.add_argument("--local-port", type=int, default=None, help=f"Puerto local del tunel SSH (por defecto {DEFAULT_LOCAL_PORT}).")
    parser.add_argument("--remote-port", type=int, default=None, help=f"Puerto del servidor en Colab (por defecto {DEFAULT_REMOTE_PORT}).")
    parser.add_argument("--tunnel", choices=("auto", "ssh", "cloudflared"), default=None,
                        help="Tipo de tunel: auto (solo SSH; no cae a URL publica), ssh o cloudflared explicito.")
    parser.add_argument("--identity", default=None, help="Clave privada SSH a usar (por defecto ~/.ssh/id_ed25519 o id_ecdsa).")
    parser.add_argument("--llama-tag", default=None, help=f"Release de llama.cpp (por defecto {DEFAULT_LLAMA_TAG}).")
    parser.add_argument("--opencode-config", default=None, help="Ruta de opencode.jsonc (por defecto ~/.config/opencode/opencode.jsonc).")
    parser.add_argument("--configure", action=argparse.BooleanOptionalAction, default=None,
                        help="Escribir (o no tocar) la configuracion de OpenCode (por defecto lo guardado en la sesion, o escribirla).")
    parser.add_argument("--no-smoke", action="store_true", help="Saltar la peticion de chat de prueba.")
    parser.add_argument("--restart", action="store_true", help="Reiniciar el servidor aunque la configuracion coincida.")
    parser.add_argument("--force-ssh", action="store_true",
                        help="Pasar --force a colab ssh (cierra sesiones SSH colgadas que causan HTTP 429).")
    parser.add_argument("--needs-hf-token", dest="needs_hf_token", action="store_true",
                        help="El modelo es gated: exige HF_TOKEN y lo envia a la VM solo para la descarga.")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="colab-t3",
        description="GPU en Google Colab (colab-grab) + llama.cpp/vLLM + OpenCode/T3 Code.",
    )
    parser.add_argument("--version", action="version", version=f"colab-t3 {VERSION}")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("up", help="Conseguir GPU, instalar/levantar el modelo, abrir tunel y configurar OpenCode.")
    add_up_arguments(p)
    p.add_argument("--existing", action="store_true", help="Exigir que la VM siga activa.")
    p.add_argument("--test-tools", action="store_true")
    p.add_argument("--size-gib", type=float)
    p.add_argument("--secure", action=argparse.BooleanOptionalAction, default=None,
                   help="Guardar la clave en el llavero del sistema (por defecto lo guardado en la sesion, o no).")
    p.add_argument("--drive", action=argparse.BooleanOptionalAction, default=None,
                   help="Usar Google Drive como cache de modelos (por defecto lo guardado en la sesion, o no).")
    p.add_argument("--client", default=None,
                   help=f"Aplicacion que usara el modelo (por defecto la guardada en la sesion, o {DEFAULT_CLIENT}).")
    p.set_defaults(func=cmd_up)
    sub.add_parser("reconnect").set_defaults(func=cmd_reconnect)
    p = sub.add_parser("reserve", help="Reservar y consultar GPU sin instalar modelos.")
    add_up_arguments(p)
    p.set_defaults(func=cmd_up)

    p = sub.add_parser("down", help="Cerrar el tunel y detener la sesion de Colab (libera la GPU).")
    p.add_argument("--session", default=None, help="Nombre de la sesion de Colab.")
    p.add_argument("--remove-config", action="store_true", help="Quitar tambien el proveedor de la configuracion de OpenCode.")
    p.set_defaults(func=cmd_down)

    p = sub.add_parser("status", help="Ver estado del tunel, endpoint y configuracion de OpenCode.")
    p.add_argument("--session", default=None)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("logs", help="Ver las ultimas lineas del log del servidor en la VM.")
    p.add_argument("--session", default=None)
    p.add_argument("--lines", type=int, default=80, help=f"Numero de lineas (1-{MAX_LOG_LINES}; por defecto 80).")
    p.set_defaults(func=cmd_logs)

    p = sub.add_parser("configure", help="Reaplicar la configuracion de OpenCode con el ultimo estado guardado.")
    p.add_argument("--opencode-config", default=None)
    p.set_defaults(func=cmd_configure)

    p = sub.add_parser("setup", help="Instalar/verificar dependencias locales (Colab CLI, colab-grab, clave SSH).")
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser("login", help="Iniciar sesion en Google Colab (flujo OAuth por codigo).")
    p.set_defaults(func=cmd_login)

    p = sub.add_parser("doctor", help="Diagnosticar prerrequisitos locales.")
    p.set_defaults(func=cmd_doctor)

    return parser


def _interrupt_on_sigterm(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    if os.name != "nt" and threading.current_thread() is threading.main_thread():
        # La UI cancela con SIGTERM: se trata como Ctrl+C para cerrar los hijos.
        signal.signal(signal.SIGTERM, _interrupt_on_sigterm)
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return int(args.func(args) or 0)
    except ToolError as exc:
        emit("", end="")
        emit("ERROR: " + str(exc))
        return 1
    except (ValueError, TypeError, KeyError, OSError) as exc:
        emit("", end="")
        emit("ERROR: " + str(exc))
        return 1
    except KeyboardInterrupt:
        emit("")
        warn("Interrumpido por el usuario.")
        return 130


if __name__ == "__main__":
    sys.exit(main())

