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
     Internet). Si se pide o falla en modo `--tunnel auto`, usa cloudflared.
  4. Registra el proveedor en la configuracion de OpenCode para que T3 Code
     pueda seleccionar el modelo.

Solo usa la biblioteca estandar de Python (3.10+; se recomienda 3.12+).
"""

import argparse
import codecs
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

try:
    import backends
except ImportError:  # ejecucion como script suelto sin el resto del paquete
    backends = None

VERSION = "1.4.9"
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
VALID_GPUS = ("T4", "L4", "G4", "H100", "A100")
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
DEFAULT_LOCAL_PORT = 18080
# En las VM de Colab el puerto 8080 lo ocupa un proceso `node` de la propia
# plataforma (comprobado en una sesion T4 real); 8090 esta libre.
DEFAULT_REMOTE_PORT = 8090
DEFAULT_OUTPUT = 16384
DEFAULT_LLAMA_TAG = "b13335"
DEFAULT_OPENCODE_MODEL = "colab/qwen4-35b-a3b-cyber"

COLAB_GRAB_REPO = "https://github.com/GodGMN/colab-grab.git"
COLAB_GRAB_RAW = "https://raw.githubusercontent.com/GodGMN/colab-grab/main/colab-grab"
COLAB_GRAB_LICENSE_RAW = "https://raw.githubusercontent.com/GodGMN/colab-grab/main/LICENSE"
COLAB_CLI_SPEC = "google-colab-cli>=0.8.1,<0.9"

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
SESSION_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+\S+\s+\|\s+Hardware:\s*(?P<hardware>[^|]+?)\s+"
    r"\|\s+Shape:\s*(?P<shape>[^|]+?)\s+\|\s+Variant:\s*(?P<variant>[^|]+?)"
    r"(?:\s+\|\s+Status:\s*(?P<status>.*?))?\s*$"
)
RESULT_RE = re.compile(r"COLAT3_RESULT=(\{.*\})\s*$")
SESSION_TIMEOUT = 60
BOOTSTRAP_IDLE_TIMEOUT = 300
DRIVE_TIMEOUT = 600
STOP_TIMEOUT = 60
STREAM_OUTPUT_LIMIT = 256 * 1024
LOCAL_TIMEOUT_GRACE = 30
TUNNEL_RETRY_ATTEMPTS = 3
GRAB_COMMAND_TIMEOUT = 180
OAUTH_WINDOW = 600.0


class ToolError(RuntimeError):
    """Error esperado con un mensaje claro para el usuario."""


# ---------------------------------------------------------------------------
# Salida y utilidades
# ---------------------------------------------------------------------------

CLI_LANG = str(os.environ.get("COLAB_T3_LANG", "es") or "es").lower()

_EN_TEXT = {
    "Solicitando": "Requesting", "no disponible para esta cuenta": "not available for this account",
    "sin capacidad": "no capacity", "Esperando disponibilidad en Colab": "Waiting for Colab capacity",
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
}

def _localize(text):
    if CLI_LANG != "en":
        return str(text)
    out = str(text)
    for source, target in _EN_TEXT.items():
        out = out.replace(source, target)
    return out

def _clean(text):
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


def run_capture(cmd, timeout=None, env=None, cwd=None):
    """Ejecuta un comando sin mostrar salida; devuelve CompletedProcess (texto).

    El proceso tiene su propio grupo/sesion para poder matar tambien a sus
    descendientes (pip, git, etc.) cuando vence el timeout.
    """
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
        stdout, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_process_tree(proc.pid)
        try:
            proc.communicate(timeout=10)
        except Exception:
            pass
        raise
    return subprocess.CompletedProcess([str(c) for c in cmd], proc.returncode, stdout or "", None)


def run_stream(cmd, env=None, cwd=None, echo=True, timeout=None, idle_timeout=None):
    """Ejecuta un comando mostrando su salida en vivo (stdin heredado).

    Se lee en bruto para poder mostrar tambien prompts sin salto de linea
    (por ejemplo el prompt de autenticacion OAuth de `colab`).
    `timeout` limita el tiempo total y `idle_timeout` el tiempo sin salida.
    La salida devuelta se conserva acotada para no crecer sin limite en memoria.
    Devuelve (returncode, salida_reciente).
    """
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
            while total[0] > STREAM_OUTPUT_LIMIT and len(chunks) > 1:
                total[0] -= len(chunks.popleft())
            while total[0] > STREAM_OUTPUT_LIMIT and chunks:
                excess = total[0] - STREAM_OUTPUT_LIMIT
                head = chunks[0]
                if len(head) <= excess:
                    total[0] -= len(head)
                    chunks.popleft()
                else:
                    chunks[0] = head[excess:]
                    total[0] -= excess

    def reader():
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
                    if echo:
                        sys.stdout.write(_clean(text))
                        sys.stdout.flush()
            tail = decoder.decode(b"", final=True)
            if tail:
                last_activity[0] = time.monotonic()
                remember(tail)
                if echo:
                    sys.stdout.write(_clean(tail))
                    sys.stdout.flush()
        except Exception:
            pass

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    started = time.monotonic()
    timed_out = False
    rc = None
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


def pid_alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            res = run_capture(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], timeout=15)
        except Exception:
            return False
        return f'"{pid}"' in (res.stdout or "")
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


def _is_ssh_pid(pid):
    """Comprueba que el PID sea realmente un proceso ssh antes de matarlo."""
    if not pid_alive(pid):
        return False
    cmdline = _process_cmdline(pid)
    if not cmdline:
        return False
    return "ssh" in cmdline.lower() and "colab-runtime" in cmdline


def _ssh_tunnel_matches(pid, local_port=None, session=None):
    """True solo si el PID es un tunel SSH del bridge para ese puerto/sesion."""
    if not pid or not pid_alive(pid):
        return False
    cmdline = _process_cmdline(pid)
    if not cmdline:
        return False
    low = cmdline.lower()
    if "ssh" not in low or "colab-runtime" not in low:
        return False
    if local_port is not None:
        pattern = rf"-L\s+127\.0\.0\.1:{int(local_port)}:"
        if not re.search(pattern, cmdline):
            return False
    if session:
        pattern = rf"--proxy-mode\s+-s\s+{re.escape(str(session))}(?:\s|$)"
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


def kill_process_tree(pid, grace=4.0):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return
    if pid <= 1:
        return
    if os.name == "nt":
        try:
            run_capture(["taskkill", "/PID", str(pid), "/T", "/F"], timeout=15)
        except Exception:
            pass
        return
    pgid = None
    try:
        pgid = os.getpgid(pid)
    except OSError:
        pass
    own_group = pgid == pid
    targets = _descendant_pids(pid) | {pid}

    def signal_targets(sig):
        if own_group:
            try:
                os.killpg(pid, sig)
                return
            except OSError:
                pass
        for target in targets:
            try:
                os.kill(target, sig)
            except OSError:
                pass

    signal_targets(signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        alive = {target for target in targets if pid_alive(target)}
        if not alive:
            return
        targets |= alive
        time.sleep(0.2)
    signal_targets(signal.SIGKILL)


# ---------------------------------------------------------------------------
# Rutas y estado local
# ---------------------------------------------------------------------------

def state_dir():
    override = os.environ.get("COLAB_T3_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".colab-t3"


def state_path():
    return state_dir() / "state.json"


def load_state():
    try:
        data = json.loads(state_path().read_text(encoding="utf-8"))
        if not isinstance(data,dict):
            return {}
        if data.get("credential"):
            try:
                import keyring
                data["api_key"] = keyring.get_password("Colab Bridge",data["credential"])
            except Exception:
                data["api_key"] = None
        return data
    except (OSError, ValueError):
        return {}


def _replace_json(path, data):
    # A unique sibling keeps replacement atomic even across CLI processes.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def save_state(state, *, persist_secret=True):
    directory = state_dir()
    directory.mkdir(parents=True, exist_ok=True)
    disk = dict(state)
    if disk.get("secure") and disk.get("api_key"):
        secret = disk.pop("api_key")
        if persist_secret:
            try:
                import keyring
                keyring.set_password("Colab Bridge", disk["session"], secret)
                disk["credential"] = disk["session"]
            except Exception as exc:
                raise ToolError("Desbloquea el llavero del sistema o instala keyring.") from exc
    _replace_json(state_path(), disk)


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
    base = Path.home() / ".config" / "opencode"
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
    raw = path.read_text(encoding="utf-8-sig")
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


def update_opencode_provider(path, provider_id, entry=None, backup_enabled=True):
    """Anade/actualiza (entry != None) o elimina (entry is None) un proveedor.

    Devuelve (cambiado, ruta_backup|None). Conserva el resto del archivo, pero
    reescribe el JSON sin comentarios (hace copia de seguridad antes).
    """
    path = Path(path).expanduser()
    doc = load_opencode_doc(path)
    providers = doc.get("providers")
    if providers is None:
        providers = {}
        doc["providers"] = providers
    if not isinstance(providers, dict):
        raise ToolError(f"'providers' en {path} no es un objeto JSON.")
    doc.setdefault("$schema", "https://opencode.ai/config.json")

    if entry is None:
        if provider_id not in providers:
            return False, None
        del providers[provider_id]
    else:
        if providers.get(provider_id) == entry:
            return False, None
        providers[provider_id] = entry

    backup = None
    if path.exists() and backup_enabled:
        backup = path.with_name(path.name + ".colab-t3.bak")
        try:
            shutil.copy2(str(path), str(backup))
        except OSError as exc:
            raise ToolError(f"No se pudo respaldar {path}: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    _replace_json(path, doc)
    return True, backup


def build_provider_entry(*, base_url, api_key, model_key, served_model_id, display_name,
                         context, output, has_vision):
    entry = {
        "name": "Google Colab (Colab Bridge)",
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": {
            "baseURL": base_url,
            "apiKey": api_key,
        },
        "models": {
            model_key: {
                "modelID": served_model_id,
                "name": display_name,
                "capabilities": {
                    "tools": True,
                    "input": ["text", "image"] if has_vision else ["text"],
                    "output": ["text"],
                },
                "limit": {
                    "context": int(context),
                    "output": int(output),
                },
            }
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
    env = os.environ.copy()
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
    env = os.environ.copy()
    env.pop("OPENCODE_CONFIG_CONTENT", None)
    try:
        run_capture([exe, "reload"], timeout=20, env=env)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# HTTP (endpoint local o publico)
# ---------------------------------------------------------------------------

def http_json(url, api_key=None, timeout=6, method="GET", payload=None):
    """Devuelve (status|None, data|None, raw_text)."""
    headers = {}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    if api_key:
        # La clave pertenece al endpoint original, nunca al destino de una redirección.
        req.add_unredirected_header("Authorization", "Bearer " + api_key)
    handlers = []
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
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
    except Exception as exc:  # URLError, timeout, conexion rechazada...
        return None, None, str(exc)


def base_url_from_port(port):
    return f"http://127.0.0.1:{int(port)}/v1"


def _root_from_v1(base_url):
    url = base_url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def check_endpoint(base_url, api_key, model_id=None, timeout=6):
    """Comprueba /health, /v1/models (con API key) y presencia del modelo."""
    base = base_url.rstrip("/")
    root = _root_from_v1(base)
    health_status, _hbody, _hraw = http_json(root + "/health", timeout=min(timeout, 5))
    models_status, mbody, mraw = http_json(base + "/models", api_key, timeout=timeout)
    ids = []
    if models_status == 200 and isinstance(mbody, dict):
        for item in mbody.get("data") or []:
            if isinstance(item, dict) and item.get("id"):
                ids.append(str(item["id"]))
    models_ok = models_status == 200 and bool(ids) and (model_id is None or model_id in ids)
    return {
        "ok": health_status == 200 and models_ok,
        "health_status": health_status,
        "models_status": models_status,
        "models": ids,
        "detail": _tail(mraw, 3),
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


def smoke_chat(base_url, api_key, model_id, timeout=600, backend="llamacpp"):
    """Peticion minima a /chat/completions para validar la inferencia.

    El timeout es amplio a proposito: la primera inferencia de una VM nueva
    puede tardar minutos mientras CUDA compila PTX para la GPU (JIT); despues
    queda en cache y las siguientes respuestas son rapidas.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Responde solo con: OK"}],
        "max_tokens": 256,
        "temperature": 0,
        "stream": False,
    }
    if backend == "vllm-mistral-fork":
        # El default de reasoning es ambiguo en la doc oficial: explicito.
        payload.update({"reasoning_effort": "low", "temperature": 1.0,
                        "top_p": 1.0, "extra_body": {"min_p": 0.005}})
    started = time.time()
    status, body, raw = http_json(url, api_key, timeout=timeout, method="POST", payload=payload)
    elapsed = time.time() - started
    if status != 200 or not isinstance(body, dict):
        return False, f"HTTP {status}: {_tail(raw, 6)[:600]}"
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return False, "respuesta sin 'choices': " + _tail(raw, 3)[:300]
    message = choices[0].get("message") or {}
    text = (message.get("content") or message.get("reasoning_content") or "").strip()
    if not text:
        return False, "respuesta de chat vacia"
    report_speed(body)
    sample = text.replace("\n", " ")[:90]
    return True, f"{elapsed:.1f}s" + (f"; respuesta: {sample!r}" if sample else "")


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


def colab_env():
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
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


def _fetch_bytes(url, timeout=45):
    req = urllib.request.Request(url, headers={"User-Agent": "colab-t3/" + VERSION})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def ensure_colab_grab():
    """Clona (o descarga) GodGMN/colab-grab en ~/.colab-t3/colab-grab."""
    dest = state_dir() / "colab-grab"
    script = dest / "colab-grab"
    if script.exists():
        try:
            text = script.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        if "GRABBED" in text:
            _normalize_lf(script)
            return script
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    step(f"Descargando colab-grab ({COLAB_GRAB_REPO}) ...")
    git = shutil.which("git")
    cloned = False
    if git:
        res = run_capture(
            [git, "-c", "core.autocrlf=false", "clone", "--depth", "1", "--quiet", COLAB_GRAB_REPO, str(dest)],
            timeout=120,
        )
        cloned = res.returncode == 0 and script.exists()
        if not cloned:
            warn("git clone fallo; se intenta la descarga directa del script.")
    if not cloned:
        try:
            dest.mkdir(parents=True, exist_ok=True)
            script.write_bytes(_fetch_bytes(COLAB_GRAB_RAW).replace(b"\r\n", b"\n"))
            try:
                (dest / "LICENSE").write_bytes(_fetch_bytes(COLAB_GRAB_LICENSE_RAW))
            except Exception:
                pass
        except Exception as exc:
            raise ToolError(
                f"No se pudo descargar colab-grab: {exc}. Se necesita conexion a GitHub."
            ) from exc
    _normalize_lf(script)
    try:
        text = script.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        text = ""
    if "GRABBED" not in text:
        raise ToolError("La descarga de colab-grab no parece valida (falta 'GRABBED').")
    return script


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


def ensure_ssh_identity(explicit=None):
    """Devuelve una clave SSH valida para `colab ssh --proxy-mode`; la crea si falta."""
    if explicit:
        key = Path(explicit).expanduser()
        if not key.exists():
            raise ToolError(f"No existe la clave SSH indicada: {key}")
        return key
    ssh_dir = Path.home() / ".ssh"
    for name in ("id_ed25519", "id_ecdsa"):
        key = ssh_dir / name
        if key.exists():
            return key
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
    ok(f"Clave SSH creada: {key}")
    return key


# ---------------------------------------------------------------------------
# Colab CLI: sesiones, colab-grab, ejecucion remota
# ---------------------------------------------------------------------------

def get_sessions(colab, echo=True):
    """Lista sesiones activas. Si no hay sesion OAuth, `colab` pide el codigo."""
    rc, out = run_stream(colab_command(colab, "sessions"), env=colab_env(), echo=echo,
                         timeout=SESSION_TIMEOUT)
    if rc != 0:
        raise ToolError(
            "No se pudo consultar Colab (`colab sessions`). "
            "Comprueba tu conexion/inicio de sesion y reintenta.\n" + _tail(out, 6)
        )
    return parse_sessions(out)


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


# Adapted from GodGMN/colab-grab (MIT, (c) 2026 Sergio) -- see licenses/colab-grab.txt
def _gpu_failure_kind(out):
    """Clasifica el fallo de `colab new --gpu`: cuota, auth, limite, capacidad u otro."""
    text = ANSI_RE.sub("", str(out or ""))
    low = text.lower()
    if re.search(r"\bHTTP\s*40[13]\b", text) or "invalid_grant" in low:
        return "auth"
    if "Backend rejected accelerator" in text or re.search(r"\bHTTP\s*400\b", text):
        return "quota"
    if re.search(r"\bHTTP\s*412\b", text) or "too many" in low or "precondition failed" in low:
        return "limit"
    if re.search(r"\bHTTP\s*(?:429|50[234])\b", text) or any(marker in text for marker in (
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


# Adapted from GodGMN/colab-grab (MIT, (c) 2026 Sergio) -- see licenses/colab-grab.txt
def portable_grab(session, gpus, every, max_wait, high_mem):
    """Reserva integrada (adaptacion de GodGMN/colab-grab; ver THIRD_PARTY.md)."""
    unit = {"h": 3600, "m": 60, "s": 1}.get(max_wait[-1], 1)
    now = time.monotonic()
    deadline = now + int(max_wait.rstrip("hms")) * unit
    candidates = gpus.split(",")
    # Sin reintentos internos del CLI (cada ronda la marca el backoff) y con
    # un timeout acotado para que una peticion colgada no bloquee la busqueda.
    env = dict(colab_env(), COLAB_CLI_ASSIGN_RETRIES="0")
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "90")
    fail_streak = 0
    while candidates:
        for gpu in candidates.copy():
            if now >= deadline:
                break
            step(f"Solicitando {gpu}...")
            cmd = colab_command(colab_exe(), "new", "-s", session, "--gpu", gpu)
            if high_mem:
                cmd.append("--high-mem")
            rc, out = run_stream(cmd, env=env, echo=False, timeout=GRAB_COMMAND_TIMEOUT)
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
            if ambiguous:
                # La peticion pudo completarse en servidor aunque el cliente
                # agotase el timeout: consultar antes de pedir otra GPU.
                try:
                    sessions = get_sessions(colab_exe(), echo=False)
                except Exception:
                    sessions = {}
                if session in sessions:
                    step(f"{gpu} asignada tras un timeout; se adopta la sesion existente.")
                    return gpu
            if kind == "quota":
                candidates.remove(gpu)
                warn(f"{gpu} no disponible para esta cuenta.")
            elif kind == "limit":
                step(f"{gpu} sin cupo temporal (limite de sesiones).")
            elif kind == "capacity":
                step(f"{gpu} sin capacidad.")
            else:
                raise ToolError(_tail(out))
            now = time.monotonic()
        remaining = deadline - now
        if not candidates:
            raise ToolError("Ninguna GPU de la lista tiene cuota.")
        if remaining <= 0:
            break
        # Backoff creciente tras rondas fallidas: 60, 120, 240... hasta 10 min.
        base = min(600, every * (2 ** min(fail_streak, 4)))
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
    source = "import json as _colat3_json\nPARAMS = _colat3_json.loads(" + repr(json.dumps(params, ensure_ascii=True)) + ")\n"
    source += agent_path.read_text(encoding="utf-8")
    tmp_dir = state_dir() / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="remote-", suffix=".py", dir=str(tmp_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(source)
        cmd = colab_command(colab, "exec", "-s", session, "--timeout", str(timeout), "-f", tmp_name)
        local_timeout = (timeout + LOCAL_TIMEOUT_GRACE) if timeout and timeout > 0 else None
        if timeout == 0 and idle_timeout is None:
            idle_timeout = BOOTSTRAP_IDLE_TIMEOUT
        rc, out = run_stream(cmd, env=colab_env(), echo=echo,
                             timeout=local_timeout, idle_timeout=idle_timeout)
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
                result = json.loads(match.group(1))
            except ValueError:
                pass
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
            "$_.ProcessId -ne $PID -and $_.Name -match '^(python|py)' -and "
            "$_.CommandLine.Contains('colab_cli') -and "
            "$_.CommandLine.Contains('--proxy-mode') -and "
            f"$_.CommandLine -match '{pattern}' }} | "
            "ForEach-Object { $_.ProcessId }"
        )
        try:
            res = run_capture(["powershell", "-NoProfile", "-Command", script], timeout=15)
            return [int(token) for token in (res.stdout or "").split() if token.isdigit()]
        except Exception:
            return []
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
        if not (pid and _ssh_tunnel_matches(pid, local_port, session)):
            candidate = _local_listener_pid(local_port)
            if candidate and _ssh_tunnel_matches(candidate, local_port, session):
                pid = candidate
        if pid and _ssh_tunnel_matches(pid, local_port, session):
            state["tunnel_pid"] = pid
            ok(f"Tunel SSH ya activo en {base_url} (PID {pid}).")
            return base_url, pid
        ok(f"Ya hay un tunel sano en {base_url}; se reutiliza.")
        return base_url, None
    old_pid = state.get("tunnel_pid")
    if old_pid and _ssh_tunnel_matches(old_pid, local_port, session):
        kill_process_tree(old_pid)
        time.sleep(0.5)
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
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=creationflags if os.name == "nt" else 0,
            start_new_session=(os.name != "nt"),
        )
    try:
        state["tunnel_pid"] = proc.pid
        save_state(state)
    except BaseException:
        try:
            kill_process_tree(proc.pid)
        finally:
            state["tunnel_pid"] = None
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


def stop_local_tunnel(state):
    pid = state.get("tunnel_pid")
    local_port = state.get("local_port")
    session = state.get("session")
    if not (pid and _ssh_tunnel_matches(pid, local_port, session)):
        pid = None
        if local_port and port_in_use(local_port):
            candidate = _local_listener_pid(local_port)
            if candidate and _ssh_tunnel_matches(candidate, local_port, session):
                pid = candidate
    if pid and _ssh_tunnel_matches(pid, local_port, session):
        step(f"Cerrando tunel SSH local (PID {pid})...")
        kill_process_tree(pid)
    _kill_orphan_proxies(session)
    state["tunnel_pid"] = None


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


def resolve_up_options(args, previous):
    st = previous if isinstance(previous, dict) else {}
    session = _safe_slug(args.session or st.get("session") or DEFAULT_SESSION, "session")
    same = st.get("session") == session
    base = st if same else {}

    repo = args.repo or base.get("repo") or DEFAULT_REPO
    quant = args.quant or base.get("quant") or DEFAULT_QUANT
    model_files = [f for f in str(getattr(args, "model_files", None)
                                  or (",".join(base.get("model_files") or []))).split(",") if f]
    architecture = getattr(args, "architecture", None) or base.get("architecture") or ""
    fmt = getattr(args, "format", None) or base.get("format") or (
        "safetensors" if model_files and any(not f.lower().endswith(".gguf") for f in model_files)
        else "gguf")
    if fmt not in ("gguf", "safetensors"):
        raise ToolError(f"--format no valido: {fmt!r}")
    for filename in model_files:
        pattern = (r"[\w.+/-]+\.(safetensors|json|txt|model|jinja)" if fmt == "safetensors"
                   else r"[\w.+/-]+\.gguf")
        if (not re.fullmatch(pattern, filename, re.I)
                or filename.startswith(("/", "-", ".")) or ".." in filename):
            detail = ("Solo pesos Safetensors y configuracion/tokenizador; "
                      "nunca codigo de un repositorio." if fmt == "safetensors"
                      else "Solo archivos GGUF, sin rutas absolutas ni codigo de un repositorio.")
            raise ToolError(f"Archivo de modelo no permitido: {filename!r}. {detail}")
    backend = getattr(args, "backend", None) or base.get("backend") or "auto"
    if backend == "auto":
        if backends is not None:
            backend, reason = backends.choose_backend(fmt, architecture, "", model_files, repo)
        else:
            backend, reason = ("llamacpp" if fmt == "gguf" else ""), ""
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

    if fmt == "safetensors":
        model_file = args.model_file or (model_files[0] if model_files else repo.split("/")[-1])
    elif args.model_file or model_files:
        model_file = args.model_file or model_files[0]
    elif repo == base.get("repo") and quant == base.get("quant") and base.get("model_file"):
        model_file = base["model_file"]
    elif repo == DEFAULT_REPO and quant == DEFAULT_QUANT:
        model_file = DEFAULT_MODEL_FILE
    elif repo == DEFAULT_REPO:
        model_file = f"Qwen4-35B-A3B-Cyber-{quant}.gguf"
    else:
        raise ToolError(
            "Para un repositorio distinto del Qwen4-35B-A3B-Cyber por defecto indica "
            "--model-file (y --mmproj-file o --no-mmproj)."
        )

    if fmt == "safetensors" or args.no_mmproj:
        mmproj_file = ""
    elif args.mmproj_file is not None:
        mmproj_file = args.mmproj_file
    elif same and repo == base.get("repo") and "mmproj_file" in base:
        mmproj_file = base.get("mmproj_file") or ""
    elif repo == DEFAULT_REPO:
        mmproj_file = DEFAULT_MMPROJ_FILE
    else:
        mmproj_file = ""

    alias = _safe_slug(args.alias or base.get("alias") or DEFAULT_ALIAS, "alias")
    provider = _safe_slug(args.provider or base.get("provider") or DEFAULT_PROVIDER, "provider")
    display_name = args.display_name or base.get("display_name") or (
        f"Qwen4 35B A3B Cyber {quant} (Colab A100)" if repo == DEFAULT_REPO else f"{alias} (Colab A100)"
    )
    gpu = parse_gpus(args.gpu if args.gpu is not None else (base.get("gpu") or DEFAULT_GPU))
    if args.every is not None:
        every = int(args.every)
    elif base.get("every") not in (None, "") and int(base.get("every")) != LEGACY_DEFAULT_EVERY:
        every = int(base["every"])
    else:
        # Estado nuevo o guardado con el antiguo valor por defecto (90 s).
        every = DEFAULT_EVERY
    if every < MIN_EVERY:
        raise ToolError(f"--every debe ser >= {MIN_EVERY} segundos (limite de cortesia de colab-grab).")
    max_wait = str(args.max_wait or base.get("max_wait") or "3h")
    if not re.fullmatch(r"\d+[hms]?", max_wait):
        raise ToolError("--max-wait debe tener el formato 30m, 2h o 5400s (por ejemplo).")
    high_mem = bool(args.high_mem or (args.command != "reserve" and base.get("high_mem")))

    context_requested = int(args.context) if args.context is not None else int(base.get("context_requested") or 0)
    if context_requested < 0:
        raise ToolError("--context no puede ser negativo.")
    output = int(args.output) if args.output is not None else int(base.get("output") or DEFAULT_OUTPUT)
    if output <= 0:
        raise ToolError("--output debe ser > 0.")
    if context_requested > 0 and output >= context_requested:
        output = max(1024, context_requested // 2)
        warn(f"--output era >= --context; se ajusta a {output}.")

    local_port = int(args.local_port) if args.local_port is not None else int(base.get("local_port") or DEFAULT_LOCAL_PORT)
    remote_port = int(args.remote_port) if args.remote_port is not None else int(base.get("remote_port") or DEFAULT_REMOTE_PORT)
    for port_name, port_value in (("--local-port", local_port), ("--remote-port", remote_port)):
        if not 1 <= port_value <= 65535:
            raise ToolError(f"{port_name} fuera de rango (1-65535).")

    # `tunnel_pref` guarda lo que pidio el usuario (auto/ssh/cloudflared);
    # `tunnel_mode` guarda el que se uso realmente. Asi un `auto` que cayo a
    # cloudflared sigue intentando SSH primero en el siguiente `up`.
    tunnel = args.tunnel or base.get("tunnel_pref") or base.get("tunnel_mode") or "auto"
    if tunnel not in ("auto", "ssh", "cloudflared"):
        raise ToolError(f"--tunnel no valido: {tunnel!r}")
    llama_tag = args.llama_tag or base.get("llama_tag") or DEFAULT_LLAMA_TAG
    opencode_config = str(Path(args.opencode_config).expanduser()) if args.opencode_config else (
        base.get("opencode_config") or str(default_opencode_config())
    )
    api_key = base.get("api_key") or secrets.token_urlsafe(32)
    identity = args.identity or base.get("identity") or ""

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
        "configure": not args.no_configure,
        "smoke": not args.no_smoke,
        "restart": bool(args.restart),
        "backend": backend,
        "format": fmt,
        "architecture": architecture,
        "model_files": model_files,
        "kv_kib": int(getattr(args, "kv_kib", None) or base.get("kv_kib") or 128),
        "context_limit": int(getattr(args, "context_limit", None) or base.get("context_limit") or 0),
        "download_gib": float(getattr(args, "download_gib", None) or base.get("download_gib") or 0),
        "vision": bool(getattr(args, "vision", False) or base.get("vision")),
        "force_ssh": bool(getattr(args, "force_ssh", False)),
    }


def _provisional_state(opts, previous):
    st = dict(previous) if isinstance(previous, dict) and previous.get("session") == opts["session"] else {}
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
        "model_files": opts.get("model_files", []),
        "kv_kib": opts.get("kv_kib", 128),
        "context_limit": opts.get("context_limit", 0),
        "download_gib": opts.get("download_gib", 0),
        "vision": opts.get("vision", False),
        "updated_at": _utc_now(),
    })
    return st


def _save_opencode(state, *, base_url, context, output, served_model_id):
    cfg_path = Path(state["opencode_config"]).expanduser()
    entry = build_provider_entry(
        base_url=base_url,
        api_key=state["api_key"],
        model_key=state["alias"],
        served_model_id=served_model_id,
        display_name=state["display_name"],
        context=context,
        output=output,
        has_vision=bool(state.get("mmproj_file") or state.get("vision")),
    )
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
    rc, out = run_stream(colab_command(colab, "sessions"), env=colab_env(), echo=True)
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
        return status == 200 and call["name"] == "eco" and json.loads(call["arguments"]) == {"valor": 7}
    except (KeyError, IndexError, TypeError, ValueError):
        return False


def _mark_up_failed(state):
    state["active"] = False
    state["tunnel_url"] = None
    state["updated_at"] = _utc_now()
    try:
        save_state(state)
    except Exception:
        pass


def cmd_up(args):
    previous = load_state()
    opts = resolve_up_options(args, previous)
    session = opts["session"]

    emit(f"== colab-t3 up  (sesion: {session}) ==")
    if opts.get("backend") == "vllm-mistral-fork" and opts["gpu"] != "H100":
        warn("NemoChonk/Mistral 5 solo es compatible con H100/H200 (SM90) o "
             "Blackwell SM100/103. Con otra GPU el agente rechazara el modelo "
             "antes de descargarlo; se recomienda --gpu H100.")
    colab = ensure_colab_cli()

    # Invalidar cuanto antes el estado activo anterior: si falla la reserva o
    # el montaje de Drive no debe quedar active=True con una URL muerta.
    if args.command != "reserve":
        prev_same_early = isinstance(previous, dict) and previous.get("session") == session
        if prev_same_early and (previous.get("active") or previous.get("tunnel_url")):
            early = dict(previous)
            early.update(active=False, tunnel_url=None, updated_at=_utc_now())
            try:
                if early.get("secure"):
                    save_state(early, persist_secret=False)
                else:
                    save_state(early)
            except Exception as exc:
                warn(str(exc))

    # 1) Sesion de Colab: comprobar primero (no captura GPU); despues validar
    # identidad, llavero y puerto local ANTES de capturar una GPU o facturar.
    sessions = get_sessions(colab, echo=True)
    if session not in sessions and getattr(args, "existing", False):
        raise ToolError("La VM ya no existe. Vuelve a buscar GPU.")
    identity = None
    force_cloudflared = False
    if args.command != "reserve":
        if opts["tunnel"] in ("auto", "ssh"):
            previous_same = previous if isinstance(previous, dict) and previous.get("session") == session else None
            busy = port_in_use(opts["local_port"])
            owned = busy and _owned_local_tunnel(opts["local_port"], previous_same, session)
            if busy and not owned:
                if opts["tunnel"] == "auto":
                    warn(f"El puerto local {opts['local_port']} esta ocupado por otro proceso; "
                         "se usara cloudflared.")
                    force_cloudflared = True
                else:
                    raise ToolError(
                        f"El puerto local {opts['local_port']} esta ocupado por otro proceso. "
                        "Elige otro con --local-port."
                    )
            if not force_cloudflared:
                identity = ensure_ssh_identity(opts["identity"] or None)
        if getattr(args, "secure", False):
            check_keyring(session)
    opts["force_cloudflared"] = force_cloudflared
    new_vm = session not in sessions
    if session in sessions:
        info = sessions[session]
        ok(f"Sesion '{session}' ya activa en Colab (GPU: {info['hardware']}); se reutiliza.")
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

    if getattr(args,"drive",False):
        step("Montando Google Drive. Autoriza el acceso solo si confías en esta VM.")
        rc,_=run_stream(colab_command(colab,"drivemount","-s",session),env=colab_env(),timeout=DRIVE_TIMEOUT)
        if rc:
            raise ToolError("No se pudo montar Drive. Desactiva la caché y vuelve a instalar.")

    state = _provisional_state(opts, previous)
    secure = bool(getattr(args, "secure", False))
    prev_same = isinstance(previous, dict) and previous.get("session") == session
    exposure_changed = False
    if prev_same:
        prev_pref = previous.get("tunnel_pref") or previous.get("tunnel_mode") or "auto"
        prev_mode = previous.get("tunnel_mode")
        if prev_pref != opts["tunnel"]:
            exposure_changed = True
        if opts["tunnel"] in ("ssh", "cloudflared") and prev_mode and prev_mode != opts["tunnel"]:
            exposure_changed = True
    # --secure rota la clave solo con VM nueva, sin credencial previa o cambio
    # de exposicion; un reintento sobre la misma VM conserva la clave y permite
    # reutilizar el servidor ya cargado.
    rotate = secure and (new_vm or not (prev_same and previous.get("api_key")) or exposure_changed)
    if rotate:
        opts["api_key"] = state["api_key"] = secrets.token_urlsafe(32)
    if secure:
        state.update(secure=True, active=False, tunnel_url=None, client=args.client,
                     configured=opts["configure"], chat_ok=False, tools_ok=False)
    else:
        state.update(active=False, tunnel_url=None, chat_ok=False, tools_ok=False)
    if new_vm or not prev_same or not previous.get("session_started_at"):
        state["session_started_at"] = time.time()
    had_started = bool(prev_same and previous.get("session_started_at"))
    if identity:
        state["identity"] = str(identity)
    state["gpu_grabbed"] = sessions.get(session, {}).get("hardware") or opts["gpu"]
    # La credencial nueva de --secure no sustituye a la del llavero hasta que
    # el bootstrap remoto confirme que el servidor usa realmente esa clave.
    # Si solo se migra una clave existente de estado local a --secure, se
    # conserva la clave anterior sin perderla.
    keep_existing = (secure and not rotate and prev_same
                     and not previous.get("secure") and bool(previous.get("api_key")))
    if secure and not keep_existing:
        save_state(state, persist_secret=False)
    else:
        save_state(state)

    # 3) Bootstrap remoto (llama.cpp + GGUF + llama-server).
    tunnel_param = opts["tunnel"]
    if force_cloudflared:
        tunnel_param = "cloudflared"
    elif tunnel_param == "auto":
        tunnel_param = "ssh"  # el bootstrap no levanta cloudflared; se decide despues
    params = {
        "action": "bootstrap",
        "drive": getattr(args, "drive", False),
        "repo": opts["repo"],
        "model_file": opts["model_file"],
        "mmproj_file": opts["mmproj_file"],
        "alias": opts["alias"],
        "context": opts["context_requested"],
        "output": opts["output"],
        "port": opts["remote_port"],
        "api_key": opts["api_key"],
        "llama_tag": opts["llama_tag"],
        "tunnel_mode": tunnel_param,
        "restart": opts["restart"],
        "backend": opts.get("backend", "llamacpp"),
        "format": opts.get("format", "gguf"),
        "architecture": opts.get("architecture", ""),
        "model_files": opts.get("model_files", []),
        "kv_kib": opts.get("kv_kib", 128),
        "context_limit": opts.get("context_limit", 0),
        "download_gib": opts.get("download_gib", 0),
        "size_gib": getattr(args, "size_gib", None),
    }
    emit("")
    motor = {"llamacpp": "llama.cpp + modelo GGUF",
             "vllm": "vLLM + modelo Safetensors",
             "vllm-mistral-fork": "vLLM (fork Mistral) + modelo Safetensors"}.get(
                 opts.get("backend"), "modelo")
    step(f"Preparando la VM de Colab ({motor})...")
    step("Esto puede tardar varios minutos la primera vez.")
    rc, out, res = run_remote(REMOTE_AGENT, session, params, colab, timeout=0, echo=True)
    if not isinstance(res, dict) or not res.get("ok"):
        detail = remote_failure(res, out, rc)
        raise ToolError(
            "Fallo la preparacion remota: " + detail
            + f"\nLa sesion '{session}' sigue activa (si no la necesitas: colab-t3 down). "
              "Puedes reintentar `colab-t3 up` (reanuda descargas) o ver logs con `colab-t3 logs`."
        )

    context = int(res.get("context") or 0)
    output = int(res.get("output") or opts["output"])
    if output >= context and context > 0:
        output = max(1024, context // 2)
    served_id = str(res.get("served_model_id") or opts["alias"])
    if not had_started and not new_vm and res.get("uptime_seconds"):
        try:
            state["session_started_at"] = time.time() - float(res["uptime_seconds"])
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
    tunnel_error = None
    if not force_cloudflared and opts["tunnel"] in ("auto", "ssh"):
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
            tunnel_error = exc
            state["tunnel_pid"] = None
            if opts["tunnel"] == "ssh":
                save_state(state)
                raise ToolError(
                    str(exc)
                    + "\nEl servidor remoto sigue activo. Puedes reintentar con "
                      "`colab-t3 up --tunnel cloudflared` o parar con `colab-t3 down`."
                )

    if base_url is None:
        # Si cambiamos de SSH a cloudflared, cerramos cualquier tunel SSH viejo.
        if state.get("tunnel_pid"):
            stop_local_tunnel(state)
            save_state(state)
        if tunnel_error is not None:
            warn("El tunel SSH no esta disponible; se usara cloudflared (URL publica protegida con API key).")
            emit("     Detalle: " + str(tunnel_error).splitlines()[0])
        step("Abriendo tunel Cloudflare hacia el servidor del modelo...")
        if res.get("tunnel_url") and opts["tunnel"] == "cloudflared" and not force_cloudflared:
            tunnel_root = res["tunnel_url"]
        else:
            rc2, out2, res2 = run_remote(REMOTE_AGENT, session, {"action": "cloudflared"}, colab, timeout=660, echo=True)
            if not isinstance(res2, dict) or not res2.get("ok"):
                save_state(state)
                raise ToolError(
                    "No se pudo abrir el tunel cloudflared: " + remote_failure(res2, out2, rc2)
                    + f"\nLa sesion '{session}' sigue activa; usa `colab-t3 logs` o `colab-t3 down`."
                )
            tunnel_root = res2.get("tunnel_url")
        base_url = str(tunnel_root).rstrip("/") + "/v1"
        step("Esperando a que el tunel publico responda...")
        check = wait_endpoint(base_url, opts["api_key"], served_id, timeout=60, interval=3)
        if not check["ok"]:
            save_state(state)
            raise ToolError(
                f"El tunel cloudflared no respondio correctamente ({check['detail'] or check['models_status']}). "
                "Reintenta `colab-t3 up` o revisa `colab-t3 logs`; la sesion sigue activa."
            )
        state["tunnel_pid"] = None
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
    if opts["smoke"]:
        step("Probando una peticion de chat minima (smoke test)...")
        good, detail = smoke_chat(base_url, opts["api_key"], served_id,
                                  backend=opts.get("backend", "llamacpp"))
        if not good:
            _mark_up_failed(state)
            raise ToolError(
                "El modelo aparece en /v1/models pero fallo la peticion de chat: "
                + detail
                + "\nLa sesion y el tunel siguen activos. Revisa `colab-t3 logs`, "
                  "o prueba `colab-t3 up --no-smoke` para saltar esta prueba."
            )
        state["chat_ok"]=True
        ok("Smoke test correcto (" + detail + ").")
    else:
        emit("[--] Smoke test omitido (--no-smoke).")

    if getattr(args, "test_tools", False):
        step("Validando herramientas...")
        state["tools_ok"] = test_tools(base_url, opts["api_key"], served_id)
        emit("TOOLS=" + ("ok" if state["tools_ok"] else "unknown"))

    # 6) Configurar OpenCode.
    if opts["configure"]:
        emit("")
        try:
            _save_opencode(state, base_url=base_url, context=context, output=output, served_model_id=served_id)
        except BaseException:
            _mark_up_failed(state)
            raise
    else:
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


def cmd_configure(args):
    state = load_state()
    if not state or not state.get("tunnel_url"):
        raise ToolError("No hay ningun endpoint guardado. Ejecuta `colab-t3 up` primero.")
    if args.opencode_config:
        state["opencode_config"] = str(Path(args.opencode_config).expanduser())
    _save_opencode(
        state,
        base_url=state["tunnel_url"],
        context=int(state.get("context") or 0),
        output=int(state.get("output") or DEFAULT_OUTPUT),
        served_model_id=state.get("resolved_model_id") or state.get("alias"),
    )
    state["configured"] = True
    save_state(state)
    return 0


def cmd_status(args):
    state = load_state()
    session = args.session or state.get("session") or DEFAULT_SESSION
    emit("== colab-t3 status ==")
    if not state or not state.get("tunnel_url"):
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
        alive = _is_ssh_pid(state["tunnel_pid"])
        emit(f"Tunel SSH:     {'activo' if alive else 'detenido'} (PID {state['tunnel_pid']})")

    cfg_path = Path(state.get("opencode_config") or default_opencode_config()).expanduser()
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
    colab = ensure_colab_cli()
    state = load_state()
    session = args.session or state.get("session") or DEFAULT_SESSION
    step(f"Leyendo logs remotos de la sesion '{session}'...")
    rc, out, res = run_remote(
        REMOTE_AGENT, session, {"action": "logs", "lines": int(args.lines)}, colab, timeout=120, echo=True
    )
    if not isinstance(res, dict) or not res.get("ok"):
        raise ToolError("No se pudieron leer los logs remotos: " + remote_failure(res, out, rc))
    return 0


def cmd_reconnect(args):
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
        identity = Path(state["identity"]) if state.get("identity") else ensure_ssh_identity(None)
        url, pid = open_ssh_tunnel(state, colab, session, identity,
            state["local_port"], state["remote_port"], state["api_key"], model_id)
        state.update(tunnel_url=url, tunnel_mode="ssh", tunnel_pid=pid, updated_at=_utc_now())
        save_state(state)
        ok("Túnel SSH comprobado.")
        return 0
    rc, out, res = run_remote(REMOTE_AGENT, session, {"action": "cloudflared"}, colab,
                              timeout=660, echo=False)
    if not isinstance(res, dict) or not res.get("ok") or not res.get("tunnel_url"):
        raise ToolError("No se pudo recuperar el túnel Cloudflare: " + remote_failure(res, out, rc))
    base_url = str(res["tunnel_url"]).rstrip("/") + "/v1"
    check = wait_endpoint(base_url, state["api_key"], model_id, timeout=60, interval=3)
    if not check["ok"]:
        raise ToolError(
            f"El túnel Cloudflare no respondió correctamente ({check['detail'] or check['models_status']})."
        )
    state.update(tunnel_url=base_url, tunnel_mode="cloudflared", tunnel_pid=None,
                 updated_at=_utc_now())
    save_state(state)
    ok(f"Túnel Cloudflare comprobado: {base_url}")
    return 0


def cmd_down(args):
    state = load_state()
    session = args.session or state.get("session") or DEFAULT_SESSION
    emit(f"== colab-t3 down  (sesion: {session}) ==")
    error = None
    colab = colab_exe()
    try:
        if colab.exists():
            step(f"Deteniendo la sesion '{session}' en Colab (libera la GPU)...")
            rc, out = run_stream(colab_command(colab, "stop", "-s", session), env=colab_env(),
                                 echo=True, timeout=STOP_TIMEOUT)
            if rc != 0:
                error = ToolError(
                    "`colab stop` no confirmo la parada (puede que la sesion ya no existiera). "
                    "Verifica con `colab sessions`."
                )
            else:
                ok("Sesion de Colab detenida.")
        else:
            error = ToolError("Sin cliente de Colab. No se pudo confirmar la parada.")
    finally:
        # A different named VM has no ownership of the current local connection.
        # La limpieza local se hace siempre (aunque falle colab stop) para no
        # dejar tuneles, configuracion o credenciales obsoletas.
        if session == state.get("session"):
            stop_local_tunnel(state)
            if args.remove_config and state.get("provider"):
                cfg_path = Path(state.get("opencode_config") or default_opencode_config()).expanduser()
                try:
                    changed, backup = update_opencode_provider(cfg_path, state["provider"], None)
                    if changed:
                        ok(f"Proveedor '{state['provider']}' eliminado de {cfg_path}")
                        if backup:
                            emit(f"     Copia de seguridad: {backup}")
                    else:
                        emit("[--] El proveedor no estaba en la configuracion de OpenCode.")
                except ToolError as exc:
                    warn(str(exc))

            if state.get("secure"):
                if state.get("configured"):
                    try:
                        path = Path(state["opencode_config"])
                        entry = load_opencode_doc(path).get("providers",{}).get(state["provider"],{})
                        if state.get("api_key") and entry.get("settings",{}).get("apiKey")==state["api_key"]:
                            update_opencode_provider(path,state["provider"],None,backup_enabled=False)
                            reload_opencode_service()
                    except (OSError,ToolError) as exc:
                        warn(str(exc))
                try:
                    import keyring
                    keyring.delete_password("Colab Bridge",session)
                except Exception:
                    warn("Comprueba el llavero del sistema.")
                state.pop("credential",None)
                state.pop("api_key",None)
            state.update({"tunnel_pid": None, "tunnel_url": None, "active": False,
                          "updated_at": _utc_now()})
            save_state(state)
    if error is not None:
        raise error
    if session != state.get("session"):
        return 0
    emit("")
    ok("Listo. La GPU ya no deberia estar consumiendo unidades.")
    emit("Si T3 Code tiene un hilo usando este modelo, cambia el hilo a otro modelo o actualiza proveedores.")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_up_arguments(parser):
    parser.add_argument("--session", default=None, help=f"Nombre de la sesion de Colab (por defecto {DEFAULT_SESSION}).")
    parser.add_argument("--gpu", "--gpus", dest="gpu", default=None,
                        help=("GPU o lista ordenada separada por comas; alias 'premium' = A100,H100,G4 "
                              f"(por defecto {DEFAULT_GPU})."))
    parser.add_argument("--every", type=int, default=None,
                        help=f"Segundos base entre reintentos de colab-grab (min. {MIN_EVERY}, por defecto {DEFAULT_EVERY}; se suma hasta un 50 % aleatorio).")
    parser.add_argument("--max-wait", default=None, help="Tiempo maximo esperando GPU: 30m, 2h, 5400s (por defecto 3h).")
    parser.add_argument("--high-mem", action="store_true", help="Pasar --high-mem a colab new (requiere entitlement).")
    parser.add_argument("--repo", default=None, help=f"Repo en Hugging Face, GGUF o Safetensors (por defecto {DEFAULT_REPO}).")
    parser.add_argument("--backend", default=None,
                        choices=("auto", "llamacpp", "vllm", "vllm-mistral-fork"),
                        help="Motor de inferencia (por defecto auto segun formato/arquitectura).")
    parser.add_argument("--format", default=None, choices=("gguf", "safetensors"),
                        help="Formato del modelo (por defecto gguf; safetensors si --model-files no es GGUF).")
    parser.add_argument("--architecture", default=None,
                        help="Arquitectura declarada en config.json (modelos Safetensors).")
    parser.add_argument("--model-files", default=None,
                        help="Shards GGUF o archivos Safetensors/configuracion, separados por comas.")
    parser.add_argument("--kv-kib", type=int, default=None,
                        help="Coste estimado de KV cache en KiB por token (Safetensors).")
    parser.add_argument("--context-limit", type=int, default=None,
                        help="Contexto maximo del modelo en tokens (Safetensors).")
    parser.add_argument("--download-gib", type=float, default=None,
                        help="Descarga total estimada en GiB, incluidos shards adicionales.")
    parser.add_argument("--vision", action="store_true",
                        help="El modelo Safetensors acepta imagenes.")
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
                        help="Tipo de tunel: auto (SSH y si falla cloudflared), ssh o cloudflared.")
    parser.add_argument("--identity", default=None, help="Clave privada SSH a usar (por defecto ~/.ssh/id_ed25519 o id_ecdsa).")
    parser.add_argument("--llama-tag", default=None, help=f"Release de llama.cpp (por defecto {DEFAULT_LLAMA_TAG}).")
    parser.add_argument("--opencode-config", default=None, help="Ruta de opencode.jsonc (por defecto ~/.config/opencode/opencode.jsonc).")
    parser.add_argument("--no-configure", action="store_true", help="No tocar la configuracion de OpenCode.")
    parser.add_argument("--no-smoke", action="store_true", help="Saltar la peticion de chat de prueba.")
    parser.add_argument("--restart", action="store_true", help="Reiniciar el servidor aunque la configuracion coincida.")
    parser.add_argument("--force-ssh", action="store_true",
                        help="Pasar --force a colab ssh (cierra sesiones SSH colgadas que causan HTTP 429).")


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
    p.add_argument("--secure", action="store_true")
    p.add_argument("--drive", action="store_true")
    p.add_argument("--client", default="T3 Code")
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
    p.add_argument("--lines", type=int, default=80, help="Numero de lineas (por defecto 80).")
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


def main(argv=None):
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
    except KeyboardInterrupt:
        emit("")
        warn("Interrumpido por el usuario.")
        return 130


if __name__ == "__main__":
    sys.exit(main())

