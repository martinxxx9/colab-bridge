"""Asistente de escritorio para Colab Bridge (PySide6)."""
import codecs
import html
import json
import math
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import Qt, QEvent, QSize, QTimer, QUrl, Signal, QSettings, QPoint, QLockFile, QProcess
from PySide6.QtGui import (QColor, QDesktopServices, QTextCursor, QIcon,  # noqa: F401
                           QImage, QPixmap, QTextCharFormat, QActionGroup, QAccessible, QAccessibleEvent)
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QFrame, QGridLayout,
    QVBoxLayout, QHBoxLayout, QCheckBox, QLineEdit, QPlainTextEdit, QTextEdit, QProgressBar,
    QScrollArea, QMessageBox, QFileDialog, QSizePolicy, QDialog, QTextBrowser, QMenu, QWidgetAction)
import colab_t3 as cli
import models
import bridge
import galician
import backends
import ui_theme
import ui_widgets
from ui_theme import (  # noqa: F401
    PALETTES,
    _QSS,
    _reduce_motion_registry,
    build_style,
    check_icon_path,
    colors,
    reduce_motion_enabled,
)
from ui_widgets import (  # noqa: F401
    WAIT_OPTIONS,
    ActivityBar,
    Chip,
    HintLabel,
    Select,
    Tile,
    WaitCombo,
    button,
    combo,
    label,
    panel,
    row,
)

ui_widgets.set_reduce_motion_fn(lambda: reduce_motion_enabled())

ROOT = Path(__file__).resolve().parent
PY = Path(sys.executable).with_name("python.exe") if os.name == "nt" else Path(sys.executable)

# nombre (EN), nombre (ES), VRAM, valor para --gpu
GPU_OPTIONS = [
    ("A100, H100 & G4", "A100, H100 y G4", "40-96 GB", cli.DEFAULT_GPU),
    ("A100", "A100", "40 / 80 GB", "A100"),
    ("H100", "H100", "80 GB", "H100"),
    ("G4", "G4", "96 GB", "G4"),
    ("L4", "L4", "24 GB", "L4"),
    ("T4", "T4", "16 GB", "T4"),
]
# Nombre real informado por la VM -> indice en GPU_OPTIONS.
GPU_NAME_MATCHERS = (
    ("A100", 1), ("H100", 2), ("H200", 2), ("G4", 3), ("RTX PRO 6000", 3),
    ("L4", 4), ("T4", 5),
)
OFFLINE_RECONNECT_THRESHOLD = 3
STATUS_FAILURE_THRESHOLD = 3
POLL_INTERVAL = 60
POLL_DEADLINE = 150
TASK_DEADLINE = 300
# Multiplicadores por kind: una tarea colgada caduca y libera su kind.
TASK_DEADLINE_SCALE = {
    "catalog": 0.2, "catalog-health": 0.2, "version": 0.2, "probe": 0.2,
    # recover encadena sessions (30 s), status remoto (hasta 75 s) y el endpoint.
    "recover": 0.6, "connection-key": 0.2, "idle-probe": 0.2, "orphan": 0.4,
    # state no caduca: puede esperar a que se desbloquee el llavero, nadie lo
    # relanza y descartar su resultado dejaria la UI cargando para siempre.
    "state": math.inf,
    "chat": 1.2, "benchmark": 0.4, "download": 4.0,
}
# Kinds con efectos externos: no se liberan mientras su hilo siga vivo.
EFFECTFUL_TASKS = frozenset({"chat", "benchmark", "download"})
IDLE_SHUTDOWN_OPTIONS = (0, 30, 60, 120)
# La autoliberacion exige una lectura reciente de la GPU en reposo; si no llega
# ninguna se espera un margen y se libera igual, para no facturar sin limite.
IDLE_READING_MAX_AGE = 180
IDLE_BLIND_GRACE = 900
# A ciegas se pregunta al motor cada IDLE_PROBE_INTERVAL si ha atendido peticiones,
# y otra vez con el margen ya vencido. Si responde pero no permite saberlo, el
# margen crece hasta IDLE_BLIND_MAX, nunca sin limite.
IDLE_BLIND_MAX = 3600
IDLE_PROBE_INTERVAL = 300
IDLE_RETRY_DELAY = 300
# Entrada real del usuario; mover el raton, repintar o un temporizador no cuentan.
INPUT_EVENTS = frozenset({QEvent.Type.KeyPress, QEvent.Type.MouseButtonPress,
                          QEvent.Type.MouseButtonDblClick, QEvent.Type.Wheel,
                          QEvent.Type.TouchBegin})
BENCHMARK_PROMPT = "Count from 1 to 20 separated by spaces. Output only the numbers."


def _chat_completions_url(base_url):
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def parse_benchmark_sse_line(line):
    """Parse one SSE line from an OpenAI-compatible streaming chat completion."""
    if isinstance(line, (bytes, bytearray)):
        text = line.decode("utf-8", errors="replace").strip()
    else:
        text = str(line or "").strip()
    if not text or text.startswith(":") or not text.startswith("data:"):
        return None
    payload = text[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        chunk = json.loads(payload)
    except ValueError:
        return None
    return chunk if isinstance(chunk, dict) else None


def _sse_line_is_done(line):
    text = (line.decode("utf-8", errors="replace") if isinstance(line, (bytes, bytearray))
            else str(line or "")).strip()
    return text.startswith("data:") and text[5:].strip() == "[DONE]"


def summarize_benchmark(ttft_s, total_s, completion_tokens=0, chunk_tokens=0, reported_tok_s=None):
    """Compute TTFT (ms), decode speed (tok/s), prefill and total time (s)."""
    try:
        usage_tokens = max(0, int(completion_tokens or 0))
    except (TypeError, ValueError):
        usage_tokens = 0
    try:
        stream_tokens = max(0, int(chunk_tokens or 0))
    except (TypeError, ValueError):
        stream_tokens = 0
    tokens = usage_tokens if usage_tokens > 0 else stream_tokens
    total = max(0.0, float(total_s or 0.0))
    ttft = max(0.0, float(ttft_s)) if ttft_s is not None else None
    ttft_ms = round(ttft * 1000.0, 1) if ttft is not None else None
    prefill_s = round(ttft, 3) if ttft is not None else None
    decode_s = max(0.0, total - (ttft or 0.0))
    decode_tok_s = None
    if tokens > 1 and decode_s > 0.001:
        decode_tok_s = round(tokens / decode_s, 1)
    elif tokens > 0 and total > 0.001:
        decode_tok_s = round(tokens / total, 1)
    elif reported_tok_s is not None:
        try:
            val = float(reported_tok_s)
            if val > 0:
                decode_tok_s = round(val, 1)
        except (TypeError, ValueError):
            pass
    return {
        "ttft_ms": ttft_ms,
        "decode_tok_s": decode_tok_s,
        "prefill_s": prefill_s,
        "total_s": round(total, 2),
        "tokens": tokens,
    }


def format_benchmark_result(metrics, lang="en"):
    """Format benchmark metrics for the dashboard status area."""
    if not isinstance(metrics, dict):
        return ""
    parts = []
    if metrics.get("ttft_ms") is not None:
        parts.append(f"TTFT {metrics['ttft_ms']:.0f} ms")
    if metrics.get("decode_tok_s") is not None:
        parts.append(f"{metrics['decode_tok_s']:.1f} tok/s")
    if metrics.get("total_s") is not None:
        lbl = "total"
        parts.append(f"{lbl} {metrics['total_s']:.2f} s")
    return "   ·   ".join(parts)


def run_streaming_benchmark(base_url, api_key, model, *, timeout=60, max_tokens=64):
    """Send a small deterministic streaming request and return benchmark metrics."""
    url = _chat_completions_url(base_url)
    if not url:
        raise ValueError("Missing endpoint URL")
    if api_key and not cli._trusted_endpoint_url(url):
        raise ValueError("Endpoint not allowed for API key")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": BENCHMARK_PROMPT}],
        "max_tokens": int(max_tokens),
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = cli.urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    if api_key:
        req.add_unredirected_header("Authorization", "Bearer " + api_key)
    handlers = [cli._SafeRedirectHandler(), cli._BoundedHTTPHandler(), cli._BoundedHTTPSHandler()]
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        handlers.append(cli.urllib.request.ProxyHandler({}))
    opener = cli.urllib.request.build_opener(*handlers)
    timeout_value = max(1.0, float(timeout))
    deadline = time.monotonic() + timeout_value
    started_at = time.monotonic()
    first_token_at = None
    chunk_tokens = 0
    completion_tokens = 0
    reported_tok_s = None
    completed = False
    with cli._open_with_deadline(opener, req, deadline, timeout_value) as resp:
        if getattr(resp, "status", 200) != 200:
            raise ValueError(f"HTTP {getattr(resp, 'status', '?')}")
        for raw_line in resp:
            if time.monotonic() > deadline:
                raise TimeoutError("benchmark timed out")
            if _sse_line_is_done(raw_line):
                completed = True
                break
            chunk = parse_benchmark_sse_line(raw_line)
            if not chunk:
                continue
            usage = chunk.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                try:
                    completion_tokens = max(completion_tokens, int(usage["completion_tokens"]))
                except (TypeError, ValueError):
                    pass
            timings = chunk.get("timings")
            if isinstance(timings, dict) and timings.get("predicted_per_second") is not None:
                reported_tok_s = timings.get("predicted_per_second")
            choices = chunk.get("choices") or []
            if choices and isinstance(choices[0], dict):
                if choices[0].get("finish_reason"):
                    completed = True
                delta = choices[0].get("delta") or {}
                if isinstance(delta, dict):
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if isinstance(piece, str) and piece:
                        if first_token_at is None:
                            first_token_at = time.monotonic()
                        chunk_tokens += 1
    finished_at = time.monotonic()
    if not completed:
        # Un stream cortado daria una velocidad parcial que parece valida.
        raise ValueError("benchmark stream ended early")
    ttft_s = (first_token_at - started_at) if first_token_at is not None else None
    total_s = finished_at - started_at
    return summarize_benchmark(ttft_s, total_s, completion_tokens=completion_tokens,
                               chunk_tokens=chunk_tokens, reported_tok_s=reported_tok_s)


_saved_hf_token = None  # None = llavero sin consultar todavia


def saved_hf_token():
    """Token de Hugging Face del llavero, leido una sola vez por sesion de la UI."""
    global _saved_hf_token
    if _saved_hf_token is None:
        _saved_hf_token = cli.load_hf_token() or ""
    return _saved_hf_token


def forget_saved_hf_token():
    global _saved_hf_token
    _saved_hf_token = None


def task_deadline(kind):
    return TASK_DEADLINE * TASK_DEADLINE_SCALE.get(kind, 1.0)


SESSION_WARNING_SECONDS = 11 * 3600
CATALOG_HEALTH_INTERVAL = 6 * 3600
# Cada cuanto se vuelve a consultar una reserva fallida que no se pudo confirmar.
RESERVATION_RECHECK_SECONDS = 60
# Tras un fallo Colab aun puede asignar la VM: esperas entre negativas hasta darla
# por inexistente (cinco consultas repartidas en 7,5 minutos).
RESERVATION_RECHECK_DELAYS = (30, 60, 120, 240)
# Consultas seguidas sin respuesta antes de dejar de insistir (el aviso se queda).
RESERVATION_MAX_UNANSWERED = 12
CATALOG_HEAD_TIMEOUT = 8


def valid_utilization(value):
    """Uso de la GPU en % (0-100) o None si la lectura no es valida."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if 0 <= value <= 100 else None


def endpoint_activity(session):
    """Huella del trabajo hecho por el motor: ("down"|"unknown"|"ok", huella).

    Dos huellas distintas prueban que hubo peticiones entre ambas. /health solo
    indica que responde. Las consultas propias no alteran la huella:
    - llama-server: /slots (activo por defecto; /metrics exige --metrics) da por
      slot la ultima tarea de inferencia y su avance.
    - vLLM: /metrics publica los contadores de tokens y las peticiones en curso.
    """
    st = cli.load_state()
    url = str(st.get("tunnel_url") or "")
    if not url or st.get("session") != session:
        return "down", None
    root = cli._root_from_v1(url)
    if cli.http_json(root + "/health", timeout=5)[0] != 200:
        return "down", None
    path = "/slots" if st.get("backend", "llamacpp") == "llamacpp" else "/metrics"
    status, body, raw = cli.http_json(root + path, st.get("api_key"), timeout=8)
    if status != 200:
        return "unknown", None
    if path == "/slots":
        rows = [slot for slot in body if isinstance(slot, dict)] if isinstance(body, list) else []
        mark = [json.dumps([slot.get(key) for key in (
            "id", "id_task", "n_prompt_tokens_processed", "next_token")]) for slot in rows
            if "is_processing" in slot]
    else:
        mark = [line for line in raw.splitlines() if line.startswith(
            ("vllm:prompt_tokens_total", "vllm:generation_tokens_total",
             "vllm:num_requests_running", "vllm:num_requests_waiting"))]
    return ("ok", tuple(sorted(mark))) if mark else ("unknown", None)


def remote_status_note(rc=1, out=""):
    rows = [row.strip() for row in str(out or "").splitlines() if row.strip()]
    return rows[-1][:200] if rows else f"status failed (codigo {rc})"


def _head_redirect_allowed(old_url, new_url):
    try:
        old = urllib.parse.urlsplit(str(old_url))
        new = urllib.parse.urlsplit(str(new_url))
    except ValueError:
        return False
    if new.scheme not in ("http", "https") or new.username or new.password:
        return False
    if old.scheme == "https" and new.scheme != "https":
        return False
    old_host = (old.hostname or "").lower()
    new_host = (new.hostname or "").lower()
    if old_host in ("huggingface.co", "www.huggingface.co"):
        if new.scheme != "https":
            return False
        return (new_host == "huggingface.co"
                or new_host.endswith(".huggingface.co")
                or new_host == "hf.co" or new_host.endswith(".hf.co"))
    return new_host == old_host


def _head_request_once(url, deadline):
    try:
        parts = urllib.parse.urlsplit(str(url))
        host = parts.hostname
        port = parts.port
    except ValueError:
        return None, None
    if parts.scheme not in ("http", "https") or not host:
        return None, None
    port = port or (443 if parts.scheme == "https" else 80)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None, None
    sock = None
    try:
        sock = socket.create_connection((host, port), timeout=max(0.05, remaining))
        if parts.scheme == "https":
            context = ssl.create_default_context()
            sock = context.wrap_socket(sock, server_hostname=host)
        path = urllib.parse.quote(parts.path or "/",
                                  safe="/%:@!$&'()*+,;=-._~")
        if parts.query:
            path += "?" + urllib.parse.quote(parts.query,
                                             safe="=&%:@!$'()*+,;/-._~?")
        formatted = f"[{host}]" if ":" in host else host
        host_header = formatted if port in (80, 443) else f"{formatted}:{port}"
        request = (f"HEAD {path} HTTP/1.1\r\nHost: {host_header}\r\n"
                   f"User-Agent: colab-t3/{cli.VERSION}\r\n"
                   "Connection: close\r\n\r\n").encode("ascii")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, None
        sock.settimeout(max(0.05, remaining))
        sock.sendall(request)
        data = b""
        while b"\r\n\r\n" not in data and len(data) < 65536:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, None
            sock.settimeout(max(0.05, remaining))
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
        lines = data.split(b"\r\n")
        pieces = lines[0].decode("latin-1", "replace").split() if lines else []
        status = int(pieces[1]) if len(pieces) >= 2 and pieces[1].isdigit() else None
        location = None
        for line in lines[1:]:
            if b":" not in line:
                continue
            key, value = line.split(b":", 1)
            if key.strip().lower() == b"location":
                location = value.strip().decode("latin-1", "replace")
                break
        return status, location
    except Exception:
        return None, None
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def _catalog_head_status(url, timeout=CATALOG_HEAD_TIMEOUT):
    """HEAD con deadline total y redirects https controlados (anti-slowloris)."""
    timeout = max(0.05, float(timeout))
    deadline = time.monotonic() + timeout
    current = str(url)
    for _ in range(6):
        status, location = _head_request_once(current, deadline)
        if status is None:
            return None
        if status in (301, 302, 303, 307, 308) and location:
            target = urllib.parse.urljoin(current, location)
            if not _head_redirect_allowed(current, target):
                return None
            current = target
            continue
        return status
    return None


def catalog_head_check(path=None, head=None, timeout=CATALOG_HEAD_TIMEOUT):
    """Comprueba con HEAD el catalogo GGUF; separa 404 confirmados de no verificables."""
    sources = []
    if path:
        sources.append(Path(path))
    bundled = ROOT / "catalog.json"
    if bundled not in sources:
        sources.append(bundled)
    rows = None
    source = bundled
    for candidate in sources:
        try:
            rows = json.loads(candidate.read_text(encoding="utf-8-sig"))
            source = candidate
            break
        except (OSError, ValueError):
            continue
    if rows is None:
        return {"missing": [], "unverified": [], "checked": False, "source": str(source)}
    checks = []
    def split_files(value):
        return [part.strip() for part in str(value or "").split(",") if part.strip()]
    for entry in rows if isinstance(rows, list) else []:
        try:
            _name, repo, _kind, _q4, _q6, _kv, _limit, *extras = entry
            projection = extras[0] if extras and extras[0] else ""
            model_file = (extras[1] if len(extras) > 1 and extras[1]
                          else repo.split("/")[1].removesuffix("-GGUF") + "-Q4_K_M.gguf")
            for filename in split_files(model_file) + split_files(projection):
                checks.append((repo, filename,
                               f"https://huggingface.co/{repo}/resolve/main/{filename}"))
        except (ValueError, TypeError, IndexError):
            continue
    check = head or (lambda url: _catalog_head_status(url, timeout=timeout))
    def one(item):
        repo, filename, url = item
        try:
            status = check(url)
        except Exception:
            status = None
        return (repo, filename, status)
    results = []
    if checks:
        with ThreadPoolExecutor(max_workers=min(8, len(checks))) as pool:
            results = list(pool.map(one, checks))
    missing = [item for item in results if item[2] in (404, 410)]
    unverified = [item for item in results if item[2] not in (200, 404, 410)]
    return {"missing": missing, "unverified": unverified, "checked": True, "source": str(source)}


def catalog_missing_files(path=None, head=None, timeout=CATALOG_HEAD_TIMEOUT):
    """Atajo: solo filas con 404/410 confirmado (no incluye errores de red/auth)."""
    return catalog_head_check(path, head=head, timeout=timeout)["missing"]


def gpu_index_for_name(name):
    text = str(name or "").upper()
    for needle, index in GPU_NAME_MATCHERS:
        if needle in text:
            return index
    return None


def notification_sound():
    """Reproduce el aviso sonoro del sistema al encontrar una GPU."""
    if os.name == "nt":
        try:
            import winsound
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            return
        except Exception:
            pass
    QApplication.beep()
CATEGORIES = [
    ("All", "Todos", "All"),
    ("Coding", "Programación", "Coding"),
    ("Reasoning", "Razonamiento", "Reasoning"),
    ("General", "General", "General"),
    ("Vision", "Visión", "Vision"),
]
CATEGORY_LABELS = {
    "All": ("All", "Todos", "Todos"),
    "Coding": ("Coding", "Programación", "Programación"),
    "Reasoning": ("Reasoning", "Razonamiento", "Razoamento"),
    "General": ("General", "General", "Xeral"),
    "Vision": ("Vision", "Visión", "Visión"),
    "External": ("External", "Externo", "Externo"),
}
REASON_TEXT = {
    "unknown-architecture": ("Unknown architecture for vLLM", "Arquitectura desconocida para vLLM", "Arquitectura descoñecida para vLLM"),
    "remote-code": ("Requires remote code (rejected)", "Exige código remoto (rechazado)", "Exixe código remoto (rexeitado)"),
    "unknown-backend": ("Unknown engine", "Motor desconocido", "Motor descoñecido"),
    "backend-unavailable": ("Engine unavailable", "Motor no disponible", "Motor non dispoñible"),
    "gpu-architecture": ("Unsupported GPU architecture", "Arquitectura de GPU no soportada", "Arquitectura de GPU non soportada"),
    "gpu-unverified": ("Unverified GPU architecture", "Arquitectura de GPU sin verificar", "Arquitectura de GPU sen verificar"),
    "vram": ("Not enough VRAM", "VRAM insuficiente", "VRAM insuficiente"),
    "reduce-context": ("Reduce the context", "Reduce el contexto", "Reduce o contexto"),
    "cpu-offload": ("Uses CPU/RAM offload", "Usa offload a CPU/RAM", "Usa offload a CPU/RAM"),
    "tight-vram": ("Tight VRAM", "VRAM ajustada", "VRAM axustada"),
    "unknown-format": ("Unknown format", "Formato desconocido", "Formato descoñecido"),
}
NOTE_TEXT = {
    "Fork oficial de vLLM de Mistral. A100/L4/T4 incompatibles; G4 (SM120) no validada. En H100 de 80 GB el contexto se reduce para dejar memoria a la KV cache.": (
        "Official Mistral vLLM fork. A100/L4/T4 incompatible; G4 (SM120) not validated. On an 80 GB H100 the context is reduced to leave room for the KV cache.",
        "Fork oficial de vLLM de Mistral. A100/L4/T4 incompatibles; G4 (SM120) no validada. En H100 de 80 GB el contexto se reduce para dejar memoria a la KV cache.",
        "Fork oficial de vLLM de Mistral. A100/L4/T4 incompatibles; G4 (SM120) non validada. Nun H100 de 80 GB o contexto redúcese para deixar memoria á KV cache."),
    "El shard ngram se carga en RAM; se pasa como shard adicional.": (
        "The ngram shard is loaded into RAM and passed as an additional shard.",
        "El shard ngram se carga en RAM; se pasa como shard adicional.",
        "O shard ngram cárgase na RAM; pásase como shard adicional."),
    "Arquitectura no verificada para vLLM; no se simula soporte.": (
        "Architecture not verified for vLLM; support is not simulated.",
        "Arquitectura no verificada para vLLM; no se simula soporte.",
        "Arquitectura non verificada para vLLM; non se simula soporte."),
    "Exige codigo remoto (auto_map/trust_remote_code); rechazado por seguridad.": (
        "Requires remote code (auto_map/trust_remote_code); rejected for security.",
        "Exige código remoto (auto_map/trust_remote_code); rechazado por seguridad.",
        "Exixe código remoto (auto_map/trust_remote_code); rexeitado por seguridade."),
    "Sin motor compatible conocido; no se simula soporte.": (
        "No known compatible engine; support is not simulated.",
        "Sin motor compatible conocido; no se simula soporte.",
        "Sen motor compatible coñecido; non se simula soporte."),
    "H100/H200 (SM90) o Blackwell SM100/103": (
        "H100/H200 (SM90) or Blackwell SM100/103",
        "H100/H200 (SM90) o Blackwell SM100/103",
        "H100/H200 (SM90) ou Blackwell SM100/103"),
    "MXFP8 + MXFP4 (expertos)": (
        "MXFP8 + MXFP4 (experts)",
        "MXFP8 + MXFP4 (expertos)",
        "MXFP8 + MXFP4 (expertos)"),
}


def pref_bool(prefs, key, default=False):
    """QSettings convierte 'no'/'off' en True con type=bool; lo interpretamos bien."""
    value = prefs.value(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().casefold()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    return bool(default)


def announce(widget, text, kind=None):
    """Anuncia un cambio de estado/error a lectores de pantalla."""
    text = str(text or "").strip()
    if not text or widget is None:
        return
    try:
        widget.setAccessibleName(text)
        widget.setAccessibleDescription(text)
        event_type = kind if kind is not None else QAccessible.Event.Alert
        QAccessible.updateAccessibility(QAccessibleEvent(widget, event_type))
    except Exception:
        pass


def job_pid_path():
    return cli.state_dir() / "studio-job.json"


def job_script_path():
    return str((ROOT / "colab_t3.py").resolve())


def job_exe_path():
    return str(PY)


def write_job_pid(pid, job, exe=None, script=None, created_at=None):
    try:
        path = job_pid_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        data = {
            "pid": int(pid),
            "job": str(job),
            "exe": str(exe or job_exe_path()),
            "script": str(script or job_script_path()),
            "created_at": float(created_at if created_at is not None else time.time()),
        }
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def clear_job_pid():
    try:
        job_pid_path().unlink(missing_ok=True)
    except OSError:
        pass


def _normalize_proc_path(value):
    if not value:
        return ""
    text = str(value)
    if os.name == "nt":
        try:
            text = os.path.abspath(text)
        except (OSError, ValueError):
            pass
        return os.path.normcase(text).replace("\\", "/")
    return text.replace("\\", "/")


def _cmdline_contains(cmdline, path):
    if not cmdline or not path:
        return False
    text = str(cmdline).replace("\\", "/")
    target = _normalize_proc_path(path)
    if not target:
        return False
    if os.name == "nt":
        text = text.lower()
    pattern = r"(?<![\w./:-])" + re.escape(target) + r"(?![\w./-])"
    return re.search(pattern, text) is not None


def _process_info(pid):
    """Cmdline/argv y hora de arranque del proceso (None si no se puede leer)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if os.name == "nt":
        if cli.run_capture is cli._ORIG_RUN_CAPTURE and not cli._win32_pid_alive(pid):
            return None
        script = (
            # Sin esto la salida usa la pagina OEM y una ruta con acentos no casa.
            "try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}; "
            f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; "
            "if ($p) { Write-Output ([DateTimeOffset]$p.CreationDate).ToUnixTimeSeconds(); "
            "Write-Output $p.CommandLine }"
        )
        try:
            res = cli.run_capture(["powershell.exe", "-NoProfile", "-Command", script], timeout=10)
            lines = [line for line in (res.stdout or "").splitlines() if line.strip()]
            # stderr llega mezclado en stdout: un error no se lee como datos.
            if not lines or getattr(res, "returncode", 0) != 0:
                return None
            created = float(lines[0].strip())
            cmdline = "\n".join(lines[1:]).strip()
            if not cmdline:
                return None
            return {"cmdline": cmdline, "args": None, "created": created}
        except Exception:
            return None
    try:
        cmdline_file = Path(f"/proc/{pid}/cmdline")
        if cmdline_file.exists():
            args = [part.decode("utf-8", "replace")
                    for part in cmdline_file.read_bytes().split(b"\0") if part]
            created = None
            try:
                stat_fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
                start_ticks = int(stat_fields[19])  # campo 22 de /proc/pid/stat
                btime = 0
                for line in Path("/proc/stat").read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("btime "):
                        btime = int(line.split()[1])
                        break
                ticks = os.sysconf("SC_CLK_TCK")
                if btime and ticks:
                    created = btime + start_ticks / float(ticks)
            except (OSError, ValueError, IndexError):
                created = None
            return {"cmdline": " ".join(args), "args": args, "created": created}
    except OSError:
        pass
    # macOS y POSIX sin /proc: misma rama ps que _is_ssh_pid.
    try:
        import datetime
        env = dict(os.environ, LC_ALL="C")
        res = cli.run_capture(["ps", "-p", str(pid), "-o", "lstart=", "-o", "command="],
                              timeout=5, env=env)
        lines = [line.strip() for line in (res.stdout or "").splitlines() if line.strip()]
        if not lines:
            return None
        parts = lines[0].split(None, 5)
        if len(parts) < 6:
            return None
        created = None
        try:
            stamp = datetime.datetime.strptime(" ".join(parts[:5]), "%a %b %d %H:%M:%S %Y")
            created = time.mktime(stamp.timetuple())
        except ValueError:
            created = None
        return {"cmdline": parts[5], "args": None, "created": created}
    except Exception:
        return None


def is_colab_job_pid(pid, job_data=None):
    """PID + ejecutable + ruta exacta del script + hora de arranque."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 1:
        return False
    info = _process_info(pid)
    if not info:
        return False
    data = job_data if isinstance(job_data, dict) else {}
    exe = data.get("exe") or job_exe_path()
    script = data.get("script") or job_script_path()
    args = info.get("args")
    if args is not None:
        normalized = {_normalize_proc_path(arg) for arg in args}
        if _normalize_proc_path(exe) not in normalized or _normalize_proc_path(script) not in normalized:
            return False
    else:
        cmdline = info.get("cmdline", "")
        if not (_cmdline_contains(cmdline, exe) and _cmdline_contains(cmdline, script)):
            return False
    if job_data is not None:
        stored_created = data.get("created_at")
        actual_created = info.get("created")
        if stored_created is None or actual_created is None:
            return False
        try:
            if abs(float(actual_created) - float(stored_created)) > 20.0:
                return False
        except (TypeError, ValueError):
            return False
    return True


def reap_orphan_job():
    """Mata un CLI huerfano de una UI que murio sin cerrar su trabajo."""
    path = job_pid_path()
    if not path.is_file():
        return False
    raw = None
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        pid = int(data.get("pid"))
        job = str(data.get("job") or "")
    except (OSError, ValueError, TypeError, AttributeError):
        clear_job_pid()
        return False
    killed = False
    if job and re.fullmatch(r"[A-Za-z0-9_-]{1,40}", job) and is_colab_job_pid(pid, data):
        cli.kill_process_tree(pid)
        killed = True
    # La comprobacion tarda: si entretanto se lanzo otro trabajo, su registro se queda.
    try:
        current = path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        current = raw
    if current == raw:
        clear_job_pid()
    return killed


def terminate_process_gracefully(pid, poll=None, grace=5.0):
    """SIGTERM/taskkill suave y, si ignora la senal, kill forzado tras la gracia."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return
    if pid <= 1:
        return

    def finished():
        if callable(poll):
            try:
                return poll() is not None
            except Exception:
                return True
        return not cli.pid_alive(pid)

    if finished():
        return
    if os.name == "nt":
        soft_ok = False
        try:
            result = cli.run_capture(["taskkill", "/PID", str(pid), "/T"], timeout=15)
            soft_ok = getattr(result, "returncode", 0) == 0
        except Exception:
            pass
        if soft_ok and not finished():
            deadline = time.monotonic() + max(0.0, grace)
            while time.monotonic() < deadline:
                if finished():
                    return
                time.sleep(0.2)
        if not finished():
            try:
                cli.run_capture(["taskkill", "/PID", str(pid), "/T", "/F"], timeout=15)
            except Exception:
                pass
        return
    import signal
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    deadline = time.monotonic() + max(0.0, grace)
    while time.monotonic() < deadline:
        if finished():
            return
        time.sleep(0.2)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


LOG_MAX_BLOCKS = 1500
LOG_MAX_CHARS = 256 * 1024
LOG_RULES = [
    (re.compile(r"ERROR|Traceback|\[!\]|Fallo|fallido|failed", re.I), "log_error"),
    (re.compile(r"^\[OK\]|^==|Listo\.|OK$|verificad|verified", re.I), "log_ok"),
    (re.compile(r"^\[\.\.\]|^\[\.\]|^\[--\]|^>"), "log_step"),
]


class Studio(QWidget):
    output = Signal(str)
    finished = Signal(int)
    found = Signal(int, object)
    stats = Signal(dict)
    completed = Signal(str, object)
    task_completed = Signal(str, int, object)

    def __init__(self, defer=False):
        super().__init__()
        self.prefs = QSettings(str(cli.state_dir() / "studio.ini"), QSettings.IniFormat)
        self._prefs_error = self.prefs.status() != QSettings.NoError
        self._prefs_warned = False
        lang = str(self.prefs.value("lang", "en") or "en").lower()
        self.lang = lang if lang in bridge.LANGUAGES else "en"
        self.dark = pref_bool(self.prefs, "dark", True)
        self.setObjectName("window")
        self.setWindowTitle("Colab Bridge")
        self.setWindowIcon(QIcon(str(ROOT / "colab.ico")))
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        self._screen_avail = avail
        avail_w = avail.width() if avail else 1140
        avail_h = avail.height() if avail else 950
        # En pantallas pequenas (p. ej. 1366x768 al 150 %) la ventana debe
        # caber en el area util en vez de nacer mas alta que la pantalla.
        min_w = min(640, max(280, avail_w - 40))
        min_h = min(560, max(240, avail_h - 80))
        self.setMinimumSize(min_w, min_h)
        width = min(avail_w, max(min_w, min(1140, avail_w - 40)))
        height = min(avail_h, max(min_h, min(950, avail_h - 80)))
        self.resize(width, height)
        self.buffer = ""
        self.stage = ""
        self.searching_gpu = None
        self.speed_num, self.speed_kind, self.speed = "", "test", ""
        self.job = self.proc = self.info = self.selected = None
        self.starting = False
        self._cancel_requested = False
        self._closing = False
        self._proc_lock = threading.Lock()
        self.last_error = ""
        self._startup_done = False
        self._guide_open = False
        self._pending_version = None
        self._update_prompt_open = False
        self._grid_sig = None
        self._last_log_scroll = 0.0
        self.log_pending = ""
        self.discard_log_line = False
        self.next_poll = 0.0
        saved_gpu = self.prefs.value("gpu", cli.DEFAULT_GPU)
        self.gpu = next((i for i, g in enumerate(GPU_OPTIONS) if g[3] == saved_gpu), 0)
        saved_wait = str(self.prefs.value("wait", "3h") or "3h")
        self.last_wait = saved_wait if saved_wait in WAIT_OPTIONS else "3h"
        self.last_ram = pref_bool(self.prefs, "ram", False)
        self.last_fallback = pref_bool(self.prefs, "gpu_fallback", True)
        self.use_drive = pref_bool(self.prefs, "drive", False)
        self.install_auto = pref_bool(self.prefs, "automatic", False)
        self.page, self.tiles = 0, []
        self.pending = self.cancelled = False
        self.pending_restart = None
        self.google_connected = False
        self._probe_reason = ""
        self._probe_job = ""
        self.api_only = False
        self.client = self.prefs.value("client", "T3 Code")
        if self.client not in bridge.CLIENTS:
            self.client = "T3 Code"
        self.api_only = self.client not in ("T3 Code", "OpenCode")
        self.exit_after_down = False
        try:
            saved_idle = int(self.prefs.value("idle_shutdown_min", 0) or 0)
        except (TypeError, ValueError):
            saved_idle = 0
        self.idle_shutdown_min = saved_idle if saved_idle in IDLE_SHUTDOWN_OPTIONS else 0
        self.gpu_read_at = None
        self._reset_idle_probe()
        self.mark_activity()
        self._last_benchmark = None
        self.retry_at = 0
        self.transcript = []
        self.tasks = set()
        self.task_started = {}
        self.task_finished = {}
        self.task_generations = {}
        self.task_threads = {}
        QApplication.instance().focusWindowChanged.connect(self._watch_input)
        self.completed.connect(self.result)
        self.task_completed.connect(self._task_completed)
        self.catalog_path = cli.state_dir() / "catalog.json"
        self.remote, self.serial, self.polling = None, 0, False
        self.poll_generation = 0
        self.poll_serial = 0
        self.poll_started = 0.0
        self.poll_delay = POLL_INTERVAL
        self.status_failures = 0
        self.offline_streak = 0
        self.server_down_streak = 0
        self._server_down_notified = False
        self._catalog_manual = False
        self._version_manual = False
        self.catalog_health = {}
        # El primer HEAD del catalogo se hace en el siguiente tick, no a +6 h.
        self.next_catalog_check = time.monotonic()
        self.session_started_at = None
        self._log_secrets = []
        self.session = cli.DEFAULT_SESSION
        self.pending = False
        self._recheck_at = 0.0
        self._late_assignment = False
        self._recheck_negatives = 0
        self._recheck_unanswered = 0
        self._recheck_exhausted = False
        self._reservation_error = ""
        self._reservation_retry = None
        self._server_down_retry = None
        self.recovery_superseded = False
        self.started = None
        self._log_scroll_timer = QTimer(self)
        self._log_scroll_timer.setSingleShot(True)
        self._log_scroll_timer.timeout.connect(self._follow_log)
        self._geometry_timer = QTimer(self)
        self._geometry_timer.setSingleShot(True)
        self._geometry_timer.timeout.connect(self._save_geometry)
        self.apply_theme(self.dark)
        self._restore_geometry()
        self._ui_built = False
        self._defer_startup = bool(defer)
        self._state_loaded = not self._defer_startup
        self._last_job_args = None
        self._last_announced_stage = None
        if self._defer_startup:
            self._build_placeholder()
            return
        self.build_ui()

    def _build_placeholder(self):
        """Primer pintado inmediato; build_ui() construye la interfaz despues."""
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(24, 24, 24, 24)
        self.layout_.addStretch()
        title = label("Colab Bridge", "title")
        title.setAlignment(Qt.AlignCenter)
        self.layout_.addWidget(title)
        loading = label(self.t("Loading…", "Cargando…", "Cargando…"), "small")
        loading.setAlignment(Qt.AlignCenter)
        self.layout_.addWidget(loading)
        self.layout_.addStretch()

    def build_ui(self):
        if self._ui_built:
            return
        if hasattr(self, "layout_"):
            while self.layout_.count():
                item = self.layout_.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
        else:
            self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(0)
        head, h = panel(True, "header")
        self.logo = QLabel()
        logo_pix = QPixmap(str(ROOT / "colab-logo.png"))
        if not logo_pix.isNull():
            self.logo.setPixmap(logo_pix.scaled(28, 28, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.logo.setFixedSize(28, 28)
            self.logo.setToolTip("Google Colab")
            self.logo.setAccessibleName("Google Colab")
            h.addWidget(self.logo)
        self.brand = label("Colab Bridge", "brand")
        h.addWidget(self.brand)
        h.addStretch()
        self.balance = label("", "balance")
        self.balance.hide()
        h.addWidget(self.balance)
        self.vm = QPushButton("VM")
        self.vm.setCursor(Qt.PointingHandCursor)
        self.vm.setMinimumWidth(72)
        self.vm_menu = QMenu(self.vm)
        self.vm.setMenu(self.vm_menu)
        card, rows = panel()
        card.setMinimumWidth(310)
        self.vm_title = label("", "strong")
        rows.addWidget(self.vm_title)
        self.vm_rows = {}
        for key in ("GPU", "VRAM", "RAM", "Disk"):
            caption, bar = label(""), QProgressBar()
            bar.setTextVisible(False)
            rows.addWidget(caption)
            rows.addWidget(bar)
            self.vm_rows[key] = caption, bar
        item = QWidgetAction(self.vm_menu)
        item.setDefaultWidget(card)
        self.vm_menu.addAction(item)
        self.vm_refresh = self.vm_menu.addAction("")
        self.vm_refresh.triggered.connect(self.poll)
        h.addWidget(self.vm)
        self.back = button(self.t("←  GPUs", "←  Gráficas"), self.back_to_gpu, "flat")
        h.addWidget(self.back)
        self.login = button(self.t("Connect Google", "Conectar Google"), lambda: self.run(["login"]))
        # Google Identity asset from developers.google.com/static/identity/images/g-logo.png
        self.login.setIcon(QIcon(str(ROOT / "google-g.png")))
        self.login.setIconSize(QSize(20, 20))
        self.login.setStyleSheet("""
            QPushButton { background: white; color: #202124; border: 1px solid #747775; border-radius: 20px; }
            QPushButton:hover { background: #edf4ff; border-color: #4285f4; }
            QPushButton:pressed { background: #d3e3fd; }
            QPushButton:disabled { background: #dedede; color: #666; }
            QPushButton:focus { border: 2px solid #1d4ed8; }
        """)
        h.addWidget(self.login)
        self.release = button(self.t("Release GPU", "Liberar GPU"), self.down, "danger")
        h.addWidget(self.release)
        self.layout_.addWidget(head)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.layout_.addWidget(self.scroll, 1)

        # Consola de actividad del CLI (destacada, oculta hasta pulsar «Ver actividad»).
        self.console, cl = panel(False, "console")
        cl.setContentsMargins(16, 12, 16, 14)
        cl.setSpacing(8)
        chead = QHBoxLayout()
        chead.setSpacing(6)
        chead.addWidget(label(self.t("CLI ACTIVITY", "ACTIVIDAD DEL CLI"), "consoleTitle"))
        chead.addStretch()
        self.copy_log_btn = button(self.t("Copy", "Copiar"), self.copy_log, "flat")
        self.clear_log_btn = button(self.t("Clear", "Limpiar"), self.clear_log, "flat")
        chead.addWidget(self.copy_log_btn)
        chead.addWidget(self.clear_log_btn)
        cl.addLayout(chead)
        self.log = QTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setFixedHeight(150)
        self.log.document().setMaximumBlockCount(LOG_MAX_BLOCKS)
        self.log.setAccessibleName(self.t("CLI activity", "Actividad de la CLI"))
        self.log.setToolTip(self.t("CLI output is in Spanish.", "La salida del CLI está en español."))
        self.log.setPlaceholderText(self.t("CLI output appears here.",
                                           "Aquí aparece la salida del CLI."))
        cl.addWidget(self.log)
        self.console.hide()
        self.layout_.addWidget(self.console)

        footer, f = panel(False, "footer")
        self.alert = label("", "alert", True)
        self.alert.setFocusPolicy(Qt.StrongFocus)
        self.alert.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.alert.setAccessibleName(self.t("Error", "Error"))
        self.alert.hide()
        self.alert_copy = button(self.t("Copy detail", "Copiar detalle"), self.copy_error, "flat")
        self.alert_copy.hide()
        self.alert_retry = button(self.t("Retry", "Reintentar"), self.retry_error, "flat")
        self.alert_retry.hide()
        alert_row = QHBoxLayout()
        alert_row.setSpacing(8)
        alert_row.addWidget(self.alert, 1)
        alert_row.addWidget(self.alert_retry, 0, Qt.AlignTop)
        alert_row.addWidget(self.alert_copy, 0, Qt.AlignTop)
        f.addLayout(alert_row)
        self.progress = ActivityBar()
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName(self.t("Task progress", "Progreso de la tarea"))
        self.progress.hide()
        f.addWidget(self.progress)
        self.hint = HintLabel()
        self.hint.setAccessibleName(self.t("Status", "Estado"))
        self.action = button("", self.next, "primary")
        self.action.setMaximumWidth(290)
        self.cancel = button(self.t("Cancel search", "Cancelar búsqueda"), self.stop, "stop")
        self.cancel.setMinimumWidth(170)
        self.restart_update = button(self.t("Restart now", "Reiniciar ahora"),
                                     self.restart_pending, "primary")
        self.restart_update.hide()
        self.job_time = label("00:00", "jobTime")
        self.job_time.setAlignment(Qt.AlignCenter)
        self.job_time.setMinimumWidth(84)
        self.job_time.hide()
        status_row = row(self.hint, self.job_time, self.cancel, self.restart_update, self.action)
        status_row.setStretch(0, 1)
        f.addLayout(status_row)
        self.auth = QLineEdit()
        self.auth.setEchoMode(QLineEdit.Password)
        self.auth.setAccessibleName(self.t("Google authorization code", "Código de autorización de Google"))
        self.auth.setPlaceholderText(self.t("Paste the Google code", "Pega el código de Google"))
        self.auth.returnPressed.connect(self.send)
        self.authbar, a = panel(True)
        a.setContentsMargins(0, 0, 0, 0)
        self.google_link = button(self.t("Open Google", "Abrir Google"), lambda: QDesktopServices.openUrl(QUrl(self.url)))
        self.send_btn = button(self.t("Send", "Enviar"), self.send)
        self.auth_label = label(self.t("Google code", "Código de Google"), "section")
        self.auth_label.setBuddy(self.auth)
        a.addWidget(self.google_link)
        a.addWidget(self.auth_label)
        a.addWidget(self.auth, 1)
        a.addWidget(self.send_btn)
        self.authbar.hide()
        f.addWidget(self.authbar)
        self.layout_.addWidget(footer)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(28, 10, 28, 12)
        bottom.setSpacing(6)
        self.details = button(self.t("View activity", "Ver actividad"), self.toggle, "flat")
        self.help_btn = button(self.t("Step-by-step guide", "Guía paso a paso"), self.guide, "flat")
        self.options = button(self.t("Options  ▾", "Opciones  ▾"), self.open_menu, "menuBtn")
        self.options_menu = QMenu(self)
        bottom.addWidget(self.details)
        bottom.addWidget(self.help_btn)
        bottom.addStretch()
        bottom.addWidget(self.options)
        self.layout_.addLayout(bottom)

        self.build_menu()
        self.output.connect(self.consume)
        self.finished.connect(self.done)
        self.found.connect(self.results)
        self.stats.connect(self.metrics)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(1000)
        self.show_page(0)
        if pref_bool(self.prefs, "updates", True) and not os.getenv("BRIDGE_OFFLINE"):
            QTimer.singleShot(100, lambda: self.check_version(True))
        if pref_bool(self.prefs, "catalog", True) and not os.getenv("BRIDGE_OFFLINE"):
            QTimer.singleShot(200, lambda: self.sync(True))
        if self._prefs_error:
            self._warn_prefs_failure()
        self._ui_built = True
        if self._defer_startup:
            QTimer.singleShot(0, self.startup)
            QTimer.singleShot(0, self.show_first_run_guide)

    def startup(self):
        """Arranque diferido tras el primer pintado: estado/llavero en segundo plano."""
        if self._startup_done:
            return
        self._startup_done = True
        self._state_loaded = False
        if pref_bool(self.prefs, "reserved", False):
            self._probe_reason = "startup"
        self.hint.setText(self.t("Loading saved state…", "Cargando estado guardado…", "Cargando estado gardado…"))
        self.controls()
        self.background("state", cli.load_state)
        # El reaping de huerfanos puede tardar decenas de segundos en Windows:
        # nunca se hace en el hilo UI ni antes del primer pintado.
        self.background("orphan", reap_orphan_job)
        self.background("catalog-warm",
                        lambda: (tuple(models.catalog("Q4_K_M", self.catalog_path)),
                                 tuple(models.catalog("Q6_K", self.catalog_path))))

    def _handle_startup_state(self, data):
        previous = data if isinstance(data, dict) else {}
        self._state_loaded = True
        self._cancel_reservation_check()
        self.session = previous.get("session") or cli.DEFAULT_SESSION
        self.pending = bool(previous.get("active"))
        self._log_secrets = [previous["api_key"]] if previous.get("api_key") else []
        if previous.get("session_started_at") is not None:
            self.session_started_at = previous.get("session_started_at")
        if self.job:
            self.controls()
            return
        if (previous.get("active") and previous.get("tunnel_mode") in ("ssh", "cloudflared")
                and previous.get("api_key")):
            self.hint.setText(self.t("Checking the previous session…", "Comprobando la sesión anterior…"))
            self.controls()
            self.recover(previous)
        elif previous.get("credential") and not previous.get("api_key") and previous.get("credential_error"):
            self.hint.setText(self.t(
                "Could not read the API key from the system keyring. Unlock it and reopen.",
                "No se pudo leer la clave de API del llavero. Desbloquéalo y vuelve a abrir."))
            self.error(self.t(
                "Keyring unavailable: the previous session could not be recovered automatically.",
                "Llavero no disponible: la sesión anterior no se pudo recuperar automáticamente."))
            self.pending = False
        elif self.pending or pref_bool(self.prefs, "reserved", False):
            self._probe_reason = "startup"
            self.hint.setText(self.t("Checking whether a Colab VM is active…", "Comprobando si hay una VM activa en Colab…"))
            self.controls()
            self.probe()
        else:
            self.hint.setText(self.intro_hint())
            self.controls()

    # ------------------------------------------------------------------ i18n y tema
    def t(self, en, es, gl=None):
        if self.lang == "gl":
            return gl if gl is not None else galician.TEXT.get(es, es)
        return es if self.lang == "es" else en

    def category_label(self, value):
        key = models.normalize_category(value)
        labels = CATEGORY_LABELS.get(key)
        if labels:
            return self.t(*labels)
        return str(value)

    def reason_label(self, reason):
        texts = REASON_TEXT.get(reason)
        return self.t(*texts) if texts else str(reason)

    def note_label(self, text):
        texts = NOTE_TEXT.get(text)
        return self.t(*texts) if texts else str(text)

    def save_preference(self, key, value):
        self.prefs.setValue(key, value)
        self.prefs.sync()
        if self.prefs.status() != QSettings.NoError:
            self._warn_prefs_failure()
            return False
        return True

    def _warn_prefs_failure(self):
        if getattr(self, "_prefs_warned", False):
            return
        self._prefs_warned = True
        message = self.t(
            "Settings could not be saved. Check that studio.ini is writable.",
            "No se pudo guardar la configuración. Comprueba que studio.ini se pueda escribir.",
            "Non se puido gardar a configuración. Comproba que studio.ini se poida escribir.")
        if not hasattr(self, "alert"):
            return
        self.error(message)

    def _capture_page_state(self):
        snapshot = {}
        if self.page == 0 and hasattr(self, "wait"):
            snapshot.update(wait=self.wait.currentText(), ram=self.ram.isChecked(),
                            drive=self.drive.isChecked(), automatic=self.automatic.isChecked())
        elif self.page == 1 and hasattr(self, "query"):
            selected = None
            if self.selected:
                previous, context = self.selected
                selected = (getattr(previous, "repo", ""), getattr(previous, "file", ""), context)
            snapshot.update(query=self.query.text(), remote=self.remote,
                            quant=self.quant.currentText(), context=self.context.currentText(),
                            kv_cache=self.kv_cache.currentData(),
                            backend=self.backend.currentData(), category=self.category.currentData(),
                            vision=self.vision.isChecked(), fits_only=self.fits_only.isChecked(),
                            selected=selected)
        return snapshot

    def _focus_key(self, widget):
        if widget is None:
            return None
        for name in ("action", "cancel", "restart_update", "back", "login", "release",
                     "help_btn", "details", "options", "copy_log_btn", "clear_log_btn",
                     "auth", "send_btn", "google_link", "log", "wait", "ram", "drive",
                     "automatic", "destination", "quant", "context", "kv_cache", "category", "backend",
                     "vision", "fits_only", "query", "alert_copy"):
            if getattr(self, name, None) is widget:
                return (name, 0)
        for index, tile in enumerate(self.tiles):
            if tile is widget:
                return ("tile", index)
        return None

    def _restore_focus(self, focus_key):
        if not focus_key:
            return
        name, index = focus_key
        widget = None
        if name == "tile":
            if 0 <= index < len(self.tiles):
                widget = self.tiles[index]
        else:
            widget = getattr(self, name, None)
        if widget is not None and widget.isVisible() and widget.isEnabled():
            widget.setFocus(Qt.OtherFocusReason)

    def _restore_page_state(self, snapshot):
        if not snapshot:
            return
        if self.page == 0 and hasattr(self, "wait"):
            if snapshot.get("wait") in WAIT_OPTIONS:
                self.wait.setCurrentText(snapshot["wait"])
                self.last_wait = snapshot["wait"]
            self.ram.setChecked(bool(snapshot.get("ram")))
            self.drive.setChecked(bool(snapshot.get("drive")))
            self.automatic.setChecked(bool(snapshot.get("automatic")))
            self.use_drive = bool(snapshot.get("drive"))
            self.install_auto = bool(snapshot.get("automatic"))
            self.last_ram = bool(snapshot.get("ram"))
        elif self.page == 1 and hasattr(self, "query"):
            widgets = [self.quant, self.context, self.kv_cache, self.category, self.backend, self.vision, self.fits_only]
            for widget in widgets:
                widget.blockSignals(True)
            try:
                category = snapshot.get("category") or "All"
                self.quant.setCurrentText(snapshot.get("quant") or "Q4_K_M")
                self.context.setCurrentText(snapshot.get("context") or "Auto")
                kv_index = self.kv_cache.findData(snapshot.get("kv_cache") or "auto")
                if kv_index >= 0:
                    self.kv_cache.setCurrentIndex(kv_index)
                backend_index = self.backend.findData(snapshot.get("backend"))
                if backend_index >= 0:
                    self.backend.setCurrentIndex(backend_index)
                if self.category.findData(category) < 0:
                    self.category.addItem(self.category_label(category), category)
                self.category.setCurrentIndex(self.category.findData(category))
                self.vision.setChecked(bool(snapshot.get("vision", True)))
                self.fits_only.setChecked(bool(snapshot.get("fits_only")))
                self.query.setText(snapshot.get("query") or "")
                self.remote = snapshot.get("remote")
            finally:
                for widget in widgets:
                    widget.blockSignals(False)
            self.refresh()
            selected = snapshot.get("selected")
            if selected:
                repo, file_name, _context = selected
                for index, tile in enumerate(self.tiles):
                    if not tile.isEnabled() or not hasattr(tile, "model_ref"):
                        continue
                    if tile.model_ref == (repo, file_name):
                        model, context = tile.model_ctx
                        self.choose(index, model, context)
                        break

    def set_language(self, code):
        if code not in bridge.LANGUAGES or code == self.lang:
            return
        # Durante la busqueda de GPU se puede cambiar el idioma sin detenerla.
        if self.job and not (self.page == 0 and self.job == "reserve"):
            return
        snapshot = self._capture_page_state()
        focus_key = self._focus_key(QApplication.focusWidget())
        self.lang = code
        self.apply_language(snapshot, focus_key)
        self.save_preference("lang", code)
        if self.job:
            self.retranslate_stage()
            self.controls()
            self.tick()

    def retranslate_stage(self):
        if self.job != "reserve":
            return
        now = time.monotonic()
        if getattr(self, "retry_deadline", 0) > now:
            self.stage = self.t("No capacity · Retrying in", "Sin capacidad · Nuevo intento en")
        elif self.searching_gpu:
            self.stage = self.t("Requesting GPU", "Solicitando GPU") + "  ·  " + self.searching_gpu
        else:
            self.stage = self.t("Searching for a GPU on Colab", "Buscando GPU en Colab")

    def update_vm(self, info):
        self.vm.setToolTip(self.t("VM resources", "Recursos de la VM"))
        self.vm_refresh.setText(self.t("Refresh", "Actualizar"))
        self.vm_title.setText(info.get("gpu_name") or self.t("VM resources", "Recursos de la VM"))
        for key, (caption, bar) in self.vm_rows.items():
            name = self.t("Local disk", "Disco local") if key == "Disk" else key
            try:
                if key == "GPU":
                    used, total = valid_utilization(info["utilization"]), 100
                    if used is None:
                        raise ValueError("utilization")
                    detail = f"{used:g} %"
                else:
                    if key == "VRAM":
                        total = info["vram_gib"]
                        used = max(0, total - info["free_gib"])
                    else:
                        total = info[key.lower() + "_total"] / 2**30
                        used = info[key.lower() + "_used"] / 2**30
                    detail = f"{used:.1f} / {total:.1f} GiB"
                percent = round(100 * used / total)
            except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
                detail, percent = "—", 0
            caption.setText(f"{name}    {detail}")
            bar.setAccessibleName(name)
            bar.setAccessibleDescription(f"{name} {detail}")
            bar.setValue(min(100, max(0, percent)))
            bar.setVisible(detail != "—")

    def notify_gpu_found(self, info):
        name = (info or {}).get("gpu_name") or "GPU"
        if pref_bool(self.prefs, "notify_gpu", True):
            try:
                notification_sound()
            except Exception:
                pass
            QApplication.alert(self, 0)
        self.hint.setText(self.t(
            f"GPU found: {name} · choose a model",
            f"GPU encontrada: {name} · elige un modelo",
            f"GPU atopada: {name} · escolle un modelo"))

    def refresh_balance(self):
        self.balance.setText(bridge.usage(getattr(self, "usage_raw", ""), self.lang, compact=True))
        self.balance.setToolTip(self.t("Hourly usage across all Colab sessions",
                                       "Consumo por hora de todas las sesiones de Colab"))
        self.balance.setVisible(self.width() > 880 and bool(self.balance.text()))

    def apply_language(self, snapshot=None, focus_key=None):
        self.update_vm(self.info or {})
        self.refresh_balance()
        self.back.setText(self.t("←  GPUs", "←  Gráficas"))
        self.release.setText(self.t("Release GPU", "Liberar GPU"))
        self.restart_update.setText(self.t("Restart now", "Reiniciar ahora"))
        self.login.setText(self.t("Google connected", "Google conectado") if self.google_connected
                           else self.t("Connect Google", "Conectar Google"))
        self.cancel.setText(self.t("Cancel search", "Cancelar búsqueda"))
        self.auth.setAccessibleName(self.t("Google authorization code", "Código de autorización de Google"))
        self.auth_label.setText(self.t("Google code", "Código de Google"))
        self.auth.setPlaceholderText(self.t("Paste the Google code", "Pega el código de Google"))
        self.google_link.setText(self.t("Open Google", "Abrir Google"))
        self.send_btn.setText(self.t("Send", "Enviar"))
        self.details.setText(self.t("Hide activity", "Ocultar actividad") if self.console.isVisible()
                             else self.t("View activity", "Ver actividad"))
        self.help_btn.setText(self.t("Step-by-step guide", "Guía paso a paso"))
        self.options.setText(self.t("Options  ▾", "Opciones  ▾"))
        self.copy_log_btn.setText(self.t("Copy", "Copiar"))
        self.clear_log_btn.setText(self.t("Clear", "Limpiar"))
        self.alert_copy.setText(self.t("Copy detail", "Copiar detalle"))
        self.alert_retry.setText(self.t("Retry", "Reintentar"))
        self.alert.setAccessibleName(self.t("Error", "Error"))
        self.progress.setAccessibleName(self.t("Task progress", "Progreso de la tarea"))
        self.hint.setAccessibleName(self.t("Status", "Estado"))
        self.log.setAccessibleName(self.t("CLI activity", "Actividad de la CLI"))
        self.log.setToolTip(self.t("CLI output is in Spanish.", "La salida del CLI está en español."))
        self.log.setPlaceholderText(self.t("CLI output appears here.",
                                           "Aquí aparece la salida del CLI."))
        self.build_menu()
        self.show_page(self.page)
        self._restore_page_state(snapshot)
        if self.job:
            self.controls()
        self._restore_focus(focus_key)
        if focus_key:
            QTimer.singleShot(0, lambda key=focus_key: self._restore_focus(key))

    def preference(self, key, value):
        self.save_preference(key, value)
        if key == "dark":
            self.apply_theme(value)

    def _restore_geometry(self):
        raw = self.prefs.value("geometry")
        if raw is None:
            return
        try:
            restored = self.restoreGeometry(raw)
        except TypeError:
            restored = False
        if restored:
            self._clamp_geometry()

    def _clamp_geometry(self):
        available = self._screen_avail
        if available is None:
            return
        rect = self.frameGeometry()
        width = min(rect.width(), available.width())
        height = min(rect.height(), available.height())
        x = max(available.left(), min(rect.left(), available.right() - width + 1))
        y = max(available.top(), min(rect.top(), available.bottom() - height + 1))
        self.setMinimumSize(min(self.minimumWidth(), width),
                            min(self.minimumHeight(), height))
        self.setGeometry(x, y, width, height)

    def _save_geometry(self):
        self.save_preference("geometry", self.saveGeometry())

    def apply_theme(self, dark):
        self.dark = bool(dark)
        ui_theme.set_dark(self.dark)
        self.setProperty("dark", self.dark)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_style())
        for widget in self.findChildren(QWidget):
            widget.update()

    def build_menu(self):
        self.options_menu.clear()
        self.job_actions = []
        for text, cmd in [(self.t("Status", "Estado"), "status"), (self.t("Logs", "Registros"), "logs"),
                          (self.t("Configure OpenCode", "Configurar OpenCode"), "configure"),
                          (self.t("Diagnostics", "Diagnóstico"), "doctor"), (self.t("Prepare", "Preparar"), "setup")]:
            action = self.options_menu.addAction(text, lambda checked=False, c=cmd: self.extra(c))
            self.job_actions.append(action)
        self.config_action = self.job_actions[2]
        self.options_menu.addSeparator()
        for text, key, default in [(self.t("Dark theme", "Tema oscuro"), "dark", True),
                                   (self.t("Release GPU on close", "Liberar GPU al cerrar"), "auto_down", False),
                                   (self.t("Notify when GPU is found", "Avisar al encontrar GPU",
                                           "Avisar ao atopar GPU"), "notify_gpu", True),
                                   (self.t("GPU fallback if unavailable", "Respaldo GPU si no hay stock",
                                           "Respaldo GPU se non hai stock"), "gpu_fallback", True),
                                   (self.t("Reconnect SSH", "Reconectar SSH"), "reconnect", True),
                                   (self.t("Check for updates on launch", "Buscar versiones al abrir"), "updates", True),
                                   (self.t("Refresh catalog on launch", "Actualizar catálogo al abrir"), "catalog", True)]:
            action = self.options_menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(pref_bool(self.prefs, key, default))
            action.toggled.connect(lambda checked, k=key: self.preference(k, checked))
        self.options_menu.addAction(self.t("Hugging Face token…", "Token de Hugging Face…"),
                                    self.hf_token_dialog)
        self.idle_menu = self.options_menu.addMenu(
            self.t("Auto-release when idle", "Liberar automáticamente al estar inactivo"))
        idle_group = QActionGroup(self.idle_menu)
        idle_group.setExclusive(True)
        for minutes in IDLE_SHUTDOWN_OPTIONS:
            label_text = (self.t("Off", "Desactivado") if minutes == 0
                          else f"{minutes} min")
            idle_action = self.idle_menu.addAction(label_text)
            idle_action.setCheckable(True)
            idle_action.setChecked(self.idle_shutdown_min == minutes)
            idle_group.addAction(idle_action)
            idle_action.triggered.connect(lambda checked=False, m=minutes: self.set_idle_shutdown(m))
        self.options_menu.addSeparator()
        self.language_menu = self.options_menu.addMenu(self.t("Language", "Idioma"))
        group = QActionGroup(self.language_menu)
        group.setExclusive(True)
        for code, name in bridge.LANGUAGES.items():
            action = self.language_menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(code == self.lang)
            group.addAction(action)
            action.triggered.connect(lambda checked=False, c=code: self.set_language(c))
        self.options_menu.addAction(self.t("Refresh catalog now", "Actualizar catálogo ahora"), lambda: self.sync(False))
        self.options_menu.addAction(self.t("Check for updates now", "Buscar actualizaciones ahora"), lambda: self.check_version(False))
        self.sync_menu_state()

    def sync_menu_state(self):
        busy = bool(getattr(self, "job", None))
        loading = not getattr(self, "_state_loaded", True)
        for action in getattr(self, "job_actions", []):
            action.setEnabled(not busy and not loading)
        if hasattr(self, "config_action"):
            self.config_action.setEnabled(not busy and not loading and not getattr(self, "api_only", False))
        if hasattr(self, "language_menu"):
            allow_language = not loading and ((not busy) or (getattr(self, "page", None) == 0 and self.job == "reserve"))
            self.language_menu.setEnabled(allow_language)

    def open_menu(self):
        self.sync_menu_state()
        self.options_menu.exec(self.options.mapToGlobal(QPoint(0, self.options.height() + 4)))

    def _has_hf_token(self):
        try:
            return bool(cli._local_hf_token())
        except cli.ToolError:
            return False

    def hf_token_dialog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(self.t("Hugging Face token", "Token de Hugging Face"))
        dialog.setMinimumWidth(420)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        status_label = label("", "small", True)
        layout.addWidget(status_label)
        info_label = label(
            self.t("The token is stored in the system keyring and never displayed in plain text.",
                   "El token se guarda en el llavero del sistema y nunca se muestra en texto plano."),
            "small", True)
        layout.addWidget(info_label)
        token_edit = QLineEdit()
        token_edit.setEchoMode(QLineEdit.Password)
        token_edit.setPlaceholderText("hf_...")
        token_edit.setAccessibleName(self.t("Hugging Face token", "Token de Hugging Face"))
        layout.addWidget(token_edit)

        def refresh_status():
            env_set = bool((os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip())
            keyring_set = bool(cli.load_hf_token())
            if env_set:
                status_label.setText(self.t(
                    "Configured via environment variable (HF_TOKEN / HUGGING_FACE_HUB_TOKEN).",
                    "Configurado mediante variable de entorno (HF_TOKEN / HUGGING_FACE_HUB_TOKEN)."))
            elif keyring_set:
                status_label.setText(self.t(
                    "Configured in the system keyring.",
                    "Configurado en el llavero del sistema."))
            else:
                status_label.setText(self.t(
                    "No token saved.",
                    "No hay ningún token guardado."))

        def do_save():
            raw = token_edit.text().strip()
            if not raw:
                status_label.setText(self.t("Enter a valid Hugging Face token.",
                                            "Introduce un token de Hugging Face válido."))
                return
            try:
                cli.save_hf_token(raw)
            except cli.ToolError as exc:
                status_label.setText(str(exc))
                return
            forget_saved_hf_token()
            if raw not in self._log_secrets:
                self._log_secrets.append(raw)
            token_edit.clear()
            refresh_status()
            self.hint.setText(self.t("Token saved to the system keyring.",
                                     "Token guardado en el llavero del sistema."))
            dialog.accept()

        def do_clear():
            if cli.clear_hf_token():
                forget_saved_hf_token()
                token_edit.clear()
                refresh_status()
                self.hint.setText(self.t("Token removed from the system keyring.",
                                         "Token eliminado del llavero del sistema."))
            else:
                status_label.setText(self.t("Could not remove the token from the keyring.",
                                            "No se pudo eliminar el token del llavero."))

        refresh_status()
        save_btn = button(self.t("Save", "Guardar"), do_save, "primary")
        clear_btn = button(self.t("Clear", "Borrar"), do_clear)
        cancel_btn = button(self.t("Cancel", "Cancelar"), dialog.reject)
        layout.addLayout(row(clear_btn, None, cancel_btn, save_btn))
        dialog.exec()

    def set_idle_shutdown(self, minutes):
        try:
            value = int(minutes)
        except (TypeError, ValueError):
            value = 0
        if value not in IDLE_SHUTDOWN_OPTIONS:
            value = 0
        self.idle_shutdown_min = value
        self.save_preference("idle_shutdown_min", value)
        self.mark_activity()

    def mark_activity(self):
        self.last_activity_at = time.monotonic()
        self._idle_shutdown_triggered = False
        self._idle_retry_at = 0.0
        self._idle_blind_since = None

    def _reset_idle_probe(self):
        self._idle_mark = self._idle_probe_at = None
        self._idle_verdict = ""

    def _watch_input(self, window):
        """Vigila la entrada en las ventanas de la app (principal y dialogos)."""
        if window is not None:
            window.installEventFilter(self)

    def showEvent(self, event):
        super().showEvent(event)
        self._watch_input(self.windowHandle())

    def eventFilter(self, _watched, event):
        # spontaneous(): llega del sistema, no lo ha generado la propia app.
        if event.type() in INPUT_EVENTS and event.spontaneous():
            self.mark_activity()
        return False

    def _idle_watch(self):
        return self.idle_shutdown_min > 0 and self.has_gpu()

    def _note_gpu_reading(self, info):
        """Anota una lectura valida de uso: la senal habitual del uso externo."""
        value = valid_utilization(info.get("utilization"))
        if value is None:
            return
        self.gpu_read_at = time.monotonic()
        if value > 5.0:
            self.mark_activity()

    def _probe_idle_endpoint(self, now):
        """Pregunta en segundo plano si el endpoint ha trabajado (solo a ciegas)."""
        self._idle_probe_at = now
        self._idle_verdict = ""
        session = self.session
        token = (session, getattr(self, "_session_epoch", 0))
        def read():
            try:
                return token, endpoint_activity(session)
            except Exception:
                return token, ("unknown", None)
        self.background("idle-probe", read)

    def _note_idle_probe(self, data):
        if not isinstance(data, tuple) or self.job:
            return
        token, (verdict, mark) = data
        if token != (self.session, getattr(self, "_session_epoch", 0)):
            return  # De otra sesion.
        previous = self._idle_mark
        if verdict == "ok" and previous is None:
            verdict = "unknown"  # Sin huella anterior no se sabe si hubo peticiones.
        elif verdict == "ok" and mark != previous:
            self.mark_activity()
        if mark is not None:
            self._idle_mark = mark
        self._idle_verdict = verdict

    def _check_idle_shutdown(self, now=None):
        minutes = getattr(self, "idle_shutdown_min", 0)
        if minutes <= 0 or getattr(self, "_idle_shutdown_triggered", False):
            return False
        if not self.has_gpu() or self.job or not getattr(self, "_state_loaded", True):
            return False
        if "chat" in self.tasks or "benchmark" in self.tasks:
            return False
        if now is None:
            now = time.monotonic()
        blind = self.gpu_read_at is None or now - self.gpu_read_at > IDLE_READING_MAX_AGE
        if not blind:
            self._idle_blind_since = None
            self._reset_idle_probe()
        elif "idle-probe" in self.tasks:
            return False
        elif self._idle_probe_at is None or now - self._idle_probe_at >= IDLE_PROBE_INTERVAL:
            # Durante toda la espera: una peticion externa la reinicia al ocurrir.
            self._probe_idle_endpoint(now)
            return False
        last = getattr(self, "last_activity_at", now)
        if now - last < minutes * 60 or now < self._idle_retry_at:
            return False
        if blind:
            if self._idle_blind_since is None:
                self._idle_blind_since = now
            grace = IDLE_BLIND_MAX if self._idle_verdict == "unknown" else IDLE_BLIND_GRACE
            if now - self._idle_blind_since < grace:
                return False
            if self._idle_probe_at - self._idle_blind_since < grace:
                # Ultima consulta, siempre posterior al fin del margen.
                self._probe_idle_endpoint(now)
                return False
        self._idle_shutdown_triggered = True
        msg = self.t(
            f"Idle for {minutes} min; releasing GPU automatically.",
            f"Inactivo durante {minutes} min; liberando GPU automáticamente.",
            f"Inactivo durante {minutes} min; liberando GPU automaticamente.")
        self.append_log(f"[idle] {msg}\n")
        self.hint.setText(msg)
        self.run(["down", "--session", self.session])
        return True

    # ------------------------------------------------------------------ guía y segunda plano
    def choose_client(self, name):
        if name not in bridge.CLIENTS:
            return
        changed = name != getattr(self, "client", None)
        self.client = name
        self.api_only = name not in ("T3 Code", "OpenCode")
        if hasattr(self, "tip"):
            self.tip.setText(bridge.client_text(name, self.lang))
        if changed:
            self.save_preference("client", name)
        self.controls()

    def guide_stage(self, app=False):
        if self.page == 0:
            return 1 if self.google_connected else 0
        if self.page == 1:
            return 2
        return 4 if app else 3

    def guide_html(self, title, steps, active, expanded=None):
        c = colors()
        arrow = "▶ " + self.t("You are here", "Estás aquí")
        cards = []
        for i, (step_title, body) in enumerate(steps):
            is_active = i == active
            bg = c["guide_accent_card"] if is_active else c["guide_card"]
            bar = c["accent"] if is_active else c["guide_border"]
            badge = (f'<span style="color:{c["accent"]}; font-size:11px; font-weight:700;">&nbsp;&nbsp;{arrow}</span>'
                     if is_active else "")
            heading = f"{i + 1}. {html.escape(step_title)}"
            if expanded is not None:
                marker = "−" if expanded == i else "+"
                heading = f'<a style="color:{c["guide_text"]}; text-decoration:none" href="step:{i}">{marker} &nbsp; {heading}</a>'
                if expanded != i:
                    body = ""
            cards.append(
                f'<table width="100%" cellspacing="0" cellpadding="12" border="0" bgcolor="{bg}">'
                f'<tr><td width="4" bgcolor="{bar}"></td><td>'
                f'<div style="font-size:15px; font-weight:700; color:{c["guide_text"]};">{heading}{badge}</div>'
                f'<div style="font-size:13px; color:{c["guide_muted"]}; margin-top:5px;">{html.escape(body)}</div>'
                f'</td></tr></table>'
                f'<p style="margin:0; font-size:9px;">&nbsp;</p>')
        return (f'<html><body style="color:{c["guide_text"]}; font-family:\'Segoe UI\'; margin:6px;">'
                f'<div style="font-size:19px; font-weight:700; color:{c["guide_hi"]}; margin-bottom:10px;">{html.escape(title)}</div>'
                + "".join(cards) + "</body></html>")

    def show_first_run_guide(self):
        if self.isVisible() and not pref_bool(self.prefs, "app_guide_seen", False):
            self.guide()

    def guide(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(self.t("Step-by-step guide · Where you step in", "Guía paso a paso · Cuándo intervienes tú"))
        screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen else None
        avail_w = available.width() if available else 800
        avail_h = available.height() if available else 900
        dialog.resize(min(720, max(240, avail_w - 40)),
                      max(min(240, avail_h - 40), min(800, avail_h - 80)))
        dialog.setMinimumSize(min(540, max(240, avail_w - 40)),
                              min(480, max(200, avail_h - 60)))
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)
        layout.addWidget(label(self.t("Choose a guide", "Elige una guía"), "section"))
        picker = Select()
        picker.setAccessibleName(self.t("Guide", "Guía"))
        picker.setMinimumContentsLength(26)
        picker.addItem(self.t("The app · Colab Bridge", "La aplicación · Colab Bridge"), "__app__")
        for name in bridge.CLIENTS:
            picker.addItem(self.t("Connect: ", "Conectar: ") + name, name)
        layout.addWidget(picker)
        body = QTextBrowser()
        body.setObjectName("guideBody")
        layout.addWidget(body, 1)
        def display(index=None):
            key = picker.currentData()
            if key == "__app__":
                steps = bridge.app_steps(self.lang)
                title = self.t("Using Colab Bridge", "Uso de Colab Bridge")
                active = self.guide_stage(app=True)
            else:
                steps = bridge.client_steps(key, self.lang)
                title = self.t("Connecting ", "Conectar ") + key
                active = self.guide_stage()
            # Todas las secciones se muestran ya desplegadas, sin tener que pulsar cada paso.
            body.setHtml(self.guide_html(title, steps, active))

        picker.currentIndexChanged.connect(display)
        display()
        layout.addWidget(button(self.t("Got it", "Entendido"), dialog.accept, "primary"))
        self._guide_open = True
        self.guide_dialog = dialog
        try:
            dialog.exec()
        finally:
            self._guide_open = False
            self.guide_dialog = None
            # Se marca al cerrar la guia, no antes de mostrarla.
            self.save_preference("app_guide_seen", True)
        pending = self._pending_version
        self._pending_version = None
        if pending is not None:
            QTimer.singleShot(0, lambda data=pending: self._offer_update(data))

    def background(self, kind, fn):
        if kind in self.tasks:
            return False
        generation = self.task_generations.get(kind, 0) + 1
        self.task_generations[kind] = generation
        self.tasks.add(kind)
        self.task_started[kind] = time.monotonic()
        self.task_finished.pop(kind, None)
        def worker():
            data = None
            try:
                data = fn()
            except Exception as exc:
                data = exc
            finally:
                # El resultado lleva generacion: si la tarea caduco o se
                # reemplazo, el hilo viejo no pisa el estado nuevo.
                self.task_completed.emit(kind, generation, data)
        thread = threading.Thread(target=worker, daemon=True)
        self.task_threads[kind] = thread
        thread.start()
        return True

    def _expire_task(self, kind):
        threads = getattr(self, "task_threads", {})
        thread = threads.get(kind)
        if kind in EFFECTFUL_TASKS and thread is not None and thread.is_alive():
            # No se libera el kind mientras el hilo con efectos siga vivo:
            # evita lanzar un chat o una descarga duplicados.
            return False
        threads.pop(kind, None)
        self.tasks.discard(kind)
        self.task_started.pop(kind, None)
        self.task_finished.pop(kind, None)
        self.task_generations[kind] = self.task_generations.get(kind, 0) + 1
        if kind == "chat" and hasattr(self, "chat_send"):
            self.chat_send.setEnabled(True)
        elif kind == "benchmark" and hasattr(self, "benchmark_btn"):
            self.benchmark_btn.setEnabled(True)
            self.benchmark_label.setText(self.t("Benchmark failed.", "Error al medir la velocidad."))
        elif kind == "recover":
            # Sin respuesta es un fallo mas: se comprueba la VM y se avisa.
            self.result(kind, TimeoutError(self.t(
                "Could not confirm the previous session. Check Status in Options.",
                "No se pudo confirmar la sesión anterior. Comprueba Estado en Opciones.")))
        return True

    def _task_completed(self, kind, generation, data):
        if self.task_generations.get(kind) != generation:
            return
        # El hilo emisor ya termino; se retira para poder cerrar el kind.
        getattr(self, "task_threads", {}).pop(kind, None)
        started = self.task_started.get(kind)
        if started is not None and time.monotonic() - started >= task_deadline(kind):
            self._expire_task(kind)
            return
        self.result(kind, data)

    def sync(self, silent):
        if not silent:
            self._catalog_manual = True
        self.background("catalog", lambda: bridge.sync_catalog(self.catalog_path))

    def check_version(self, silent):
        if not silent:
            self._version_manual = True
        self.background("version", lambda: bridge.latest(cli.VERSION))

    def check_catalog_health(self):
        if os.getenv("BRIDGE_OFFLINE"):
            return
        self.background("catalog-health", lambda: catalog_head_check(self.catalog_path))

    def _restart_blocked(self):
        active_server = isinstance(self.info, dict) and self.info.get("server_running")
        return bool(self.job or self.pending or active_server)

    def restart_pending(self):
        if self.pending_restart is not None:
            self.restart(self.pending_restart)

    def restart(self, executable):
        executable = Path(executable)
        self.pending_restart = executable
        if self._restart_blocked():
            self.error(self.t("Update installed. Release the active session before restarting.",
                              "Actualización instalada. Libera la sesión activa antes de reiniciar."))
            self.controls()
            return
        command = bridge.restart_script(executable, os.getpid())
        try:
            started = QProcess.startDetached("powershell.exe", [
                "-NoProfile", "-WindowStyle", "Hidden", "-Command", command])
        except Exception as exc:
            self.error(str(exc))
            self.controls()
            return
        if not started:
            self.error(self.t("Could not restart the updated application.",
                              "No se pudo reiniciar la aplicación actualizada."))
            self.controls()
            return
        self.hint.setText(self.t("Update installed. Restarting…", "Actualización instalada. Reiniciando…"))
        QApplication.quit()

    def _schedule_recheck(self, delay=None):
        if delay is None:
            delay = min(RESERVATION_RECHECK_DELAYS[-1],
                        RESERVATION_RECHECK_SECONDS * 2 ** self._recheck_unanswered)
        self._recheck_at = time.monotonic() + delay

    def _cancel_reservation_check(self):
        """Termina la serie y descarta la consulta en vuelo, que ya no dice como queda la VM."""
        self._recheck_at = 0.0
        self._late_assignment = False
        self._recheck_exhausted = False
        self._recheck_negatives = self._recheck_unanswered = 0
        self._expire_task("probe")
        self._probe_reason = ""

    def _resume_reservation_check(self):
        """Reanuda desde cero una serie que se agoto sin respuesta de Colab."""
        self._late_assignment = True
        self._recheck_negatives = self._recheck_unanswered = 0
        # Por si la consulta que sigue se pierde.
        self._schedule_recheck()

    def _probe_after_action(self):
        """Colab acaba de responder a otra accion: aclara una reserva guardada sin GPU."""
        if self._late_assignment or not pref_bool(self.prefs, "reserved", False):
            return
        if self._recheck_exhausted:
            self._resume_reservation_check()
        elif self.has_gpu():
            return
        self._probe_reason = "recheck"
        self.probe()

    def _discard_poll(self):
        """Un sondeo lanzado antes de aparecer la VM diria que no existe."""
        self.poll_generation += 1
        self.poll_serial += 1
        self.polling = False
        self.poll_started = 0.0
        self.next_poll = 0

    def _check_unconfirmed_reservation(self, now):
        """Repite en silencio la consulta mientras no se sepa si queda una VM activa."""
        if self.job or self._closing:
            return
        if ((self._late_assignment or self._recheck_exhausted)
                and not self.last_error and self._reservation_error):
            # Cambiar de pagina, de idioma o lanzar otra accion borra las alertas.
            self.error(self._reservation_error, retry=self._reservation_retry)
        if (not self._recheck_at or now < self._recheck_at or "probe" in self.tasks
                or (self.page != 0 and not self._late_assignment)):
            return
        if self._late_assignment:
            if self._recheck_unanswered >= RESERVATION_MAX_UNANSWERED:
                # Nada confirmado: siguen el aviso y la reserva guardada, que se
                # vuelve a comprobar al abrir la aplicacion.
                self._cancel_reservation_check()
                self._recheck_exhausted = True
                self.hint.setText(self.t(
                    "Colab does not answer. Once the connection is back, use Options → Status to check again for an active VM.",
                    "Colab no responde. Cuando vuelva la conexión, pulsa Opciones → Estado para comprobar otra vez si queda una VM activa."))
                return
            self._recheck_unanswered += 1
        # Se reprograma antes de lanzar: si la consulta caduca no se pierde el aviso.
        self._schedule_recheck()
        self._probe_reason = "recheck"
        self.probe()

    def _late_vm_found(self):
        """Colab asigno la VM despues de fallar o cancelar: esta consumiendo unidades."""
        unrelated = bool(self.last_error) and self.last_error != self._reservation_error
        self._cancel_reservation_check()
        self._reservation_error = ""
        # Lo que se sabia era de la VM anterior; el siguiente sondeo lee la nueva.
        self.info = None if self.page == 0 else {}
        self.update_vm({})
        self.session_started_at = self.started = None
        self.status_failures = 0
        self._discard_poll()
        self.mark_activity()
        self.set_reserved(True)
        text = self.t(
            f"Colab assigned VM '{self.session}' late: it is active and may be using units. Release GPU stops it.",
            f"Colab asignó tarde la VM '{self.session}': está activa y puede consumir unidades. Liberar GPU la detiene.",
            f"Colab asignou tarde a VM '{self.session}': está activa e pode consumir unidades. Liberar GPU detena.")
        self.append_log(f"[vm] {text}\n")
        self.hint.setText(text)
        if not unrelated:
            self.error(text)
        QApplication.alert(self, 0)

    def _confirm_no_vm(self, job):
        """Ultima negativa de la serie: ya se puede olvidar la reserva."""
        self._cancel_reservation_check()
        other = ((self.last_error, self._retry_args)
                 if self.last_error and self.last_error != self._reservation_error else None)
        if self.page != 0 or self.info:
            self._mark_vm_lost()
        else:
            self.set_reserved(False)
        self._clear_reservation_error()
        if other and not self.last_error:
            self.error(other[0], retry=other[1])
        self._no_vm_hint(job)

    def _no_vm_hint(self, job):
        self.hint.setText(self.t(
            "No active Colab VM remains. You can search again whenever you want." if job != "up" else
            "The operation failed and no Colab VM is active. Fix the issue and try again.",
            "No queda ninguna VM activa en Colab. Puedes volver a buscar cuando quieras." if job != "up" else
            "La operación falló y no hay ninguna VM activa en Colab. Corrige el problema e inténtalo de nuevo."))

    def probe(self):
        """Comprueba en segundo plano si la sesión existe de verdad en Colab."""
        def check():
            try:
                exe = cli.colab_exe()
                if not exe.exists():
                    return None
                res = cli.run_capture(cli.colab_command(exe, "sessions"), env=cli.colab_env(), timeout=30)
                if res.returncode:
                    return None
                return cli.parse_sessions(res.stdout)
            except Exception:
                return None
        self.background("probe", check)

    def recover(self, st):
        def check():
            exe = cli.colab_exe()
            if not exe.exists():
                raise ValueError(self.t("The Colab client is missing.", "Falta el cliente de Colab."))
            res = cli.run_capture(cli.colab_command(exe, "sessions"), env=cli.colab_env(), timeout=30)
            if res.returncode or st["session"] not in cli.parse_sessions(res.stdout):
                raise ValueError(self.t("Could not confirm the previous session. Check Status in Options.",
                                        "No se pudo confirmar la sesión anterior. Comprueba Estado en Opciones."))
            _, _, info = cli.run_remote(cli.REMOTE_AGENT, st["session"], {"action": "status"}, exe, timeout=45, echo=False)
            if not info or not info.get("ok"):
                raise ValueError(self.t("Could not confirm the previous session. Check Status in Options.",
                                        "No se pudo confirmar la sesión anterior. Comprueba Estado en Opciones."))
            if info.get("server_running"):
                if st.get("resolved_model_id") not in info.get("model_ids", []):
                    raise ValueError(self.t("Choose a model again on the active VM.",
                                            "Vuelve a elegir un modelo en la VM activa."))
                online = cli.check_endpoint(st["tunnel_url"], st["api_key"], st["alias"])["ok"]
                return st, info, online
            # La VM sigue activa aunque el servidor del modelo no corra: la UI
            # lo trata como fallo recuperable (reintentar up o elegir modelo).
            return st, info, False
        self.background("recover", check)

    # ------------------------------------------------------------------ actividad
    def append_log(self, text):
        # A URL can span several reads from the child process.
        lines = (self.log_pending + text).split("\n")
        self.log_pending = lines.pop()
        batch = []
        secrets = list(getattr(self, "_log_secrets", []) or [])
        connection = getattr(self, "connection", None)
        if isinstance(connection, dict) and connection.get("api_key"):
            secrets.append(connection["api_key"])
        for line in lines:
            if not self.discard_log_line:
                batch.append(self.mask_log(line, secrets) if len(line) <= 16384 else
                             self.t("[Long line omitted]", "[Línea larga omitida]"))
            self.discard_log_line = False
        if self.discard_log_line or len(self.log_pending) > 16384:
            if not self.discard_log_line:
                batch.append(self.t("[Long line omitted]", "[Línea larga omitida]"))
            self.log_pending = ""
            self.discard_log_line = True
        if batch:
            self._insert_log_lines(batch)

    @staticmethod
    def mask_log(text, secrets=()):
        values = list(secrets)
        # Se llama por cada linea del registro: nunca consulta aqui el llavero.
        values.extend(token for token in (models.env_hf_token(), _saved_hf_token) if token)
        redacted = backends.redact(text, values)
        return re.sub(r"https://accounts\.google\.com/\S+", "[Google OAuth]", redacted)

    def _insert_log_lines(self, lines):
        if not lines:
            return
        c = colors()
        cursor = self.log.textCursor()
        cursor.movePosition(QTextCursor.End)
        for line in lines:
            role = "log_dim"
            clean = line.rstrip("\r")
            for pattern, tint in LOG_RULES:
                if pattern.search(clean):
                    role = tint
                    break
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(c[role]))
            cursor.insertText(clean + "\n", fmt)
        self.log.setTextCursor(cursor)
        doc = self.log.document()
        doc.setMaximumBlockCount(LOG_MAX_BLOCKS)
        while doc.characterCount() > LOG_MAX_CHARS and doc.blockCount() > 1:
            trim = QTextCursor(doc)
            trim.movePosition(QTextCursor.Start)
            trim.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
            trim.movePosition(QTextCursor.NextCharacter, QTextCursor.KeepAnchor)
            trim.removeSelectedText()
        self._schedule_log_scroll()

    def _schedule_log_scroll(self):
        now = time.monotonic()
        if now - self._last_log_scroll >= 0.066:
            self._last_log_scroll = now
            self.log.ensureCursorVisible()
        elif not self._log_scroll_timer.isActive():
            self._log_scroll_timer.start(66)

    def _follow_log(self):
        self._last_log_scroll = time.monotonic()
        self.log.ensureCursorVisible()

    def clear_log(self):
        self.log.clear()
        self.discard_log_line |= bool(self.log_pending)
        self.log_pending = ""

    def copy_log(self):
        QApplication.clipboard().setText(self.log.toPlainText())
        self.hint.setText(self.t("Activity copied to the clipboard.", "Actividad copiada al portapapeles."))

    def toggle(self):
        self.console.setVisible(not self.console.isVisible())
        self.details.setText(self.t("Hide activity", "Ocultar actividad") if self.console.isVisible()
                             else self.t("View activity", "Ver actividad"))
        if self.console.isVisible():
            self.log.ensureCursorVisible()

    def extra(self, cmd):
        if not self.console.isVisible():
            self.toggle()
        self.run([cmd])

    def _offer_update(self, data):
        if not data or self.job or self._closing or self._update_prompt_open:
            return
        if self._guide_open:
            self._pending_version = data
            return
        if os.name != "nt":
            QDesktopServices.openUrl(QUrl("https://github.com/" + bridge.REPO + "/releases/latest"))
            return
        self._update_prompt_open = True
        try:
            answer = QMessageBox.question(self, self.t("New version", "Nueva versión"),
                                          self.t(f"Install {data['tag_name']} automatically and restart?",
                                                 f"¿Instalar {data['tag_name']} automáticamente y reiniciar?",
                                                 f"¿Instalar {data['tag_name']} automaticamente e reiniciar?"))
        finally:
            self._update_prompt_open = False
        if answer == QMessageBox.Yes:
            self.hint.setText(self.t("Installing update…", "Instalando actualización…"))
            self.background("download", lambda: bridge.install_and_activate(data))

    # ------------------------------------------------------------------ resultado de tareas
    def result(self, kind, data):
        self.tasks.discard(kind)
        self.task_started.pop(kind, None)
        self.task_finished.pop(kind, None)
        getattr(self, "task_threads", {}).pop(kind, None)
        if kind in ("orphan", "catalog-warm"):
            return
        if kind == "idle-probe":
            self._note_idle_probe(data)
            return
        if kind == "state":
            self._handle_startup_state(data)
            return
        if kind == "connection-key":
            if isinstance(data, dict) and self.page == 2:
                self.connection = data
            return
        if self._closing and kind in ("download", "version", "version-manual", "chat", "benchmark"):
            return
        epoch = getattr(self, "_session_epoch", 0)
        if kind in ("chat", "benchmark") and getattr(self, f"_{kind}_epoch", epoch) != epoch:
            # Pedido a otro modelo o a una VM ya liberada: no se mezcla con la sesion actual.
            control = getattr(self, "chat_send" if kind == "chat" else "benchmark_btn", None)
            if control is not None:
                control.setEnabled(True)
            return
        if kind == "recover":
            if self.recovery_superseded or self.job or self.page != 0:
                return
            if isinstance(data, Exception):
                self._probe_reason = "recovery"
                self.probe()
        if kind == "probe":
            self.handle_probe(data if isinstance(data, dict) else None)
            return
        if kind == "chat":
            if hasattr(self, "chat_send"):
                self.chat_send.setEnabled(True)
            if isinstance(data, Exception):
                if hasattr(self, "history"):
                    self.history.appendPlainText(self.t("Chat error. Check the connection and try again.",
                                                        "Error de chat. Comprueba la conexión y vuelve a intentarlo."))
                return
            reply, speed = data
            if hasattr(self, "history"):
                self.history.appendPlainText(self.t("Model", "Modelo") + " · " + reply)
            self.transcript.extend([{"role": "user", "content": self.last_question},
                                    {"role": "assistant", "content": reply}])
            self.transcript = self.transcript[-12:]
            if speed:
                self.set_speed(f"{speed:.1f}", "chat")
            return
        if kind == "benchmark":
            if hasattr(self, "benchmark_btn"):
                self.benchmark_btn.setEnabled(True)
            if isinstance(data, Exception):
                err_msg = self.t("Benchmark failed.", "Error al medir la velocidad.")
                if hasattr(self, "benchmark_label"):
                    self.benchmark_label.setText(err_msg)
                self.hint.setText(err_msg)
                return
            self._last_benchmark = data
            formatted = format_benchmark_result(data, self.lang)
            if hasattr(self, "benchmark_label"):
                self.benchmark_label.setText(formatted)
            if isinstance(data, dict) and data.get("decode_tok_s") is not None:
                self.set_speed(f"{data['decode_tok_s']:.1f}", "test")
            if formatted:
                self.hint.setText(formatted)
            return
        if isinstance(data, Exception):
            if kind in ("catalog", "version"):
                if kind == "catalog":
                    manual = self._catalog_manual
                    self._catalog_manual = False
                else:
                    manual = self._version_manual
                    self._version_manual = False
                if manual:
                    self.error(str(data))
                return
            self.error(str(data))
            return
        if kind == "recover":
            st, info, online = data
            self.info = self._with_known_gpu(info, self.info, st)
            self.client = st.get("client", "T3 Code")
            if self.client not in bridge.CLIENTS:
                self.client = "T3 Code"
            self.api_only = self.client not in ("OpenCode", "T3 Code")
            if isinstance(st.get("drive"), bool):
                self.use_drive = st["drive"]
            self._last_benchmark = None
            self.transcript = []
            self._reset_chat_history()
            if st.get("api_key") and st["api_key"] not in self._log_secrets:
                self._log_secrets.append(st["api_key"])
            self.session_started_at = st.get("session_started_at")
            info_for_age = self.info or {}
            if not self.session_started_at and info_for_age.get("uptime_seconds") is not None:
                try:
                    self.session_started_at = time.time() - max(0.0, float(info_for_age["uptime_seconds"]))
                except (TypeError, ValueError):
                    self.session_started_at = None
            age = 0.0
            if self.session_started_at:
                try:
                    age = max(0.0, time.time() - float(self.session_started_at))
                except (TypeError, ValueError):
                    age = 0.0
            self.started = time.monotonic() - age
            self.status_failures = 0
            self.offline_streak = 0
            self.server_down_streak = 0
            self._server_down_notified = False
            self.selected = (models.Model(st["display_name"], st["repo"], st["model_file"], "Recuperado", 0, 0, st["context"]), st["context"])
            self.buffer = "TOOLS=ok" if st.get("tools_ok") else ""
            self.pending = True
            self.mark_activity()
            self.show_page(2)
            self.hint.setText(self.t("Session recovered. ", "Sesión recuperada. ") + bridge.client_text(self.client, self.lang))
            if not online:
                if self.info.get("server_running") is False:
                    self._show_server_down(self.info)
                else:
                    self.server_label.setText(self.t("Tunnel not confirmed", "Túnel sin confirmar"))
                    if pref_bool(self.prefs, "reconnect", True):
                        self.run(["reconnect"])
        elif kind == "catalog":
            manual = self._catalog_manual
            self._catalog_manual = False
            if manual:
                if self.page == 1 and self.remote is None and not self.job:
                    self.refresh()
                if not self.job:
                    warnings = getattr(data, "warnings", ())
                    if warnings:
                        self.error(self.t(
                            "Some catalog entries were skipped: ",
                            "Se omitieron entradas del catálogo: ") + "; ".join(warnings))
                    else:
                        self.hint.setText(self.t("Catalog updated", "Catálogo actualizado") + f" · {data} " + self.t("profiles.", "perfiles."))
            self.check_catalog_health()
        elif kind == "catalog-health":
            report = data if isinstance(data, dict) else {"missing": [], "unverified": []}
            self.catalog_health = report
            if not self.job and self.page == 1:
                if report.get("missing"):
                    self.hint.setText(self.t(
                        "Some catalog files returned 404. Refresh the catalog or pick another model.",
                        "Algunos archivos del catálogo devuelven 404. Actualiza el catálogo o elige otro modelo."))
                elif report.get("unverified"):
                    self.hint.setText(self.t(
                        "Could not verify some catalog files (network or access). Try again later.",
                        "No se pudieron verificar algunos archivos del catálogo (red o acceso). Inténtalo más tarde."))
        elif kind == "version":
            manual = self._version_manual
            self._version_manual = False
            if data and not self.job:
                self._offer_update(data)
            elif manual:
                if not self.job:
                    self.hint.setText(self.t("You are up to date · ", "Estás al día · ") + cli.VERSION)
        elif kind == "download":
            self.pending_restart = Path(data)
            self.restart(self.pending_restart)

    @staticmethod
    def _with_known_gpu(info, *sources):
        """Completa un status sin GPU (nvidia-smi fallo) con lo ultimo que se sabia de ella.

        `free_gib` no se hereda: cambia al arrancar o parar el servidor.
        """
        if not isinstance(info, dict) or info.get("vram_gib") is not None:
            return info
        merged = dict(info)
        for source in sources:
            for key in ("gpu_name", "vram_gib", "compute_capability"):
                if isinstance(source, dict) and not merged.get(key) and source.get(key):
                    merged[key] = source[key]
        return merged

    def _show_server_down(self, info=None):
        """Fallo recuperable: la VM sigue activa pero el servidor del modelo no corre."""
        if isinstance(info, dict) and info:
            self.info = self._with_known_gpu(info, self.info)
        self.pending = True
        self.server_down_streak = max(self.server_down_streak, STATUS_FAILURE_THRESHOLD)
        if hasattr(self, "server_label"):
            self.server_label.setText(self.t("Server stopped on the active VM",
                                             "Servidor detenido en la VM activa"))
        if hasattr(self, "subtitle"):
            self.subtitle.setText(self.t(
                "The model server is not running. The GPU stays reserved.",
                "El servidor del modelo no está en marcha. La GPU sigue reservada."))
        self.hint.setText(self.t(
            "Server stopped on the active VM. Retry to reinstall it or choose another model.",
            "Servidor detenido en la VM activa. Reintenta instalarlo o elige otro modelo."))
        if not self._server_down_notified:
            self._server_down_notified = True
            self._server_down_retry = self._existing_vm_args()
            self.error(
                self.t("The model server stopped, but the Colab VM is still active. "
                       "Retry to reinstall it on the same VM, or choose another model.",
                       "El servidor del modelo se ha detenido, pero la VM de Colab sigue activa. Reintenta instalarlo en la misma VM o elige otro modelo."),
                retry=self._server_down_retry)
            self.controls()

    def _session_args(self, saved=None):
        """Llavero, cliente, Drive y OpenCode: lo elegido en la UI o, al reintentar, `saved`.

        `up` hereda de la sesion lo que no se le indica: una instalacion nueva
        (`saved=None`) pasa tambien los valores negativos de la UI.
        """
        flags = {"secure": True, "client": self.client,
                 "drive": bool(getattr(self, "use_drive", False)),
                 "configure": not self.api_only, **(saved or {})}
        args = ["--secure" if flags["secure"] else "--no-secure", "--client", flags["client"]]
        if flags["drive"]:
            args.append("--drive")
        elif saved is None:
            args.append("--no-drive")
        if not flags["configure"]:
            args.append("--no-configure")
        elif saved is None:
            args.append("--configure")
        return args

    def _existing_vm_args(self):
        """`up` sobre la misma VM y el mismo modelo, conservando clave, cliente y Drive."""
        try:
            # Sin tocar el llavero: se esta en el hilo UI y solo hacen falta las opciones.
            st = cli.load_state(resolve_credentials=False)
        except Exception:
            st = {}
        saved = cli.saved_up_flags(st, self.session)
        return ["up", "--existing", "--test-tools", *self._session_args(saved)]

    def _clear_server_down_state(self):
        if self._server_down_notified:
            self._server_down_notified = False
            if self._server_down_retry and self._retry_args == self._server_down_retry:
                self.clear_alert()
        self.server_down_streak = 0

    def _mark_vm_lost(self):
        """Limpia una sesion/VM muerta y vuelve a la pagina de busqueda de GPU."""
        try:
            # Sin tocar el llavero: se esta en el hilo UI y la clave no cambia.
            st = cli.load_state(resolve_credentials=False)
            if isinstance(st, dict) and st.get("session") == self.session:
                if st.get("tunnel_mode") == "ssh":
                    try:
                        cli.stop_local_tunnel(st)
                    except Exception:
                        pass
                st.update({"active": False, "tunnel_url": None, "tunnel_pid": None,
                           "updated_at": cli._utc_now()})
                # La proxima VM no debe heredar la antiguedad de esta.
                st.pop("session_started_at", None)
                cli.save_state(st, persist_secret=False)
        except Exception:
            pass
        self.info = None
        self.pending = False
        self._last_benchmark = None
        self.session_started_at = self.started = None
        self._new_session_epoch()
        self.connection = {}
        self.set_reserved(False)
        self.status_failures = 0
        self.offline_streak = 0
        self.server_down_streak = 0
        self._server_down_notified = False
        self.poll_generation += 1
        self.poll_serial += 1
        self.polling = False
        self.next_poll = 0
        if self.page != 0:
            self.show_page(0)
        self.hint.setText(self.t(
            "The Colab VM is no longer active. Search for a GPU again.",
            "La VM de Colab ya no está activa. Vuelve a buscar una GPU."))
        self.controls()

    def _new_session_epoch(self):
        """Invalida chats y benchmarks en vuelo al cambiar de modelo o de VM."""
        self._session_epoch = getattr(self, "_session_epoch", 0) + 1
        self._reset_idle_probe()

    def _clear_reservation_error(self):
        # Una consulta repetida no debe borrar un error posterior sin relacion.
        if self.last_error and self.last_error == self._reservation_error:
            self.clear_alert()
        self._reservation_error = ""

    def handle_probe(self, sessions):
        if self.job:
            return
        reason, job = self._probe_reason, self._probe_job
        self._probe_reason = ""
        if sessions is None:
            if (self.page != 0 or self.info) and not self._late_assignment:
                if reason in ("status_failures", "dead_vm"):
                    self._mark_vm_lost()
                return
            # Sin respuesta no se sabe si queda una VM consumiendo unidades: se
            # conservan la reserva guardada y el aviso, y se vuelve a consultar.
            if self._late_assignment or self.pending or pref_bool(self.prefs, "reserved", False):
                self._schedule_recheck()
            if reason != "recheck":
                self.hint.setText(self.t("Could not check sessions. Open Options → Status.",
                                         "No se pudieron consultar las sesiones. Abre Opciones → Estado."))
            return
        active = self.session in sessions
        if active:
            if self._recheck_exhausted or (self._late_assignment and self._recheck_negatives):
                self._late_vm_found()
                return
            if self._late_assignment:
                self._discard_poll()
            self._cancel_reservation_check()
            if self.page == 0:
                self.set_reserved(True)
                if not self.info:
                    if reason == "recheck":
                        self._clear_reservation_error()
                    else:
                        self.alert.hide()
                    self.hint.setText(self.t(
                        f"VM '{self.session}' active. Find GPU reuses it; Release GPU stops it.",
                        f"VM '{self.session}' activa. Buscar GPU la reutiliza; Liberar GPU la detiene.",
                        f"VM '{self.session}' activa. Buscar GPU reutilízaa; Liberar GPU deteráa."))
            else:
                self.set_reserved(True)
                self.status_failures = 0
            return
        if self._late_assignment:
            # Colab puede terminar de asignar la VM despues de cortar la peticion:
            # el aviso, el reintento y la reserva guardada siguen hasta la ultima negativa.
            self._recheck_unanswered = 0
            if self._recheck_negatives >= len(RESERVATION_RECHECK_DELAYS):
                self._confirm_no_vm(job)
                return
            self._schedule_recheck(RESERVATION_RECHECK_DELAYS[self._recheck_negatives])
            self._recheck_negatives += 1
            self.pending = False
            if self._recheck_negatives == 1:
                self.hint.setText(self.t(
                    "No VM on Colab yet, but it could still be assigned. Checking for a few minutes…",
                    "Aún no hay ninguna VM en Colab, pero podría asignarse tarde. Se comprobará durante unos minutos…"))
            self.controls()
            return
        if self.page != 0 or self.info:
            self._mark_vm_lost()
            if reason == "after_failure" and job == "up":
                self.hint.setText(self.t(
                    "The operation failed and no Colab VM is active. Fix the issue and try again.",
                    "La operación falló y no hay ninguna VM activa en Colab. Corrige el problema e inténtalo de nuevo."))
            return
        self._recheck_at = 0.0
        self.set_reserved(False)
        if reason == "recheck":
            self._clear_reservation_error()
        else:
            self.clear_alert()
        if reason == "after_failure":
            self._no_vm_hint(job)
        else:
            self.hint.setText(self.intro_hint())

    def _reset_chat_history(self):
        if hasattr(self, "history"):
            self.history.clear()
        if hasattr(self, "chat_question"):
            self.chat_question.clear()
            self.chat_question.setEnabled(True)

    # ------------------------------------------------------------------ chat
    def chat(self):
        existing = getattr(self, "chat_dialog", None)
        if existing is not None:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return
        dialog = self.chat_dialog = QDialog(self)
        dialog.setModal(False)
        dialog.setWindowTitle(self.t("Chat test · ", "Prueba de chat · ") + self.client)
        dialog.resize(580, 440)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setAccessibleName(self.t("Chat history", "Historial del chat"))
        for msg in self.transcript:
            role = self.t("You", "Tú") if msg["role"] == "user" else self.t("Model", "Modelo")
            self.history.appendPlainText(role + " · " + msg["content"])
        layout.addWidget(self.history)
        question = self.chat_question = QLineEdit()
        question.setAccessibleName(self.t("Message for the Colab VM", "Mensaje para la VM de Colab"))
        question.setPlaceholderText(self.t("Message for the Colab VM", "Mensaje para la VM de Colab"))
        question_label = label(self.t("Message for the Colab VM", "Mensaje para la VM de Colab"), "section")
        self.chat_question_label = question_label
        question_label.setBuddy(question)
        layout.addWidget(question_label)
        def submit():
            if not question.text().strip() or "chat" in self.tasks:
                return
            st = self.connection or {}
            if not st.get("tunnel_url") or not st.get("resolved_model_id"):
                self.history.appendPlainText(self.t("Connection data not available.",
                                                    "Dato de conexión no disponible."))
                return
            self.last_question = question.text().strip()
            self._chat_epoch = getattr(self, "_session_epoch", 0)
            self.mark_activity()
            self.history.appendPlainText(self.t("You", "Tú") + " · " + self.last_question)
            question.clear()
            self.chat_send.setEnabled(False)
            payload = {"messages": self.transcript + [{"role": "user", "content": self.last_question}],
                       "model": st["resolved_model_id"], "max_tokens": 1024, "stream": False}
            def send():
                status, body, _ = cli.http_json(st["tunnel_url"].rstrip("/") + "/chat/completions", st.get("api_key") or "", timeout=240, method="POST", payload=payload)
                if status != 200:
                    raise ValueError(self.t("Chat got no response", "Chat sin respuesta"))
                message = (body.get("choices") or [{}])[0].get("message") or {}
                reply = message.get("content")
                if isinstance(reply, list):
                    reply = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in reply)
                if not isinstance(reply, str) or not reply.strip():
                    raise ValueError(self.t("Empty response", "Respuesta vacía"))
                return reply, (body.get("timings") or {}).get("predicted_per_second")
            self.background("chat", send)
        self.chat_send = button(self.t("Send", "Enviar"), submit, "primary")
        question.returnPressed.connect(submit)
        layout.addLayout(row(question, self.chat_send))
        # No modal: la ventana principal sigue disponible para liberar la GPU.
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    # ------------------------------------------------------------------ páginas
    def gpu_options(self):
        result = []
        for en, es, memory, value in GPU_OPTIONS:
            if self.lang == "gl":
                name = en.replace(" & ", " e ")
            else:
                name = self.t(en, es)
            result.append((name, memory, value))
        return result

    def intro_hint(self):
        return self.t("Connect Google. Colab units required.",
                      "Conecta Google. Necesitas saldo de Colab.")

    def clear_alert(self):
        self.alert.hide()
        if hasattr(self, "alert_copy"):
            self.alert_copy.hide()
        if hasattr(self, "alert_retry"):
            self.alert_retry.hide()
        self.last_error = ""
        self._retry_args = None

    def _persist_bool(self, attr, key, checked):
        checked = bool(checked)
        setattr(self, attr, checked)
        self.save_preference(key, checked)

    def _on_filter_change(self, key, value):
        if value is not None:
            self.save_preference(key, value)
        self.refresh()

    def _on_bool_filter(self, key, checked):
        self.save_preference(key, bool(checked))
        self.refresh()

    def show_page(self, page):
        if self.page != page and page != 2:
            self.server_down_streak = 0
            self._server_down_notified = False
        self.serial += 1
        self.page = page
        self._grid_sig = None
        self.update_vm(self.info or {})
        self.tiles = []
        self.opt_panel = None
        # Se destruyen con el cuerpo anterior; un benchmark en vuelo no debe tocarlos.
        for name in ("benchmark_btn", "benchmark_label"):
            self.__dict__.pop(name, None)
        self.clear_alert()
        self.body = QWidget()
        self.body.setObjectName("body")
        self.box = QVBoxLayout(self.body)
        self.box.setContentsMargins(36, 18, 36, 18)
        self.box.setSpacing(12)
        self.scroll.setWidget(self.body)
        steps = self.steps = QHBoxLayout()
        steps.setSpacing(10)
        step_names = ([self.t("GPU", "Gráfica"), self.t("Model", "Modelo"), self.t("Connection", "Conexión")])
        for i, text in enumerate(step_names):
            role = "pillActive" if i == page else "pill"
            steps.addWidget(label(("✓  " if i < page else f"0{i + 1}   ") + text, role))
            if i < 2:
                line = QFrame()
                line.setObjectName("connector")
                line.setFixedHeight(1)
                steps.addWidget(line, 1)
        self.box.addLayout(steps)
        header = QVBoxLayout()
        header.setSpacing(4)
        header.addWidget(label([self.t("GOOGLE COLAB", "GOOGLE COLAB"),
                                self.t("CONNECTED MACHINE", "MÁQUINA CONECTADA"),
                                "MULTI-ENGINE   /   SSH"][page], "tag"))
        header.addWidget(label([self.t("Choose your GPU", "Elige tu gráfica"),
                                self.t("Choose a model", "Elige un modelo"),
                                self.t("Your session", "Tu sesión")][page], "title"))
        self.subtitle = label(self.t("Pick a GPU or try several in order.",
                                     "Elige una GPU o prueba varias en orden."), "small", True)
        header.addWidget(self.subtitle)
        top = QHBoxLayout()
        top.setSpacing(18)
        top.addLayout(header, 1)
        self.art = Chip()
        top.addWidget(self.art, 0, Qt.AlignTop)
        self.box.addLayout(top)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(12)
        self.action.setText([self.t("Find GPU   →", "Buscar GPU   →"),
                             self.t("Install and connect   →", "Instalar y conectar   →"),
                             self.t("Open T3 Code   ↗", "Abrir T3 Code   ↗")][page])
        if page == 0:
            self.gpu_page()
        elif page == 1:
            self.model_page()
        else:
            self.connected()
        self.box.addStretch()
        self.controls()
        self.reflow()
        self.scroll.verticalScrollBar().setValue(0)
        if page == 2 and self._server_down_notified:
            # Repintar (idioma, tunel recuperado) no puede llevarse el aviso ni el reintento.
            self._server_down_notified = False
            self._show_server_down()

    def gpu_page(self):
        self.box.addLayout(self.grid)
        options = self.gpu_options()
        selected = min(self.gpu, len(options) - 1)
        for i, (name, mem, value) in enumerate(options):
            badge = self.t("FLEXIBLE SELECTION", "SELECCIÓN FLEXIBLE") if not i else "NVIDIA"
            tile = Tile(name, mem + self.t(" VRAM", " de VRAM"), [12, 10, 10, 12, 3, 2][i], badge)
            tile.gpu_value = value
            tile.clicked.connect(lambda checked=False, n=i: self.pick(n))
            self.tiles.append(tile)
        self.pick(selected, force=True)
        self.mark_searching_tiles()
        opt, l = panel()
        self.opt_panel = opt
        cells = self.gpu_cells = QHBoxLayout()
        cells.setSpacing(24)
        wait_cell = QVBoxLayout()
        wait_cell.setSpacing(8)
        wait_label = label(self.t("Maximum wait", "Espera máxima"), "section")
        self.wait_label = wait_label
        wait_cell.addWidget(wait_label)
        self.wait = WaitCombo()
        wait_label.setBuddy(self.wait)
        self.wait.setAccessibleName(self.t("Maximum wait", "Espera máxima"))
        wait_value = getattr(self, "last_wait", "3h")
        self.wait.setCurrentText(wait_value if wait_value in WAIT_OPTIONS else "3h")
        self.wait.currentTextChanged.connect(
            lambda text: (setattr(self, "last_wait", text), self.save_preference("wait", text))
            if text in WAIT_OPTIONS else None)
        self.ram = QCheckBox(self.t("Extended RAM", "RAM ampliada"))
        self.ram.setChecked(bool(getattr(self, "last_ram", False)))
        self.ram.setEnabled(True)
        self.ram.setToolTip(self.t(
            "Only sent to GPUs that support it (A100, T4). Omitted on G4/H100/L4; falls back to standard RAM if unavailable.",
            "Solo se envía a GPUs compatibles (A100, T4). Se omite en G4/H100/L4 y vuelve a RAM estándar si no hay cupo.",
            "Só se envía a GPUs compatibles (A100, T4). Omítese en G4/H100/L4 e volve a RAM estándar se non hai cupo."))
        self.ram.toggled.connect(lambda checked: self._persist_bool("last_ram", "ram", checked))
        wr = QHBoxLayout()
        wr.setSpacing(12)
        wr.addWidget(self.wait)
        wr.addWidget(self.ram)
        wr.addStretch()
        wait_cell.addLayout(wr)
        conn_cell = QVBoxLayout()
        conn_cell.setSpacing(8)
        conn_label = label(self.t("Connection", "Conexión"), "section")
        self.conn_label = conn_label
        conn_cell.addWidget(conn_label)
        self.destination = Select(list(bridge.CLIENTS), self.t("Connection", "Conexión"))
        conn_label.setBuddy(self.destination)
        self.destination.setCurrentText(self.client)
        self.destination.setMinimumContentsLength(8)
        self.destination.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.destination.currentTextChanged.connect(self.choose_client)
        conn_cell.addWidget(self.destination)
        cells.addLayout(wait_cell, 1)
        cells.addLayout(conn_cell, 1)
        l.addLayout(cells)
        self.tip = label(bridge.client_text(self.client, self.lang), "small", True)
        l.addWidget(self.tip)
        self.drive = QCheckBox(self.t("Keep models in Google Drive", "Conservar modelos en Google Drive"))
        self.drive.setChecked(bool(getattr(self, "use_drive", False)))
        self.drive.setToolTip(self.t(
            "Optional cache in MyDrive/ColabBridge/models.",
            "Caché opcional en MyDrive/ColabBridge/models."))
        self.drive.toggled.connect(lambda checked: self._persist_bool("use_drive", "drive", checked))
        l.addWidget(self.drive)
        note = (self.t(f"Session '{self.session}' uses units once assigned; reused if it already exists.",
                       f"La sesión {self.session} consume unidades al asignarse; se reutiliza si ya existe.",
                       f"A sesión {self.session} consume unidades ao asignarse; reutilízase se xa existe."))
        self.session_note = label(note, "small", True)
        l.addWidget(self.session_note)
        self.automatic = QCheckBox(self.t("Auto-install the suggested model", "Instalar solo el modelo sugerido"))
        self.automatic.setChecked(bool(getattr(self, "install_auto", False)))
        self.automatic.setToolTip(self.t(
            "Installs the first compatible model directly.",
            "Instala directamente el primer modelo compatible."))
        self.automatic.toggled.connect(lambda checked: self._persist_bool("install_auto", "automatic", checked))
        l.addWidget(self.automatic)
        self.box.addWidget(opt)
        self.hint.setText(self.intro_hint())

    def pick(self, n, force=False):
        if self.job and not force:
            return
        self.gpu = n
        for i, t in enumerate(self.tiles):
            t.setChecked(i == n)
        name = self.gpu_options()[n][0]
        if not force:
            self.save_preference("gpu", GPU_OPTIONS[n][3])
        if n == 0:
            self.subtitle.setText(self.t("Tries A100, H100 and G4 in order.",
                                         "Prueba A100, H100 y G4 en orden."))
        else:
            self.subtitle.setText(self.t(f"Requests {name}; real VRAM is checked.",
                                         f"Solicita {name}; se comprueba la VRAM real.",
                                         f"Solicita {name}; compróbase a VRAM real."))

    def sync_gpu_from_info(self, info):
        """Alinea la seleccion del menu con la GPU real asignada por Colab."""
        index = gpu_index_for_name((info or {}).get("gpu_name"))
        if index is None or not (0 <= index < len(GPU_OPTIONS)):
            return
        self.gpu = index
        self.save_preference("gpu", GPU_OPTIONS[index][3])
        for i, tile in enumerate(getattr(self, "tiles", [])):
            if hasattr(tile, "setChecked"):
                tile.setChecked(i == index)

    def set_searching_gpu(self, value):
        """Marca en las tarjetas la GPU que se esta solicitando ahora mismo."""
        self.searching_gpu = value
        self.mark_searching_tiles()

    def mark_searching_tiles(self):
        label = self.t("SEARCHING…", "BUSCANDO…")
        for tile in self.tiles:
            value = getattr(tile, "gpu_value", None)
            tile.set_searching(bool(value and value == self.searching_gpu and self.job == "reserve"), label)

    def model_page(self):
        self.selected = None
        self.remote = None
        self.show_gpu_subtitle()
        saved_quant = str(self.prefs.value("quant", "Q4_K_M") or "Q4_K_M")
        if saved_quant not in ("Q4_K_M", "Q6_K"):
            saved_quant = "Q4_K_M"
        self.quant = Select(["Q4_K_M", "Q6_K"], self.t("Quantization", "Cuantización"))
        self.quant.setCurrentText(saved_quant)
        context_options = ["Auto", "4096", "8192", "16384", "32768", "65536", "131072",
                           "262144", "524288", "1048576"]
        saved_context = str(self.prefs.value("context", "Auto") or "Auto")
        if saved_context not in context_options:
            saved_context = "Auto"
        self.context = Select(context_options, self.t("Context", "Contexto"))
        self.context.setCurrentText(saved_context)
        self.kv_cache = Select()
        self.kv_cache.add_option("Auto / F16", "auto")
        self.kv_cache.add_option("Q8_0 (2× ctx)", "q8_0")
        self.kv_cache.add_option("Q4_0 (3.5× ctx)", "q4_0")
        self.kv_cache.add_option("FP8 (2× ctx)", "fp8")
        saved_kv = str(self.prefs.value("kv_cache", "auto") or "auto").lower()
        kv_index = self.kv_cache.findData(saved_kv)
        if kv_index >= 0:
            self.kv_cache.setCurrentIndex(kv_index)
        self.kv_cache.setAccessibleName(self.t("KV cache", "Caché KV"))
        self.backend = Select()
        self.backend.add_option(self.t("Engine: Automatic", "Motor: Automático"), "auto")
        for motor in backends.BACKENDS.values():
            if motor.available:
                self.backend.add_option(motor.label, motor.id)
        saved_backend = str(self.prefs.value("backend", "auto") or "auto")
        backend_index = self.backend.findData(saved_backend)
        if backend_index >= 0:
            self.backend.setCurrentIndex(backend_index)
        self.backend.setAccessibleName(self.t("Engine", "Motor"))
        self.category = Select()
        for en, es, value in CATEGORIES:
            self.category.add_option(self.t(en, es), value)
        self.category.setAccessibleName(self.t("Category", "Categoría"))
        self.vision = QCheckBox(self.t("Vision", "Visión"))
        self.vision.setChecked(pref_bool(self.prefs, "vision", True))
        self.fits_only = QCheckBox(self.t("Fits in VRAM", "Cabe en VRAM"))
        self.fits_only.setChecked(pref_bool(self.prefs, "fits_only", False))
        filters = QGridLayout()
        filters.setHorizontalSpacing(10)
        filters.setVerticalSpacing(6)
        captions = [
            (self.t("Category", "Categoría"), self.category, 0, 0),
            (self.t("Quantization", "Cuantización"), self.quant, 0, 1),
            (self.t("Context", "Contexto"), self.context, 0, 2),
            (self.t("Engine", "Motor"), self.backend, 2, 0),
            (self.t("KV cache", "Caché KV"), self.kv_cache, 2, 1),
        ]
        self.filter_labels = []
        for text, field, r, column in captions:
            caption = label(text, "section")
            caption.setBuddy(field)
            self.filter_labels.append((caption, field))
            filters.addWidget(caption, r, column)
            filters.addWidget(field, r + 1, column)
        toggles = QVBoxLayout()
        toggles.setContentsMargins(4, 0, 0, 0)
        toggles.setSpacing(6)
        toggles.addWidget(self.vision)
        toggles.addWidget(self.fits_only)
        filters.addLayout(toggles, 2, 2, 2, 1, Qt.AlignVCenter)
        filters.setColumnStretch(0, 1)
        filters.setColumnStretch(1, 1)
        filters.setColumnStretch(2, 1)
        self.box.addLayout(filters)
        self.search_label = label(self.t("Search Hugging Face or repository URL",
                                         "Buscar en Hugging Face o URL de repositorio"), "section")
        self.box.addWidget(self.search_label)
        self.query = QLineEdit()
        self.search_label.setBuddy(self.query)
        self.query.setAccessibleName(self.t("Search Hugging Face or repository URL",
                                            "Buscar en Hugging Face o URL de repositorio"))
        self.query.setPlaceholderText(self.t("Hugging Face search or GGUF/Safetensors repo URL",
                                             "Buscar en Hugging Face o URL GGUF/Safetensors"))
        self.query.returnPressed.connect(self.lookup)
        more = button(self.t("More models", "Más modelos"), lambda: None)
        menu = QMenu(more)
        for repo in models.EXTRA_REPOS:
            name = repo.split("/")[1].removesuffix("-GGUF").replace("-", " ")
            menu.addAction(name, lambda checked=False, r=repo: self.open_repo(r))
        more.setMenu(menu)
        self.box.addLayout(row(self.query, button(self.t("Search", "Buscar"), self.lookup),
                               button(self.t("Catalog", "Catálogo"), self.reset)))
        self.note = label("", "small", True)
        self.box.addLayout(row(self.note, more))
        self.box.addLayout(self.grid)
        self.quant.currentIndexChanged.connect(lambda _=0: self._on_filter_change("quant", self.quant.currentText()))
        self.context.currentIndexChanged.connect(lambda _=0: self._on_filter_change("context", self.context.currentText()))
        self.kv_cache.currentIndexChanged.connect(lambda _=0: self._on_filter_change("kv_cache", self.kv_cache.currentData()))
        self.category.currentIndexChanged.connect(self.refresh)
        self.backend.currentIndexChanged.connect(lambda _=0: self._on_filter_change("backend", self.backend.currentData()))
        self.vision.toggled.connect(lambda checked: self._on_bool_filter("vision", checked))
        self.fits_only.toggled.connect(lambda checked: self._on_bool_filter("fits_only", checked))
        self.refresh()

    def vram_known(self):
        return self.info.get("vram_gib") is not None or self.info.get("free_gib") is not None

    def vram_unknown_text(self):
        return self.t("VRAM unknown", "VRAM desconocida")

    def show_gpu_subtitle(self):
        vram = (f"{self.available():.1f} GiB " + self.t("estimated", "estimados")
                if self.vram_known() else self.vram_unknown_text())
        self.subtitle.setText(f"{self.info.get('gpu_name') or 'GPU'}   ·   {vram}")

    def available(self):
        free = self.info.get("free_gib")
        # Sin lectura de VRAM libre se estima con la total conocida.
        return (self.info.get("vram_gib") if self.info.get("server_running") or free is None else free) or 0

    def available_ram(self):
        if not isinstance(self.info, dict):
            return 0.0
        try:
            total = float(self.info["ram_total"])
            used = float(self.info.get("ram_used") or 0)
            if total > 0:
                if self.info.get("server_running"):
                    return max(0.0, total / 2**30)
                return max(0.0, (total - used) / 2**30)
        except (KeyError, TypeError, ValueError):
            pass
        return 0.0

    def _effective_kv_cache(self, model):
        raw = str(self.kv_cache.currentData() or "auto").lower() if hasattr(self, "kv_cache") else "auto"
        if model.format == "gguf" and raw in ("q8_0", "q4_0"):
            return raw
        if model.format == "safetensors" and raw == "fp8" and backends.supports_fp8_kv(
                self.info.get("gpu_name", ""), self.info.get("compute_capability")):
            return raw
        return "f16"

    def reset(self):
        self.serial += 1
        self.remote = None
        self.query.clear()
        self.refresh()

    def lookup(self):
        query = self.query.text().strip()
        if not query:
            return self.reset()
        self.serial += 1
        serial = self.serial
        self.remote = []  # Empty external results must never fall back to a local model.
        self.refresh()
        self.note.setText(self.t("Querying Hugging Face…", "Consultando Hugging Face…"))
        def fetch():
            try:
                data = models.search(query)
            except Exception as exc:
                data = exc
            self.found.emit(serial, data)
        threading.Thread(target=fetch, daemon=True).start()

    def results(self, serial, data):
        if serial != self.serial or self.page != 1 or self.job:
            return
        if isinstance(data, Exception) or (isinstance(data, str) and data):
            self.remote = []
            self.refresh()
            detail = str(data)
            self.note.setToolTip(detail)
            message = self.t("Could not reach Hugging Face. Check the connection.",
                             "No se pudo consultar Hugging Face. Comprueba la conexión.",
                             "Non se puido consultar Hugging Face. Comproba a conexión.")
            self.note.setText(message)
            announce(self.note, message)
            return
        if not data:
            self.remote = []
            self.refresh()
            message = self.t("No complete public model found. Check the search.",
                             "Sin modelo público completo. Revisa la búsqueda.",
                             "Sen modelo público completo. Revisa a busca.")
            self.note.setText(message)
            announce(self.note, message)
            return
        self.note.setToolTip("")
        self.remote = data
        self.refresh()

    def refresh(self):
        previous = self.selected
        for tile in self.tiles:
            if hasattr(tile, "info_button"):
                tile.info_button.hide()
                self.grid.removeWidget(tile.info_button)
                tile.info_button.deleteLater()
            self.grid.removeWidget(tile)
            tile.hide()
            tile.deleteLater()
        self.tiles = []
        self.selected = None
        self._grid_sig = None
        self.action.setEnabled(False)
        if self.remote == []:
            self.hint.setText(self.t("Search again or return to the catalog.",
                                     "Repite la búsqueda o vuelve al catálogo."))
            self.reflow()
            return
        self.hint.setText(self.t("Select a model that fits in the GPU.", "Selecciona un modelo que quepa en la GPU."))
        self.quant.setEnabled(not self.remote and self.backend.currentData() in ("auto", "llamacpp"))
        self.category.setEnabled(not self.remote)
        self.note.setText(self.t("Estimated VRAM with cache and margin. Compatibility is checked on install.",
                                 "VRAM estimada con caché y margen. Compatibilidad comprobada al instalar.")
                         if not self.remote else
                         self.t("External results, unverified. Unknown architectures are incompatible. Check the license.",
                                "Resultados externos sin validar. Arquitecturas desconocidas incompatibles. Revisa la licencia."))
        browsing_repos = bool(self.remote and isinstance(self.remote[0], str))
        self.fits_only.setEnabled(not browsing_repos)
        if browsing_repos:
            for repo in self.remote:
                t = Tile(repo.split("/")[-1], repo.split("/")[0], badge=self.t("View files  →", "Ver archivos  →"))
                t.clicked.connect(lambda checked=False, r=repo: self.open_repo(r))
                self.tiles.append(t)
        else:
            items = self.remote or list(models.catalog(self.quant.currentText(), self.catalog_path))
            # Perfil sugerido en T4 entre los modelos de 2026 del catalogo.
            if not self.remote and "T4" in (self.info.get("gpu_name") or "").split() and self.quant.currentText() == "Q4_K_M":
                items.sort(key=lambda m: m.repo != "unsloth/Qwen3.5-9B-GGUF")
            if not self.remote:
                # Categorias nuevas del catalogo remoto: clave canonica + opcion filtrable.
                known = {self.category.itemData(i) for i in range(self.category.count())}
                for m in items:
                    if m.category not in known:
                        self.category.blockSignals(True)
                        self.category.addItem(self.category_label(m.category), m.category)
                        self.category.blockSignals(False)
                        known.add(m.category)
            category = self.category.currentData() or "All"
            first = chosen = None
            for m in items:
                if not self.remote and category not in ("All", m.category) and not (
                        category == "Vision" and (m.projection or m.vision)):
                    continue
                chosen_backend = self.backend.currentData() or "auto"
                if chosen_backend != "auto" and m.backend != chosen_backend:
                    continue
                requested = 0 if not self.context.currentIndex() else int(self.context.currentText())
                kv = self._effective_kv_cache(m)
                ram = self.available_ram()
                ctx = m.context(self.available(), self.vision.isChecked(), requested,
                                kv_cache=kv, ram_gib=ram)
                state, reason = m.compatibility(
                    self.info.get("gpu_name", ""), self.available(),
                    self.info.get("compute_capability"), ctx or 4096,
                    vision=self.vision.isChecked(), kv_cache=kv, ram_gib=ram)
                if not m.backend:
                    state, reason = "incompatible", "unknown-architecture"
                if state == "incompatible":
                    ctx = 0
                unknown = self._fit_unknown(state, reason)
                if not ctx and self.fits_only.isChecked() and not unknown:
                    continue
                if unknown:
                    badge = self.vram_unknown_text()
                elif state == "incompatible" and reason in ("gpu-architecture", "gpu-unverified",
                                                           "unknown-architecture", "backend-unavailable"):
                    badge = self.t("Incompatible with this GPU", "Incompatible con esta GPU")
                elif not ctx:
                    badge = self.t("Does not fit or exceeds context", "No cabe o supera el contexto")
                else:
                    badge = (f"{ctx:,} tokens" +
                             (self.t(" · Vision", " · Visión")
                              if (m.projection or m.vision) and self.vision.isChecked() else "") +
                             (self.t(" · CPU/RAM offload", " · Offload CPU/RAM")
                              if reason == "cpu-offload" else "") +
                             (self.t(" · Limited", " · Limitado") if state == "limited" else ""))
                if m.gated:
                    badge += self.t(" · Gated (HF token)", " · Gated (token HF)",
                                    " · Gated (token HF)")
                is_previous = bool(previous and ctx and
                                   getattr(previous[0], "repo", None) == m.repo and
                                   getattr(previous[0], "file", None) == m.file)
                if ctx and first is None and not self.remote:
                    first = (len(self.tiles), m, ctx)
                    if not is_previous:
                        badge = self.t("Suggested · ", "Sugerido · ") + badge
                if is_previous:
                    chosen = (len(self.tiles), m, ctx)
                detail = f"{m.size:.2f} GiB · {self.category_label(m.category)} · {m.format_label} · {m.backend_label}"
                if m.license:
                    detail += f" · {m.license}"
                t = Tile(m.name, detail, badge=badge)
                t.model_ref = (m.repo, m.file)
                t.model_ctx = (m, ctx)
                t.setEnabled(bool(ctx))
                t.info_button = button(self.t("Model details", "Ficha del modelo"),
                                       lambda model=m, context=ctx: self.model_details(model, context))
                t.info_button.setAccessibleName(t.info_button.text() + " · " + m.name)
                t.info_button.setToolTip(m.repo + "\n" + m.file)
                t.clicked.connect(lambda checked=False, n=len(self.tiles), model=m, c=ctx: self.choose(n, model, c))
                self.tiles.append(t)
            if chosen:
                self.choose(*chosen)
            elif first:
                self.choose(*first)
            if not self.vram_known():
                self.hint.setText(self.t(
                    "Could not read the GPU. The list will update when it responds.",
                    "No se pudo leer la GPU. La lista se actualizará cuando responda."))
            elif not any(tile.isEnabled() for tile in self.tiles):
                self.hint.setText(self.t(
                    "No model fits. Try Auto context, a smaller model or another category.",
                    "Ningún modelo cabe. Prueba Auto, un modelo menor u otra categoría.",
                    "Ningún modelo cabe. Proba Auto, un modelo máis pequeno ou outra categoría."))
        self.reflow()

    def _fit_unknown(self, state, reason):
        """Sin VRAM no se juzga si cabe; si no hay motor o la GPU no sirve, si se sabe."""
        return not self.vram_known() and not (state == "incompatible" and reason in (
            "gpu-architecture", "unknown-architecture", "unknown-backend", "backend-unavailable"))

    def model_detail_fields(self, model, ctx):
        vision = bool((model.projection or model.vision) and self.vision.isChecked())
        kv = self._effective_kv_cache(model)
        ram = self.available_ram()
        fields = [
            ("Hugging Face", model.repo),
            (self.t("File", "Archivo"), model.file),
            (self.t("License", "Licencia"), model.license or self.t(
                "Not specified", "Sin especificar", "Sen especificar")),
            (self.t("Access", "Acceso"), self.t(
                "Gated — requires Hugging Face token", "Gated — requiere token de Hugging Face",
                "Gated — require token de Hugging Face") if model.gated else
             self.t("Public", "Público", "Público")),
            (self.t("Weights", "Pesos"), f"{model.size:.2f} GiB"),
            (self.t("Profile context limit", "Límite de contexto del perfil"), f"{model.limit:,} tokens"),
            (self.t("Available VRAM", "VRAM disponible"),
             f"{self.available():.1f} GiB" if self.vram_known() else self.vram_unknown_text()),
            (self.t("Estimated VRAM", "VRAM estimada"),
             f"{model.memory(ctx, vision, kv_cache=kv):.1f} GiB · {ctx:,} tokens" if ctx else
             self.vram_unknown_text() if not self.vram_known() else
             self.t("Does not fit or exceeds context", "No cabe o supera el contexto")),
        ]
        fields += [
            (self.t("Format", "Formato"), model.format_label),
            (self.t("Engine", "Motor"), model.backend_label or
             self.t("No compatible engine known", "Sin motor compatible conocido")),
        ]
        if model.params_total_b:
            fields.append((self.t("Parameters", "Parámetros"),
                           f"{model.params_total_b:g}B " + self.t("total", "totales") +
                           (f" · {model.params_active_b:g}B " + self.t("active", "activos")
                            if model.params_active_b else "")))
        if model.quant_label:
            fields.append((self.t("Quantization", "Cuantización"), self.note_label(model.quant_label)))
        if model.download_gib:
            fields.append((self.t("Download to the VM", "Descarga a la VM"),
                           f"{model.download_gib:.2f} GiB"))
        if model.gpu_requirement:
            fields.append((self.t("GPU requirement", "GPU necesaria"), self.note_label(model.gpu_requirement)))
        state, reason = model.compatibility(
            self.info.get("gpu_name", ""), self.available(),
            self.info.get("compute_capability"), ctx or 4096,
            vision=self.vision.isChecked(), kv_cache=kv, ram_gib=ram)
        compat = {"compatible": self.t("Compatible", "Compatible"),
                  "limited": self.t("Compatible with limitations", "Compatible con limitaciones"),
                  "incompatible": self.t("Incompatible with this GPU", "Incompatible con esta GPU")}[state]
        if self._fit_unknown(state, reason):
            compat, reason = self.vram_unknown_text(), ""
        fields.append((self.t("Compatibility", "Compatibilidad"),
                       compat + (f" ({self.reason_label(reason)})" if reason else "")))
        if model.files:
            fields.append((self.t("Files", "Archivos"), ", ".join(model.files)))
        if model.note:
            fields.append((self.t("Note", "Nota"), self.note_label(model.note)))
        if model.projection:
            fields.append((self.t("Vision", "Visión"), model.projection))
        if model.vision and not model.projection:
            fields.append((self.t("Vision", "Visión"), self.t("Supported", "Compatible")))
        if not model.quant and model.format == "gguf":
            fields.append((self.t("External profile", "Perfil externo"),
                           self.t("Estimated limits. Check compatibility and license.",
                                  "Límites estimados. Revisa la compatibilidad y la licencia.")))
        return fields

    def model_details(self, model, ctx):
        dialog = QDialog(self)
        dialog.setWindowTitle(self.t("Model details", "Ficha del modelo"))
        dialog.resize(min(560, self.width() - 40), 480)
        layout = QVBoxLayout(dialog)
        view = QTextBrowser()
        view.setObjectName("guideBody")
        fields = self.model_detail_fields(model, ctx)
        view.setHtml(f"<h2>{html.escape(model.name)}</h2>" + "".join(
            f"<p><b>{key}</b><br>{html.escape(value)}</p>" for key, value in fields))
        layout.addWidget(view)
        layout.addLayout(row(button("Hugging Face ↗", lambda: QDesktopServices.openUrl(
            QUrl("https://huggingface.co/" + model.repo))),
            button(self.t("Close", "Cerrar"), dialog.accept, "primary")))
        dialog.exec()

    def open_repo(self, repo):
        self.query.setText(repo)
        self.lookup()

    def choose(self, i, m, ctx):
        self.selected = m, ctx
        for n, t in enumerate(self.tiles):
            t.setChecked(n == i)
        hint = (f"{m.name}   ·   {m.format_label}   ·   {m.backend_label}   ·   "
                f"{m.memory(ctx, self.vision.isChecked(), kv_cache=self._effective_kv_cache(m)):.1f} GiB " +
                self.t("estimated with context", "estimados con contexto"))
        if m.gated:
            if self._has_hf_token():
                hint += "   ·   " + self.t(
                    "Gated model (HF token configured)",
                    "Modelo gated (token HF configurado)",
                    "Modelo gated (token HF configurado)")
            else:
                hint += "   ·   " + self.t(
                    "Gated model: set HF_TOKEN before installing",
                    "Modelo gated: define HF_TOKEN antes de instalar",
                    "Modelo gated: define HF_TOKEN antes de instalar")
        self.hint.setText(hint)
        self.action.setEnabled(not self.job)

    def reflow(self, force=False):
        cols = 3 if self.width() >= 940 else 2
        self.art.setVisible(self.width() >= 760)
        if hasattr(self, "body") and isinstance(self.body.layout(), QVBoxLayout):
            compact = self.width() < 800
            margin = 16 if compact else 36
            self.body.layout().setContentsMargins(margin, 12, margin, 12)
            self.steps.setSpacing(1 if self.width() < 700 else 10)
            if self.page == 0:
                direction = QHBoxLayout.Direction
                self.gpu_cells.setDirection(direction.TopToBottom if compact else direction.LeftToRight)
        signature = (cols, self.page, id(self.tiles[0]) if self.tiles else 0, len(self.tiles))
        if force or signature != self._grid_sig:
            self._grid_sig = signature
            for i, t in enumerate(self.tiles):
                line = i // cols
                if hasattr(t, "info_button"):
                    line *= 2
                    self.grid.addWidget(t.info_button, line + 1, i % cols)
                self.grid.addWidget(t, line, i % cols)
            for i in range(3):
                self.grid.setColumnStretch(i, int(i < cols))
        self.balance.setVisible(self.width() > 880 and bool(self.balance.text()))
        if hasattr(self, "back"):
            self.back.setText(self.t("←  GPUs", "←  Gráficas") if self.width() > 720 else "←")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "grid"):
            self.reflow()
        if hasattr(self, "_geometry_timer") and self.isVisible():
            self._geometry_timer.start(400)

    def connected(self):
        try:
            st = cli.load_state(resolve_credentials=False)
        except TypeError:
            st = cli.load_state()
        if st.get("api_key"):
            self._log_secrets = [st["api_key"]]
        self.subtitle.setText(st.get("display_name", self.selected[0].name if self.selected else "Colab Bridge"))
        card, l = panel()
        top = QHBoxLayout()
        self.server_label = label(self.t("Server connected", "Servidor conectado"), "section")
        top.addWidget(self.server_label)
        top.addStretch()
        l.addLayout(top)
        l.addWidget(label(st.get("tunnel_url", ""), "small", True))
        self.usage = label((self.info or {}).get("gpu_name") or self.t("GPU", "GPU"), "section", True)
        l.addWidget(self.usage)
        self.gauge = QProgressBar()
        self.gauge.setRange(0, 100)
        self.gauge.setTextVisible(False)
        self.gauge.setAccessibleName(self.t("GPU memory usage", "Uso de memoria de la GPU"))
        l.addWidget(self.gauge)
        self.elapsed = label("")
        l.addWidget(self.elapsed)
        details = bridge.connection_details(st, self.lang)
        chat_status = self.t("Chat verified", "Chat verificado") if st.get("chat_ok") else self.t("Chat not checked yet", "Chat por comprobar")
        self.connection_details_label = label(details["text"], "small", True)
        l.addWidget(self.connection_details_label)
        l.addWidget(label(chat_status, "small", True))
        if self.api_only:
            self.action.setText(self.t("Copy API URL", "Copiar URL de la API"))
        else:
            ok_text = (self.t("OpenCode recognises the model.", "OpenCode reconoce el modelo.")
                       if any(m in self.buffer for m in ("OpenCode reconoce", "OpenCode recognizes"))
                       else self.t("Saved; OpenCode has not confirmed it yet.",
                                   "Guardado; OpenCode aún no lo confirma."))
            l.addWidget(label(ok_text, "small", True))
        self.connection = st
        if st.get("credential") and not st.get("api_key"):
            # El llavero se resuelve en segundo plano, nunca en el hilo UI.
            self.background("connection-key", cli.load_state)
        l.addWidget(label(self.t("Model  ", "Modelo  ") + st.get("resolved_model_id", st.get("alias", "")), "small", True))
        copy_buttons = [button(self.t("Copy URL", "Copiar URL"), lambda: self.copy_field("tunnel_url")),
                        button(self.t("Copy model", "Copiar modelo"), lambda: self.copy_field("resolved_model_id")),
                        button(self.t("Copy key", "Copiar clave"), lambda: self.copy_field("api_key"))]
        if self.client in ("Cline", "Continue", "Open WebUI"):
            copy_buttons.append(button(self.t("Copy config", "Copiar config"), self.copy_client_config))
        l.addLayout(row(*copy_buttons, None))
        self.change_model_btn = button(self.t("Change model", "Cambiar modelo"), self.change_model)
        self.change_model_btn.setToolTip(self.t(
            "Change model while keeping the active VM and GPU (hot-swap).",
            "Cambiar modelo manteniendo la VM y la GPU activas (hot-swap)."))
        l.addLayout(row(self.change_model_btn,
                        button(self.t("Refresh data", "Actualizar datos"), self.poll), None))
        self.box.addWidget(card)
        self.hardware = label(self.t("Checking GPU usage…", "Consultando uso de GPU…"), "small", True)
        l.addWidget(self.hardware)
        self.cost = label(self.t("Usage pending", "Consumo pendiente"), "small", True)
        l.addWidget(self.cost)
        if "benchmark" in self.tasks:
            bench_text = self.t("Running benchmark…", "Midiendo velocidad…")
        elif self._last_benchmark:
            bench_text = format_benchmark_result(self._last_benchmark, self.lang)
        else:
            bench_text = self.t("No benchmark yet", "Sin prueba de velocidad aún")
        self.benchmark_label = label(bench_text, "small", True)
        l.addWidget(self.benchmark_label)
        self.box.addWidget(label(bridge.client_text(self.client, self.lang), "small", True))
        self.benchmark_btn = button(self.t("Benchmark", "Probar velocidad"), self.run_benchmark)
        self.benchmark_btn.setEnabled("benchmark" not in self.tasks)
        extra_buttons = [button(self.t("Test chat", "Probar chat"), self.chat),
                         self.benchmark_btn,
                         button(self.t("Restore SSH", "Recuperar SSH"), lambda: self.run(["reconnect"]))]
        if not self.api_only and self.client == "OpenCode":
            extra_buttons.append(button(self.t("Copy test command", "Copiar comando de prueba"), self.copy_test))
        self.box.addLayout(row(*extra_buttons, None))
        self.hint.setText(self.t("T3 Code: Settings → Providers → refresh OpenCode → pick Colab.",
                                 "T3 Code: Settings → Providers → actualiza OpenCode → elige Colab."))
        if self.api_only:
            self.hint.setText(self.t("Paste URL, model and key into your client. OpenCode is untouched.",
                                     "Pega URL, modelo y clave en tu cliente. OpenCode no cambia."))
        elif self.client == "OpenCode":
            self.action.setText(self.t("Open OpenCode", "Abrir OpenCode"))
            self.hint.setText(self.t("Open your project, run opencode and pick Colab via /models.",
                                     "Abre tu proyecto, ejecuta opencode y elige Colab con /models."))
        self.poll()

    def copy_field(self, field):
        value = self.connection.get(field)
        if not value:
            return self.error(self.t("Connection data not available.", "Dato de conexión no disponible."))
        clipboard = QApplication.clipboard()
        clipboard.setText(value)
        self.hint.setText(self.t("Copied to the clipboard.", "Copiado al portapapeles."))
        if field == "api_key":
            self.hint.setText(self.t("Key copied for 45 s. It may remain in the clipboard history.",
                                     "Clave copiada durante 45 s. Puede permanecer en el historial del portapapeles."))
            def clear_key():
                if clipboard.text() == value:
                    clipboard.clear()
            QTimer.singleShot(45000, clear_key)

    def copy_client_config(self):
        st = getattr(self, "connection", None) or {}
        base_url = st.get("tunnel_url") or ""
        api_key = st.get("api_key") or ""
        model = st.get("resolved_model_id") or st.get("alias") or ""
        if not base_url or not api_key or not model:
            return self.error(self.t("Connection data not available.", "Dato de conexión no disponible."))
        details = bridge.connection_details(st, self.lang)
        snippet = bridge.client_config_snippet(
            self.client, base_url=base_url, api_key=api_key, model=model,
            context=details["context"], output=details["output"],
            vision=details["vision"], tools=details["tools"],
        )
        if not snippet:
            return
        clipboard = QApplication.clipboard()
        clipboard.setText(snippet)
        self.hint.setText(self.t(
            "Config copied for 45 s. It may remain in the clipboard history.",
            "Configuración copiada durante 45 s. Puede permanecer en el historial del portapapeles."))
        def clear_cfg():
            if clipboard.text() == snippet:
                clipboard.clear()
        QTimer.singleShot(45000, clear_cfg)

    def change_model(self):
        """Return to model selection while keeping the current VM and GPU active."""
        self.mark_activity()
        self.show_page(1)

    def run_benchmark(self):
        if "benchmark" in self.tasks:
            return
        st = getattr(self, "connection", None) or {}
        base_url = st.get("tunnel_url") or ""
        api_key = st.get("api_key") or ""
        model = st.get("resolved_model_id") or st.get("alias") or ""
        if not base_url or not model:
            return self.error(self.t("Connection data not available.", "Dato de conexión no disponible."))
        self.mark_activity()
        self._benchmark_epoch = getattr(self, "_session_epoch", 0)
        if hasattr(self, "benchmark_btn"):
            self.benchmark_btn.setEnabled(False)
        if hasattr(self, "benchmark_label"):
            self.benchmark_label.setText(self.t("Running benchmark…", "Midiendo velocidad…"))
        self.background("benchmark", lambda: run_streaming_benchmark(base_url, api_key, model))

    def poll(self):
        try:
            if self.polling or self.job or not cli.colab_exe().exists():
                return
        except Exception:
            self.polling = False
            return
        self.polling = True
        self.poll_serial += 1
        serial = self.poll_serial
        self.poll_started = time.monotonic()
        page, generation, session = self.page, self.poll_generation, self.session
        read_status = page in (1, 2) or self._idle_watch()
        def read():
            data = {"generation": generation, "page": page, "poll_serial": serial}
            try:
                try:
                    exe = cli.colab_exe()
                    usage = cli.run_capture(cli.colab_command(exe, "usage"), timeout=20, env=cli.colab_env())
                    data["usage_raw"] = usage.stdout
                except (OSError, subprocess.SubprocessError, cli.ToolError, ValueError):
                    data["usage_unavailable"] = True
                if read_status:
                    status_ok = False
                    try:
                        exe = cli.colab_exe()
                        rc, out, info = cli.run_remote(cli.REMOTE_AGENT, session, {"action": "status"},
                                                       exe, timeout=45, echo=False)
                        if isinstance(info, dict):
                            data["info"] = info
                            status_ok = info.get("ok") is not False and not info.get("error")
                            if not status_ok:
                                data["status_error"] = info.get("error") or remote_status_note(rc)
                        else:
                            data["info"] = {}
                            data["status_error"] = remote_status_note(rc, out)
                    except Exception as exc:
                        data["info"] = {}
                        data["status_error"] = str(exc)
                    data["status_ok"] = status_ok
                    # La consulta de sesiones solo se hace cuando status falla,
                    # para no alargar cada poll normal.
                    if not status_ok:
                        try:
                            exe = cli.colab_exe()
                            sessions = cli.run_capture(cli.colab_command(exe, "sessions"), timeout=30,
                                                       env=cli.colab_env())
                            if sessions.returncode == 0:
                                data["session_exists"] = session in cli.parse_sessions(sessions.stdout)
                        except Exception:
                            pass
                if page == 2:
                    try:
                        st = cli.load_state()
                        data["online"] = bool(st.get("tunnel_url") and cli.check_endpoint(st["tunnel_url"], st["api_key"], st["alias"])["ok"])
                    except Exception:
                        data["online"] = False
            except Exception as exc:
                data["poll_error"] = str(exc)
            finally:
                try:
                    self.stats.emit(data)
                except Exception:
                    pass
        threading.Thread(target=read, daemon=True).start()

    def _schedule_next_poll(self, ok=True):
        if ok:
            delay = POLL_INTERVAL
        else:
            delay = min(300, POLL_INTERVAL * (2 ** min(max(self.status_failures, 1), 2)))
        self.next_poll = time.monotonic() + delay

    def metrics(self, data):
        serial = data.get("poll_serial") if isinstance(data, dict) else None
        stale_serial = serial is not None and serial != self.poll_serial
        try:
            if stale_serial:
                return
            if serial is None or serial == self.poll_serial:
                self.polling = False
            if not isinstance(data, dict):
                return
            same_generation = data.get("generation", self.poll_generation) == self.poll_generation
            if same_generation and data.get("status_ok") is not False and isinstance(data.get("info"), dict):
                # Vale en cualquier pagina, aunque se haya cambiado durante el sondeo.
                self._note_gpu_reading(data["info"])
            if not same_generation or data.get("page", self.page) != self.page:
                self.next_poll = 0
                return
            self.usage_raw = data.get("usage_raw", "")
            self.refresh_balance()
            page = self.page
            info = data.get("info") if isinstance(data.get("info"), dict) else {}
            status_ok = data.get("status_ok")
            if not self.job:
                if status_ok:
                    if self._recheck_exhausted or (self._late_assignment and self._recheck_negatives):
                        self._late_vm_found()
                    self.status_failures = 0
                    if self.has_gpu() and info:
                        self.update_vm(info)
                        # Solo si la lista se pinto sin lectura real: repintar en
                        # cada sondeo podria quitar la seleccion por un fallo puntual.
                        if (page == 1 and (self.info or {}).get("free_gib") is None
                                and info.get("vram_gib") and info.get("free_gib") is not None):
                            self.info = info
                            self.show_gpu_subtitle()
                            self.refresh()
                elif "status_ok" in data:
                    # Solo una ausencia confirmada por `colab sessions` demuestra
                    # que la VM se perdio; un fallo de red/status no la mata.
                    # Con una reserva sin confirmar decide la serie de consultas.
                    if data.get("session_exists") is False:
                        if self._recheck_exhausted and not self._late_assignment:
                            self._resume_reservation_check()
                        if not self._late_assignment:
                            self._mark_vm_lost()
                            return
                    self.status_failures += 1
                    if data.get("session_exists") is True and page == 2:
                        self.hint.setText(self.t(
                            "Could not read the server status; the VM is still active. Retrying…",
                            "No se pudo consultar el estado del servidor; la VM sigue activa. Reintentando…"))
                elif self.has_gpu() and info:
                    self.update_vm(info)
            if page != 2 or self.job:
                self._schedule_next_poll(ok=bool(status_ok) if "status_ok" in data else True)
                return
            usage = bridge.usage(self.usage_raw, self.lang)
            if usage:
                self.cost.setText(usage + " · " + self.t("account estimate", "estimación de la cuenta"))
            else:
                self.cost.setText(self.t("Usage unavailable", "Consumo no disponible"))
            online = data.get("online")
            # El endpoint respondiendo manda aunque el status falle o diga lo
            # contrario: limpia cualquier alerta previa de servidor detenido.
            if online is True:
                self._clear_server_down_state()
            if status_ok is True and online is not True:
                if info.get("server_running") is True:
                    self._clear_server_down_state()
                elif info.get("server_running") is False:
                    self.server_down_streak += 1
                    if self.server_down_streak >= STATUS_FAILURE_THRESHOLD:
                        self._show_server_down(info)
                else:
                    self.server_down_streak = 0
            if "online" in data:
                if data["online"]:
                    self.subtitle.setText(self.selected[0].name if self.selected else "Colab Bridge")
                    self.server_label.setText(self.t("Server connected", "Servidor conectado"))
                    self.offline_streak = 0
                else:
                    self.offline_streak += 1
                    if self._server_down_notified:
                        self.subtitle.setText(self.t(
                            "The model server is not running. The GPU stays reserved.",
                            "El servidor del modelo no está en marcha. La GPU sigue reservada."))
                        self.server_label.setText(self.t("Server stopped on the active VM",
                                                         "Servidor detenido en la VM activa"))
                    else:
                        self.subtitle.setText(self.t("No response from the server. Check the status.",
                                                     "Sin respuesta del servidor. Comprueba el estado."))
                        self.server_label.setText(self.t("Connection not confirmed", "Conexión sin confirmar"))
            if (data.get("online") is False and status_ok is not False and info.get("server_running")
                    and pref_bool(self.prefs, "reconnect", True)
                    and self.offline_streak >= OFFLINE_RECONNECT_THRESHOLD
                    and time.monotonic() > self.retry_at):
                self.retry_at = time.monotonic() + 90
                self.offline_streak = 0
                self.run(["reconnect"])
            if status_ok is not False:
                if info.get("temperature") is not None:
                    load = valid_utilization(info.get("utilization"))
                    load = "—" if load is None else f"{load:g}"
                    self.hardware.setText(f"{self.t('Temperature', 'Temperatura')}  {info['temperature']} °C     ·     GPU  {load} %")
                if info.get("vram_gib") and info.get("free_gib") is not None:
                    self.info = info
                    total = info["vram_gib"]
                    used = total - info["free_gib"]
                    self.usage.setText(f"{info['gpu_name']}   ·   {used:.1f} {self.t('of', 'de')} {total:.1f} GiB {self.t('in use', 'en uso')}")
                    self.gauge.setValue(round(100 * used / total))
                    self.gauge.setAccessibleDescription(f"{used:.1f} / {total:.1f} GiB")
            self._schedule_next_poll(ok=bool(status_ok) if "status_ok" in data else True)
        finally:
            if not stale_serial and (serial is None or serial == self.poll_serial):
                self.polling = False

    def set_speed(self, number, kind):
        self.speed_num, self.speed_kind = str(number), kind
        self.speed = self.speed_text()

    def speed_text(self):
        if not self.speed_num:
            return self.t("Speed not available", "Velocidad no disponible")
        suffix = self.t("in the test", "en la prueba") if self.speed_kind == "test" else self.t("in chat", "en el chat")
        return f"{self.speed_num} tokens/s {suffix}"

    def tick(self):
        now = time.monotonic()
        if self.task_started:
            for kind, started in list(self.task_started.items()):
                # Deadline por kind: una tarea colgada (hilo que nunca vuelve)
                # caduca e invalida su generacion para no bloquear el kind.
                if now - started >= task_deadline(kind):
                    self._expire_task(kind)
        if self.polling and self.poll_started and now - self.poll_started >= POLL_DEADLINE:
            # Un poll colgado no debe desactivar los siguientes para siempre.
            # La generacion invalida el resultado viejo sin pisar el flag de uno nuevo.
            self.polling = False
            self.poll_serial += 1
            self.poll_started = 0.0
            self.next_poll = now + 5
        if self.job:
            base_stage = getattr(self, "stage", "") or self.t("Working", "Trabajando")
            stage = base_stage
            since = getattr(self, "since", now)
            remaining = getattr(self, "retry_deadline", 0) - now
            if remaining > 0:
                stage += f"  {int(remaining + .999)} s"
            elif getattr(self, "retry_deadline", 0):
                stage = self.t("Checking availability", "Comprobando disponibilidad")
                base_stage = stage
            elapsed = max(0, int(now - since))
            self.hint.setText(stage)
            # La cuenta atras no se anuncia cada segundo; solo cambia la etapa base.
            if base_stage != getattr(self, "_last_announced_stage", None):
                self._last_announced_stage = base_stage
                announce(self.hint, base_stage, QAccessible.Event.Announcement)
            self.job_time.setText(f"{elapsed // 60:02}:{elapsed % 60:02}")
        elif self.page == 2 and hasattr(self, "elapsed"):
            secs = int(now - (self.started or now))
            text = f"{self.t('Elapsed', 'Tiempo')}   {secs // 3600:02}:{secs // 60 % 60:02}:{secs % 60:02}    ·    {self.speed_text()}"
            if secs >= SESSION_WARNING_SECONDS:
                text += "    ·    " + self.t("Near Colab session limit", "Cerca del límite de sesión de Colab")
            self.elapsed.setText(text)
        if (self.page in (1, 2) or self._idle_watch()) and now >= self.next_poll:
            self.poll()
        self._check_idle_shutdown(now)
        self._check_unconfirmed_reservation(now)
        if now >= self.next_catalog_check:
            self.next_catalog_check = now + CATALOG_HEALTH_INTERVAL
            self.check_catalog_health()

    # ------------------------------------------------------------------ acciones
    def set_reserved(self, value):
        self.pending = bool(value)
        self.save_preference("reserved", self.pending)
        self.controls()

    def has_gpu(self):
        return bool(self.pending or self.info)

    def next(self):
        if self.page == 0:
            if not cli._ssh_exe() or not cli._ssh_keygen():
                self.error(self.t("Enable OpenSSH Client in the optional Windows features before reserving.",
                                  "Activa Cliente OpenSSH en las características opcionales de Windows antes de reservar."))
                return
            self.last_wait, self.last_ram = self.wait.currentText(), self.ram.isChecked()
            self.last_fallback = pref_bool(self.prefs, "gpu_fallback", True)
            self.install_auto = self.automatic.isChecked()
            self.choose_client(self.destination.currentText())
            self.use_drive = self.drive.isChecked()
            if self.use_drive and QMessageBox.question(self, self.t("Authorize Google Drive", "Autorizar Google Drive"),
                    self.t("The VM will have access to your Drive. Models will take up space in MyDrive/ColabBridge. Continue?",
                           "La VM tendrá acceso a tu Drive. Los modelos ocuparán espacio en MyDrive/ColabBridge. ¿Continuar?")) != QMessageBox.Yes:
                return
            self.save_preference("client", self.client)
            self.save_preference("gpu", GPU_OPTIONS[self.gpu][3])
            self.save_preference("wait", self.last_wait)
            self.save_preference("ram", self.last_ram)
            self.save_preference("gpu_fallback", self.last_fallback)
            self.set_reserved(True)
            self.run(["reserve", "--gpu", GPU_OPTIONS[self.gpu][3], "--max-wait", self.last_wait,
                      *(["--high-mem"] if self.last_ram else []),
                      *(["--fallback"] if self.last_fallback else [])])
        elif self.page == 1 and self.selected:
            m, ctx = self.selected
            requested = 0 if not self.context.currentIndex() else int(self.context.currentText())
            kv = self._effective_kv_cache(m)
            ram = self.available_ram()
            ctx = m.context(self.available(), self.vision.isChecked(), requested,
                            kv_cache=kv, ram_gib=ram)
            state, reason = m.compatibility(
                self.info.get("gpu_name", ""), self.available(),
                self.info.get("compute_capability"), ctx or 4096,
                vision=self.vision.isChecked(), kv_cache=kv, ram_gib=ram)
            if not m.backend:
                state = "incompatible"
            if state == "incompatible" or not ctx:
                self.error(self.t("This model is no longer compatible with the current GPU state.",
                                  "Este modelo ya no es compatible con el estado actual de la GPU.",
                                  "Este modelo xa non é compatible co estado actual da GPU."))
                self.refresh()
                return
            if m.gated and not self._has_hf_token():
                self.error(self.t(
                    "Gated model: set HF_TOKEN or save it in Options → Hugging Face token…",
                    "Modelo gated: define HF_TOKEN o guárdalo en Opciones → Token de Hugging Face…",
                    "Modelo gated: define HF_TOKEN ou gárdao en Opcións → Token de Hugging Face…"))
                return
            self.mark_activity()
            self.selected = (m, ctx)
            args = m.args(ctx, self.vision.isChecked(), kv_cache=kv)
            args.extend(self._session_args())
            self.run(args)
        elif self.page == 2:
            if self.client == "OpenCode":
                self.open_opencode()
            elif self.api_only:
                self.copy_field("tunnel_url")
            else:
                self.open_t3()

    def copy_test(self):
        QApplication.clipboard().setText('opencode run -m colab/' + self.connection["alias"] + ' "Calculate 17 times 3"')
        self.hint.setText(self.t("Command copied.", "Comando copiado."))

    def open_opencode(self):
        exe = shutil.which("opencode")
        if not exe:
            return self.error(self.t("Install OpenCode and restart Colab Bridge so it can be detected.",
                                     "Instala OpenCode y reinicia Colab Bridge para detectarlo."))
        directory = QFileDialog.getExistingDirectory(self, self.t("Project for OpenCode", "Proyecto para OpenCode"))
        if not directory:
            return
        try:
            env = cli.colab_env()
            if os.name == "nt":
                subprocess.Popen([exe], cwd=directory, env=env,
                                 creationflags=subprocess.CREATE_NEW_CONSOLE)
            elif sys.platform == "darwin":
                # `open -a Terminal` no permite inyectar el entorno en el shell
                # que abre Terminal; se pasa un entorno limpio al lanzador como
                # mejor esfuerzo (si Terminal ya esta abierto puede ignorarlo).
                subprocess.Popen(["open", "-a", "Terminal", directory], env=env)
                self.hint.setText(self.t("In Terminal run opencode and select the model with /models.",
                                         "En Terminal ejecuta opencode y selecciona el modelo con /models."))
            else:
                terminal = shutil.which("x-terminal-emulator") or shutil.which("xterm")
                if not terminal:
                    return self.error(self.t("Open a terminal in your project and run opencode.",
                                             "Abre una terminal en tu proyecto y ejecuta opencode."))
                subprocess.Popen([terminal, "-e", exe], cwd=directory, env=env)
        except OSError as exc:
            self.error(str(exc))

    def open_t3(self):
        if os.name != "nt":
            if sys.platform == "darwin":
                subprocess.Popen(["open", "-a", "T3 Code"])
            elif shutil.which("t3code"):
                subprocess.Popen(["t3code"])
            else:
                self.error(self.t("Open T3 Code from the applications menu.", "Abre T3 Code desde el menú de aplicaciones."))
            return
        folder = Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "t3code"
        exe = next(folder.glob("T3 Code*.exe"), None) or shutil.which("t3code")
        if not exe:
            exe, _ = QFileDialog.getOpenFileName(self, self.t("Select T3 Code", "Selecciona T3 Code"), "", "T3 Code (*.exe)")
        if exe:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(exe)))

    def back_to_gpu(self):
        if QMessageBox.question(self, self.t("Go back", "Volver"),
                self.t("The session stays active if it exists. To request another GPU, release the current one first. Go back to the selection?",
                       "La sesión seguirá activa si existe. Para pedir otra GPU, primero libera la actual. ¿Volver a la selección?")) == QMessageBox.Yes:
            self.show_page(0)

    def controls(self):
        busy = bool(self.job)
        loading = not getattr(self, "_state_loaded", True)
        searching = busy and self.page == 0
        self.back.setVisible(self.page != 0)
        self.back.setEnabled(not busy and not loading)
        # Mientras se busca GPU la pagina sigue activa: la tarjeta elegida conserva su resaltado.
        self.body.setEnabled(not loading and (not busy or self.page == 0))
        if getattr(self, "opt_panel", None) is not None:
            self.opt_panel.setEnabled(not busy and not loading)
        if self.page == 0:
            for tile in self.tiles:
                tile.setAttribute(Qt.WA_TransparentForMouseEvents, searching or loading)
        if hasattr(self, "mark_searching_tiles"):
            self.mark_searching_tiles()
        self.login.setEnabled(not busy and not loading)
        self.vm.setVisible(self.has_gpu())
        self.vm_refresh.setEnabled(not busy and not loading and self.page in (1, 2))
        self.release.setEnabled(not busy and not loading and self.has_gpu())
        self.release.setToolTip(self.t("Stop the Colab VM and release the GPU", "Detener la VM de Colab y liberar la GPU")
                                if self.has_gpu() else self.t("No GPU in use", "No hay ninguna GPU en uso"))
        can_restart = (getattr(self, "pending_restart", None) is not None
                       and not self._restart_blocked())
        self.restart_update.setVisible(can_restart)
        self.restart_update.setEnabled(can_restart and not loading)
        # Opciones sigue disponible durante la busqueda; las acciones incompatibles se desactivan dentro.
        self.options.setEnabled(True)
        self.sync_menu_state()
        self.action.setVisible(not busy)
        self.action.setEnabled(not loading and (self.page != 1 or bool(self.selected)))
        self.cancel.setVisible(busy)
        self.cancel.setEnabled(busy)
        self.progress.setVisible(busy)
        self.job_time.setVisible(busy)
        height = self.cancel.sizeHint().height() if busy else 0
        self.job_time.setMinimumHeight(height)
        self.hint.setMinimumHeight(height)
        self.hint.set_busy(busy)

    def run(self, args):
        if self.job or not getattr(self, "_state_loaded", True):
            return
        self._last_job_args = list(args)
        self._last_announced_stage = None
        self.poll_generation += 1
        self.poll_serial += 1
        self.polling = False
        self.poll_started = 0.0
        self.job = args[0]
        job_name = self.job
        if self.job in ("reserve", "up", "down"):
            self.recovery_superseded = True
            self._cancel_reservation_check()
        if self.job in ("reserve", "up"):
            # Queda guardado antes de lanzar el CLI: si la UI muere, se comprueba al abrir.
            self.save_preference("reserved", True)
        if self.job in ("reserve", "up"):
            args = [*args, "--session", self.session]
        self.stage = {
            "reserve": self.t("Searching for a GPU on Colab", "Buscando GPU en Colab"),
            "up": self.t("Preparing the machine", "Preparando la máquina"),
            "down": self.t("Releasing the GPU", "Liberando GPU"),
            "login": self.t("Connecting to Google", "Conectando con Google"),
        }.get(self.job, self.t("Contacting the service", "Consultando el servicio"))
        self.retry_deadline = 0
        self.progress_line = ""
        self.since = time.monotonic()
        self.buffer = ""
        self.cancelled = False
        self.searching_gpu = None
        with self._proc_lock:
            self.proc = None
            self.starting = True
            self._cancel_requested = False
        if self.page == 0:
            self.mark_searching_tiles()
        self.progress.setRange(0, 0)
        self.clear_alert()
        self.controls()
        self.tick()
        def worker():
            code = 1
            try:
                process_env = cli.colab_env(keep_hf_token=True)
                # EN conserva el diccionario EN parcial; ES/GL usan el log en espanol.
                process_env["COLAB_T3_LANG"] = self.lang if self.lang in ("en", "es") else "es"
                cancelled_before_start = False
                with self._proc_lock:
                    if self._cancel_requested:
                        self.starting = False
                        cancelled_before_start = True
                if cancelled_before_start:
                    self.finished.emit(1)
                    return
                # Popen fuera del lock: si Cancelar llega mientras arranca, stop()
                # marca _cancel_requested sin bloquear el hilo UI y aqui se mata.
                proc = subprocess.Popen([job_exe_path(), "-u", job_script_path(), *args],
                    cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    env=process_env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    start_new_session=os.name != "nt")
                with self._proc_lock:
                    self.proc = proc
                    self.starting = False
                    write_job_pid(proc.pid, job_name, created_at=time.time())
                    cancel_now = self._cancel_requested
                if cancel_now:
                    terminate_process_gracefully(proc.pid, proc.poll)
                with proc as active:
                    decoder = codecs.getincrementaldecoder("utf-8")("replace")
                    while chunk := active.stdout.read1(8192):
                        self.output.emit(decoder.decode(chunk))
                    code = active.wait()
            except Exception as exc:
                self.output.emit(str(exc))
            self.finished.emit(code)
        threading.Thread(target=worker, daemon=True).start()

    def consume(self, text):
        text = cli.ANSI_RE.sub("", text)
        self.buffer += text
        if len(self.buffer) > 65536:
            # Keep protocol results even if progress output fills the parsing window.
            head, tail = self.buffer[:-32768], self.buffer[-32768:]
            split = tail.find("\n")
            if split >= 0:
                head += tail[:split]
                tail = tail[split+1:]
            markers = ("TOOLS=ok", "OpenCode reconoce", "OpenCode recognizes",
                       "Iniciando llama-server", "Starting llama-server")
            saved = [m for m in markers if m in head]
            for pattern in (r"GPU_INFO=[^\n]+", r"SPEED=[\d.]+"):
                matches = re.findall(pattern, head)
                if matches:
                    saved.append(matches[-1][:8192])
            self.buffer = "\n".join([*saved, tail])
        self.append_log(text)
        prompt = "Press Enter after you have granted access"
        if prompt in self.buffer:
            self.buffer = self.buffer.replace(prompt, "")
            links = re.findall(r"https://[\w.-]+\.google\.com/\S+", self.buffer)
            if links:
                self.url = links[-1]
                self.authbar.show()
                self.auth.setEnabled(False)
                self.auth.setPlaceholderText(self.t("After authorizing Drive, click Send", "Tras autorizar Drive, pulsa Enviar"))
                self.stage = self.t("Authorize Drive in the browser and click Send", "Autoriza Drive en el navegador y pulsa Enviar")
            else:
                self.google_link.hide()
                self.error(self.t("Open the Drive link in View activity and click Send after authorizing.",
                                  "Abre el enlace de Drive en Ver actividad y pulsa Enviar tras autorizar."))
                self.authbar.show()
                self.auth.setEnabled(False)
        if "Enter the authorization code:" in self.buffer:
            matches = re.findall(r"https://accounts\.google\.com/\S+", self.buffer)
            if matches and self.authbar.isHidden():
                self.url = matches[-1]
                self.authbar.show()
                self.auth.setFocus()
                self.stage = self.t("Authorize your account in Google and paste the code", "Autoriza tu cuenta en Google y pega el código")
                self.buffer = self.buffer.replace("Enter the authorization code:", "")
        stages = [
            (("Solicitando ", "Requesting "), "Requesting GPU", "Solicitando GPU", "Solicitando GPU"),
            (("sin capacidad", "no capacity"), "Waiting for availability", "Esperando disponibilidad", "Agardando pola dispoñibilidade"),
            (("Preparando la VM", "Preparing the Colab VM"), "Preparing llama.cpp for CUDA", "Preparando llama.cpp para CUDA", "Preparando llama.cpp para CUDA"),
            ((" :: ",), "Downloading weights", "Descargando pesos", "Descargando pesos"),
            (("Iniciando llama-server", "Starting llama-server"), "Loading the model into the GPU", "Cargando el modelo en la GPU", "Cargando o modelo na GPU"),
            (("Iniciando vLLM", "Starting vLLM"), "Loading the model into the GPU", "Cargando el modelo en la GPU", "Cargando o modelo na GPU"),
            (("Instalando vLLM", "Installing vLLM"), "Installing vLLM on the VM", "Instalando vLLM en la VM", "Instalando vLLM na VM"),
            # Despues del generico: gana la ultima coincidencia de la linea.
            (("Instalando el fork oficial de vLLM", "Installing the Mistral vLLM fork", "vLLM (fork Mistral)"), "Installing the Mistral vLLM fork", "Instalando el fork de vLLM de Mistral", "Instalando o fork de vLLM de Mistral"),
            (("no es compatible con NemoChonk", "Incompatible GPU for this model"), "Incompatible GPU for this model", "GPU incompatible con este modelo", "GPU incompatible con este modelo"),
            (("Abriendo tunel", "Opening local SSH tunnel", "Opening a Cloudflare tunnel"), "Opening the SSH tunnel", "Abriendo el túnel SSH", "Abrindo a túnel SSH"),
            (("Probando una peticion", "Testing a minimal chat request"), "Testing chat", "Probando el chat", "Probando o chat"),
            (("Validando herramientas", "Validating tools"), "Validating tools", "Validando herramientas", "Validando ferramentas"),
            (("Configuracion de OpenCode", "OpenCode configuration updated"), "Configuring OpenCode", "Configurando OpenCode", "Configurando OpenCode"),
        ]
        lines = (getattr(self, "progress_line", "") + text).replace("\r", "\n").split("\n")
        self.progress_line = lines.pop()[-2048:]
        for line in lines:
            for markers, en, es, gl in stages:
                if any(marker in line for marker in markers):
                    self.retry_deadline = 0
                    self.stage = self.t(en, es, gl)
                    self.progress.setRange(0, 0)
                    gpu = re.search(r"(?:Solicitando|Requesting) ([A-Z0-9]+)[. ]", line)
                    if gpu:
                        self.stage += "  ·  " + gpu[1]
                        if self.job == "reserve":
                            self.set_searching_gpu(gpu[1])
                    elif any(m in line for m in ("sin capacidad", "no capacity")) and self.job == "reserve":
                        self.set_searching_gpu(None)
            retry = re.search(r"GPU_(RETRY|TIMEOUT)=(\d+(?:\.\d+)?)", line)
            if retry:
                self.retry_deadline = time.monotonic() + float(retry[2])
                self.stage = (self.t("No capacity · Retrying in", "Sin capacidad · Nuevo intento en")
                              if retry[1] == "RETRY" else self.t("Search ends in", "La búsqueda termina en"))
                if self.job == "reserve":
                    self.set_searching_gpu(None)
            transfer = re.search(r"TRANSFER_GIB=(\d+(?:\.\d+)?)", line)
            if transfer and self.selected and not any(
                    m in self.buffer for m in ("Iniciando llama-server", "Starting llama-server",
                                               "Iniciando vLLM", "Starting vLLM")):
                download = getattr(self.selected[0], "download_gib", 0)
                size = download if isinstance(download, (int, float)) and download else self.selected[0].size
                value = float(transfer[1])
                self.stage = self.t("Downloading model", "Descargando modelo") + f"   ·   {value:.2f} GiB"
                if size and value > 0:
                    percent = min(99, int(100 * value / size))
                    self.stage += f" / ~{size:.1f} GiB   ·   ≈{percent}%"
                    self.progress.setRange(0, 100)
                    self.progress.setValue(percent)
        self.tick()

    def send(self):
        with self._proc_lock:
            proc = self.proc
        if proc and (self.auth.text().strip() or not self.auth.isEnabled()):
            try:
                proc.stdin.write((self.auth.text().strip() + "\n").encode())
                proc.stdin.flush()
                self.stage = self.t("Validating authorization", "Validando autorización")
            except OSError:
                self.error(self.t("Google did not receive the code. Try Connect again.", "Google no recibió el código. Vuelve a conectar."))
            self.auth.clear()
            self.auth.setEnabled(True)
            self.auth.setPlaceholderText(self.t("Paste the Google code", "Pega el código de Google"))
            self.authbar.hide()

    def error(self, text, retry=None):
        full = str(text)
        self.last_error = full
        self._retry_args = list(retry) if retry else None
        shown = full if len(full) <= 360 else full[:357] + "…"
        self.alert.setText(shown)
        self.alert.setToolTip(full)
        self.alert.show()
        if hasattr(self, "alert_copy"):
            self.alert_copy.show()
            self.alert_copy.setEnabled(bool(full))
        if hasattr(self, "alert_retry"):
            self.alert_retry.setVisible(bool(retry))
        announce(self.alert, self.t("Error: ", "Error: ") + full)
        self.alert.setAccessibleDescription(full)
        if self.isVisible() and QApplication.focusWidget() is None:
            self.alert.setFocus(Qt.OtherFocusReason)

    def retry_error(self):
        args = getattr(self, "_retry_args", None)
        if not args or self.job or not getattr(self, "_state_loaded", True):
            return
        self.clear_alert()
        if args and args[0] == "reserve":
            self.set_reserved(True)
        self.run(args)

    def copy_error(self):
        if not self.last_error:
            return
        QApplication.clipboard().setText(self.last_error)
        self.hint.setText(self.t("Error detail copied to the clipboard.",
                                 "Detalle del error copiado al portapapeles.",
                                 "Detalle do erro copiado ao portapapeis."))

    def done(self, code):
        with self._proc_lock:
            job = self.job
            self.job = None
            self.proc = None
            self.starting = False
            self._cancel_requested = False
        clear_job_pid()
        if job in ("reserve", "up") or (job == "down" and self.cancelled):
            # Buscar o instalar puede durar mas que el limite: el reposo empieza ahora.
            self.mark_activity()
        elif job == "down" and self._idle_shutdown_triggered:
            self._idle_shutdown_triggered = False
            self._idle_retry_at = time.monotonic() + IDLE_RETRY_DELAY
        self.searching_gpu = None
        if hasattr(self, "mark_searching_tiles"):
            self.mark_searching_tiles()
        if self.log_pending or self.discard_log_line:
            self.append_log("\n")
        self.google_link.show()
        self.auth.setEnabled(True)
        self.auth.setPlaceholderText(self.t("Paste the Google code", "Pega el código de Google"))
        self.auth.clear()
        self.authbar.hide()
        if self._closing:
            self.exit_after_down = False
            self.controls()
            self.close()
            return
        if code or self.cancelled:
            self.exit_after_down = False
            detail = self.mask_log(self.buffer.split("ERROR: ")[-1],
                                   getattr(self, "_log_secrets", [])).strip().splitlines()
            msg = (self.t("Operation cancelled.", "Operación cancelada.") if self.cancelled
                   else (detail[0][:190] if detail else self.t("Operation failed.", "Operación fallida.")))
            retry = getattr(self, "_last_job_args", None)
            if job in ("reserve", "up"):
                # Solo cambia lo que se muestra; la reserva guardada se borra
                # cuando Colab confirma que no queda ninguna VM.
                self.pending = False
                # `up` sin --existing tambien reserva VM; con --existing no pide ninguna.
                self._late_assignment = job == "reserve" or bool(retry and "--existing" not in retry)
                msg += " " + self.t("The GPU might still be active.", "La GPU podría seguir activa.")
                self.error(msg, retry=retry)
                self._reservation_error, self._reservation_retry = self.last_error, retry
                if self._late_assignment:
                    # Por si la primera consulta se pierde (caduca o la pisa otro trabajo).
                    self._schedule_recheck()
                self._probe_reason, self._probe_job = "after_failure", job
                self.probe()
            elif job == "down":
                msg += " " + self.t(
                    "The GPU might still be active. Retry Release GPU or use Reconnect to recover the connection.",
                    "La GPU podría seguir activa. Reintenta Liberar GPU o usa Reconectar para recuperar la conexión.")
                self.error(msg, retry=retry)
            else:
                self.error(msg, retry=retry)
            self.controls()
            return
        self._last_job_args = None
        self.controls()
        self.hint.setText(self.t("Check the activity to see the details.", "Consulta la actividad para ver los detalles."))
        if job == "reserve":
            rows = re.findall(r"GPU_INFO=(.+)", self.buffer)
            if not rows:
                self.error(self.t("Could not read the GPU. Check the session or release it.",
                                  "No se pudo leer la GPU. Comprueba la sesión o libérala."))
                return
            self.info = json.loads(rows[-1])
            self.sync_gpu_from_info(self.info)
            self.update_vm(self.info)
            st = cli.load_state()
            ts = st.get("session_started_at") if isinstance(st, dict) and st.get("session") == self.session else None
            if not ts:
                ts = self.session_started_at
            if self.info.get("uptime_seconds") is not None:
                try:
                    uptime = max(0.0, float(self.info["uptime_seconds"]))
                    # Una marca mucho mas vieja que la VM es de una sesion anterior.
                    if not ts or time.time() - float(ts) > uptime + 600:
                        ts = time.time() - uptime
                except (TypeError, ValueError):
                    pass
            if ts:
                self.session_started_at = ts
                try:
                    age = max(0.0, time.time() - float(ts))
                except (TypeError, ValueError):
                    age = 0.0
                self.started = time.monotonic() - age
            else:
                self.started = time.monotonic()
                self.session_started_at = time.time()
            self.status_failures = 0
            self.offline_streak = 0
            self.show_page(1)
            self.notify_gpu_found(self.info)
            if self.install_auto and self.selected:
                self.next()
            else:
                self.poll()
        elif job == "up":
            self._new_session_epoch()
            self._last_benchmark = None
            self.transcript = []
            self._reset_chat_history()
            speed = re.findall(r"SPEED=([\d.]+)", self.buffer)
            self.set_speed(speed[-1] if speed else "", "test")
            st = cli.load_state()
            self.session_started_at = st.get("session_started_at")
            if self.started is None:
                age = 0.0
                if self.session_started_at:
                    try:
                        age = max(0.0, time.time() - float(self.session_started_at))
                    except (TypeError, ValueError):
                        age = 0.0
                self.started = time.monotonic() - age
            self.status_failures = 0
            self.offline_streak = 0
            self.server_down_streak = 0
            self._server_down_notified = False
            self.show_page(2)
        elif job == "down":
            self._new_session_epoch()
            self._last_benchmark = None
            self.info = None
            self.session_started_at = None
            self.started = None
            self.status_failures = 0
            self.offline_streak = 0
            self.server_down_streak = 0
            self._server_down_notified = False
            self.set_reserved(False)
            self.connection = {}
            self.transcript = []
            self._reset_chat_history()
            if self.exit_after_down:
                self.close()
                return
            self.usage_raw = ""
            self.refresh_balance()
            self.show_page(0)
            self.poll()
            self.hint.setText(self.t("Session stopped on Colab.", "Sesión detenida en Colab."))
        elif job == "reconnect":
            self.offline_streak = 0
            self.status_failures = 0
            if self.page == 2:
                url = cli.load_state(resolve_credentials=False).get("tunnel_url")
                if url and url != (self.connection or {}).get("tunnel_url"):
                    # Cloudflare cambia de URL: copiar, chat y benchmark usaban la antigua.
                    self.show_page(2)
            self.hint.setText(self.t("Tunnel restored.", "Túnel recuperado."))
            self.poll()
        elif job == "login":
            self.google_connected = True
            self.login.setText(self.t("Google connected", "Google conectado"))
            self.hint.setText(self.t("Account linked. You can now search for a GPU.", "Cuenta vinculada. Ya puedes buscar una GPU."))
            self.poll()
        else:
            self.hint.setText(self.t("Operation completed. Check the activity.", "Operación completada. Consulta la actividad."))
        if job in ("status", "login"):
            self._probe_after_action()
        self.controls()

    def down(self):
        if not self.has_gpu():
            return
        if QMessageBox.question(self, self.t("Release GPU", "Liberar GPU"),
                self.t(f"Stop the session '{self.session}' on Colab? Temporary files on the VM will be lost.",
                       f"¿Detener la sesión '{self.session}' en Colab? Se perderán los archivos temporales de la VM.",
                       f"Deter a sesión '{self.session}' en Colab? Perderanse os ficheiros temporais da VM.")) == QMessageBox.Yes:
            self.run(["down", "--session", self.session])

    def _cancel_job(self):
        with self._proc_lock:
            if not self.job:
                return
            self.cancelled = True
            self._cancel_requested = True
            proc = self.proc
        if proc is not None and proc.poll() is None:
            pid = proc.pid
            threading.Thread(target=lambda p=proc, n=pid: terminate_process_gracefully(n, p.poll),
                             daemon=True).start()
        # Si aun estaba arrancando (starting), el worker ve _cancel_requested y
        # emite finished(1) sin dejar ningun proceso huerfano.

    def stop(self):
        if not self.job:
            return
        job = self.job
        if QMessageBox.question(self, self.t("Cancel", "Cancelar"),
                self.t("Stop the local operation? The VM may keep consuming units until you click Release GPU.",
                       "¿Detener la operación local? La VM puede seguir consumiendo unidades hasta que pulses Liberar GPU.")) == QMessageBox.Yes:
            # The modal dialog can dispatch completion events or start a new job.
            if self.job != job:
                return
            self._cancel_job()

    def closeEvent(self, event):
        self._save_geometry()
        if self._closing:
            event.accept()
            return
        active_job = bool(self.job)
        active_update = "download" in self.tasks
        if active_job or active_update:
            if active_job:
                question = self.t("Close and stop the active operation? The local process will be terminated; the VM may stay active until you release the GPU.",
                                 "¿Cerrar y detener la operación activa? Se terminará el proceso local; la VM puede seguir activa hasta que liberes la GPU.",
                                 "¿Pechar e deter a operación activa? Terminarase o proceso local; a VM pode seguir activa ata que liberes a GPU.")
            else:
                question = self.t("An update download or installation is in progress. Close anyway and interrupt it?",
                                 "Hay una descarga o instalación de actualización en curso. ¿Cerrar de todos modos e interrumpirla?",
                                 "Hai unha descarga ou instalación de actualización en curso. ¿Pechar de todos os xeitos e interrompela?")
            if QMessageBox.question(self, self.t("Close", "Cerrar", "Pechar"), question) != QMessageBox.Yes:
                event.ignore()
                return
            if active_job:
                with self._proc_lock:
                    self._closing = True
                    still_busy = bool(self.job)
                if still_busy:
                    self._cancel_job()
                    event.ignore()
                else:
                    event.accept()
                return
            self._closing = True
            event.accept()
            return
        if self.has_gpu():
            if pref_bool(self.prefs, "auto_down", False):
                event.ignore()
                self.exit_after_down = True
                self.run(["down", "--session", self.session])
                return
            if QMessageBox.question(self, self.t("Colab session", "Sesión de Colab"),
                    self.t("Close and keep the session active? It may consume units. Choose No to go back and release it.",
                           "¿Cerrar y mantener la sesión activa? Puede consumir unidades. Elige No para volver y liberarla.")) != QMessageBox.Yes:
                event.ignore()
                return
        # La reserva sin confirmar queda guardada: se comprueba al volver a abrir.
        self._cancel_reservation_check()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    cli.state_dir().mkdir(exist_ok=True, parents=True)
    models.token_provider = saved_hf_token
    lock = QLockFile(str(cli.state_dir() / "studio.lock"))
    if not lock.tryLock(0):
        QMessageBox.information(None, "Colab Bridge", "Ya hay un asistente abierto. / The assistant is already open.")
        return 0
    try:
        window = Studio(defer=True)
        window.show()
        app.processEvents()  # primer pintado del marcador ligero
        QTimer.singleShot(0, window.build_ui)
        return app.exec()
    finally:
        lock.unlock()


if __name__ == "__main__":
    sys.exit(main())
