"""Perfiles, textos de ayuda, descargas y actualizaciones de Colab Bridge."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

import colab_t3 as cli
import models

REPO = "martinxxx9/colab-bridge"
# Hosts de GitHub usados por el actualizador y el catalogo. Las redirecciones
# solo se aceptan por https dentro de estos hosts.
GITHUB_ASSET_HOSTS = ("github.com", ".github.com", ".githubusercontent.com")
RAW_CATALOG_HOSTS = ("raw.githubusercontent.com",)
RELEASE_API_HOSTS = ("api.github.com",)


def _host_allowed(url, allowed):
    try:
        parts = urlsplit(str(url))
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


class _SafeRedirectHandler(HTTPRedirectHandler):
    max_redirections = 5

    def __init__(self, allowed):
        super().__init__()
        self.allowed = tuple(allowed)

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _host_allowed(newurl, self.allowed):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def urlopen(url, timeout=12, *, allowed_hosts=GITHUB_ASSET_HOSTS, deadline=None):
    """urlopen https con redirecciones limitadas a los hosts esperados.

    La cota (deadline o timeout) cubre conexion y lectura de cabeceras.
    """
    request = (url if isinstance(url, Request)
               else Request(str(url), headers={"User-Agent": "colab-bridge/updater"}))
    if not _host_allowed(request.full_url, allowed_hosts):
        raise ValueError("URL remota no permitida")
    opener = build_opener(_SafeRedirectHandler(allowed_hosts),
                          cli._BoundedHTTPHandler(), cli._BoundedHTTPSHandler())
    timeout_value = max(0.05, float(timeout))
    if deadline is None:
        deadline = time.monotonic() + timeout_value
    return cli._open_with_deadline(opener, request, deadline, timeout_value)
LANGUAGES = {"en": "English", "es": "Español", "gl": "Galego"}

# Limites de la actualizacion: un asset erroneo nunca debe llenar el disco ni
# agotar el tiempo antes de comprobar el SHA-256.
MAX_DOWNLOAD_BYTES = 2 * 1024 ** 3
MAX_DOWNLOAD_SECONDS = 600
MAX_ZIP_ENTRIES = 20000
MAX_UNCOMPRESSED_BYTES = 4 * 1024 ** 3
MAX_COMPRESSION_RATIO = 200
CATALOG_MAX_BYTES = 256000
RELEASE_MAX_BYTES = 256 * 1024
MANIFEST_NAME = "install-manifest.json"
LAST_SHORTCUT_ERROR = ""
# Primera version que debe traer manifiesto obligatorio; las anteriores se
# aceptan sin manifiesto al comprobar instalaciones ya existentes (rollback).
MANIFEST_REQUIRED_FROM = (1, 4, 10)
# Archivos imprescindibles para que una instalacion arranque y pueda repararse.
REQUIRED_INSTALL_FILES = (
    "Colab-Bridge.exe",
    "colab_t3.py",
    "win32_proc.py",
    "studio.py",
    "ui_theme.py",
    "ui_widgets.py",
    "models.py",
    "backends.py",
    "bridge.py",
    "galician.py",
    "catalog.json",
    "catalog_safetensors.json",
    "remote/agent.py",
    "examples/chat.py",
    "runtime/python.exe",
    "runtime/pythonw.exe",
)

# Archivos que no existian en versiones anteriores: exigirlos descartaria como
# rollback una instalacion antigua que esta completa.
FILES_ADDED_IN = {
    "ui_theme.py": (1, 6, 0),
    "ui_widgets.py": (1, 6, 0),
    "win32_proc.py": (1, 6, 0),
}

CLIENTS = {
    "T3 Code": {
        "en": "Settings → Providers → enable/refresh OpenCode. Pick Colab, test 17 × 3.",
        "es": "Settings → Providers → activa/actualiza OpenCode. Elige Colab y prueba 17 × 3.",
        "gl": "Settings → Providers → activa/actualiza OpenCode. Escolle Colab e proba 17 × 3.",
    },
    "API compatible with OpenAI": {
        "en": "Use OpenAI Compatible with the URL, model and key from Connection. The model's real context/output limits are shown in Connection.",
        "es": "Usa OpenAI Compatible con URL, modelo y clave de Conexión. El contexto y la salida reales del modelo se muestran en Conexión.",
        "gl": "Usa OpenAI Compatible co URL, modelo e clave de Conexión. O contexto e a saída reais do modelo amósanse en Conexión.",
    },
    "OpenCode": {
        "en": "Run opencode in your project; /models → Colab.",
        "es": "Ejecuta opencode en tu proyecto; /models → Colab.",
        "gl": "Executa opencode no teu proxecto; /models → Colab.",
    },
    "Cline": {
        "en": "Cline settings → OpenAI Compatible → URL, key, model. Set the context window and max output to the real values shown in Connection (do not keep Cline's 32k default); enable images only if the model has vision and tool use.",
        "es": "Ajustes de Cline → OpenAI Compatible → URL, clave, modelo. Fija la ventana de contexto y la salida máxima con los valores reales de Conexión (no dejes el valor por defecto de 32k de Cline); activa imágenes solo si el modelo tiene visión y uso de herramientas.",
        "gl": "Axustes de Cline → OpenAI Compatible → URL, clave, modelo. Fixa a ventá de contexto e a saída máxima cos valores reais de Conexión (non deixes o valor por defecto de 32k de Cline); activa imaxes só se o modelo ten visión e uso de ferramentas.",
    },
    "Continue": {
        "en": "Add an openai model: apiBase, apiKey, model. Also set contextLength and maxTokens from Connection instead of Continue's 128k default; declare image input only if the model supports vision.",
        "es": "Añade un modelo openai: apiBase, apiKey, model. Fija también contextLength y maxTokens según Conexión en vez del valor por defecto de 128k de Continue; declara imagen solo si el modelo tiene visión.",
        "gl": "Engade un modelo openai: apiBase, apiKey, model. Fixa tamén contextLength e maxTokens segundo Conexión en vez do valor por defecto de 128k de Continue; declara imaxe só se o modelo ten visión.",
    },
    "Open WebUI": {
        "en": "Admin → Settings → Connections → OpenAI with URL and key. If Open WebUI uses /v1/models from the engine, manually set context length and capabilities (vision/tools) from Connection; the engine list does not advertise them.",
        "es": "Admin → Settings → Connections → OpenAI con URL y clave. Si Open WebUI usa /v1/models del motor, ajusta manualmente el contexto y las capacidades (visión/herramientas) según Conexión; la lista del motor no las anuncia.",
        "gl": "Admin → Settings → Connections → OpenAI con URL e clave. Se Open WebUI usa /v1/models do motor, axusta manualmente o contexto e as capacidades (visión/ferramentas) segundo Conexión; a listaxe do motor non as anuncia.",
    },
    "Python": {
        "en": "Run runtime\\python.exe examples\\chat.py. Read context/output/vision from Connection.",
        "es": "Ejecuta runtime\\python.exe examples\\chat.py. Toma contexto/salida/visión de Conexión.",
        "gl": "Executa runtime\\python.exe examples\\chat.py. Toma contexto/saída/visión de Conexión.",
    },
    "curl": {
        "en": "Run bash examples/chat.sh (port 18080). Use the context/output and vision flags from Connection.",
        "es": "Ejecuta bash examples/chat.sh (puerto 18080). Usa el contexto/salida y la visión de Conexión.",
        "gl": "Executa bash examples/chat.sh (porto 18080). Usa o contexto/saída e a visión de Conexión.",
    },
}


def connection_details(state, lang="en"):
    """Contexto, salida y capacidades reales de la sesion para guias y UI."""
    state = state if isinstance(state, dict) else {}
    context = state.get("context") or state.get("context_requested") or 0
    output = state.get("output") or 0
    try:
        context, output = max(0, int(context)), max(0, int(output))
    except (TypeError, ValueError):
        context = output = 0
    vision = bool(state.get("vision_ok"))
    tools = bool(state.get("tools_ok"))
    if lang == "gl":
        label_ctx, label_out = "Contexto", "Saída máxima"
        label_vis, label_tools = "Visión", "Ferramentas"
        yes, no = "si", "non"
        sep = " · "
    elif lang == "es":
        label_ctx, label_out = "Contexto", "Salida máxima"
        label_vis, label_tools = "Visión", "Herramientas"
        yes, no = "sí", "no"
        sep = " · "
    else:
        label_ctx, label_out, label_vis, label_tools = "Context", "Max output", "Vision", "Tools"
        yes, no = "yes", "no"
        sep = " · "
    return {
        "context": context,
        "output": output,
        "vision": vision,
        "tools": tools,
        "text": sep.join((
            f"{label_ctx}: {context:,} tokens" if context else f"{label_ctx}: -",
            f"{label_out}: {output:,} tokens" if output else f"{label_out}: -",
            f"{label_vis}: {yes if vision else no}",
            f"{label_tools}: {yes if tools else no}",
        )),
    }


def client_text(client, lang="en"):
    texts = CLIENTS[client]
    return texts.get(lang, texts["en"])


def client_config_snippet(client, *, base_url, api_key, model, context=0, output=0, vision=False, tools=False):
    """Devuelve un fragmento listo para pegar para Cline, Continue u Open WebUI."""
    url = str(base_url or "").strip()
    key = str(api_key or "").strip()
    model_id = str(model or "").strip()
    try:
        ctx_val = max(0, int(context or 0))
    except (TypeError, ValueError):
        ctx_val = 0
    try:
        out_val = max(0, int(output or 0))
    except (TypeError, ValueError):
        out_val = 0
    has_vision = bool(vision)
    has_tools = bool(tools)
    if client == "Cline":
        return json.dumps({
            "apiProvider": "openai",
            "openAiBaseUrl": url,
            "openAiApiKey": key,
            "openAiModelId": model_id,
            "openAiModelInfo": {
                "maxTokens": out_val,
                "contextWindow": ctx_val,
                "supportsImages": has_vision,
                "supportsPromptCache": False,
            },
        }, indent=2, ensure_ascii=False)
    if client == "Continue":
        q = lambda val: json.dumps(str(val), ensure_ascii=False)
        name = model_id or "Colab Bridge"
        lines = [
            "models:",
            f"  - name: {q(name)}",
            "    provider: openai",
            f"    apiBase: {q(url)}",
            f"    apiKey: {q(key)}",
            f"    model: {q(model_id)}",
            f"    contextLength: {ctx_val}",
            "    defaultCompletionOptions:",
            f"      maxTokens: {out_val}",
        ]
        caps = []
        if has_vision:
            caps.append("image_input")
        if has_tools:
            caps.append("tool_use")
        if caps:
            lines.append("    capabilities:")
            for cap in caps:
                lines.append(f"      - {cap}")
        return "\n".join(lines)
    if client == "Open WebUI":
        return json.dumps({
            "OPENAI_API_BASE_URL": url,
            "OPENAI_API_KEY": key,
            "model": model_id,
            "recommended_limits": {
                "contextLength": ctx_val,
                "maxTokens": out_val,
                "vision": has_vision,
                "tools": has_tools,
            },
        }, indent=2, ensure_ascii=False)
    return ""


def client_steps(client, lang="en"):
    """Pasos de la guía para conectar un cliente concreto."""
    if lang == "gl":
        return [
            ("A túa conta", "Preme Conectar Google, autoriza no navegador, pega o código e preme Enviar."),
            ("A túa gráfica", "Escolle GPU e cliente; preme Buscar GPU. O consumo comeza ao asignar a VM. Podes esperar ou cancelar."),
            ("O teu modelo", "Escolle GGUF (llama.cpp) ou Safetensors (vLLM; NemoChonk esixe H100/H200); preme Instalar e conectar. Con Drive, autoriza o acceso."),
            ("Conectar " + client, client_text(client, "gl")),
            ("Comprobar e saír", "Proba o chat; ao rematar, preme Liberar GPU."),
        ]
    if lang == "es":
        return [
            ("Tu cuenta", "Pulsa Conectar Google, autoriza en el navegador, pega el código y pulsa Enviar."),
            ("Tu gráfica", "Elige la GPU y el cliente; pulsa Buscar GPU. El consumo empieza al asignar la VM. Puedes esperar o cancelar."),
            ("Tu modelo", "Elige GGUF (llama.cpp) o Safetensors (vLLM; NemoChonk exige H100/H200); pulsa Instalar y conectar. Con Drive, autoriza el acceso."),
            ("Conectar " + client, client_text(client, "es")),
            ("Comprobar y salir", "Prueba el chat; al terminar, pulsa Liberar GPU."),
        ]
    return [
        ("Your account", "Click Connect Google, authorize in the browser, paste the code and click Send."),
        ("Your GPU", "Pick a GPU and client; click Find GPU. Billing starts when the VM is assigned. Wait or cancel."),
        ("Your model", "Pick GGUF (llama.cpp) or Safetensors (vLLM; NemoChonk requires H100/H200); click Install & connect. With Drive, authorize access."),
        ("Connect " + client, client_text(client, "en")),
        ("Test and exit", "Try chat; when done, click Release GPU."),
    ]


def app_steps(lang="en"):
    if lang == "gl":
        return [
            ("Conectar Google", "En Colab Bridge preme Conectar Google, autoriza no navegador, pega o código e preme Enviar."),
            ("Escoller gráfica", "Escolle GPU e destino; preme Buscar GPU. Podes cancelar. O consumo comeza ao asignar a máquina."),
            ("Escoller modelo", "Activa Cabe na VRAM, revisa a ficha e preme Instalar e conectar. Drive é opcional para conservar modelos."),
            ("Probar a conexión", "Preme Probar chat ou escolle o cliente na guía."),
            ("Liberar a GPU", "Ao rematar, preme Liberar GPU. En Opcións podes activar a liberación ao pechar."),
            ("Personalizar a aplicación", "En Opcións cambia idioma, tema ou catálogo. Ver actividade amosa o rexistro."),
        ]
    if lang == "es":
        return [
            ("Conectar Google", "En Colab Bridge pulsa Conectar Google, autoriza en el navegador, pega el código y pulsa Enviar."),
            ("Elegir gráfica", "Elige una tarjeta de GPU y un destino; pulsa Buscar GPU. Puedes cancelar. El consumo empieza al asignar la máquina."),
            ("Elegir modelo", "Activa Cabe en VRAM, revisa la ficha y pulsa Instalar y conectar. Drive es opcional para conservar modelos."),
            ("Probar la conexión", "Pulsa Probar chat o elige tu cliente en la guía."),
            ("Liberar la GPU", "Al terminar, pulsa Liberar GPU. En Opciones puedes activar la liberación al cerrar."),
            ("Personalizar la app", "En Opciones cambia idioma, tema o catálogo. Ver actividad muestra el registro."),
        ]
    return [
        ("Connect Google", "In Colab Bridge, click Connect Google, authorize in the browser, paste the code and click Send."),
        ("Choose a GPU", "Pick a GPU and destination; click Find GPU. You can cancel. Billing starts when Colab assigns a VM."),
        ("Choose a model", "Enable Fits in VRAM, check details and click Install & connect. Drive is optional model cache."),
        ("Test the connection", "Click Test chat or pick your client in this guide."),
        ("Release the GPU", "When done, click Release GPU. Options can release on close."),
        ("Customize the app", "Options: language, theme, catalog. View activity opens the log."),
    ]


def guide(client, stage, lang="en"):
    steps = client_steps(client, lang)
    return "\n\n".join(("▶ " if i == stage else "") + str(i + 1) + ". " + title + "\n" + body
                       for i, (title, body) in enumerate(steps))


def app_guide(stage, lang="en"):
    steps = app_steps(lang)
    return "\n\n".join(("▶ " if i == stage else "") + str(i + 1) + ". " + title + "\n" + body
                       for i, (title, body) in enumerate(steps))


def usage(text, lang="en", *, compact=False):
    balance = re.search(r"balance:\s*(\d+(?:\.\d+)?)(?![\d.])", text, re.I)
    rate = re.search(r"usage rate:\s*(\d+(?:\.\d+)?)(?![\d.])", text, re.I)
    if not balance:
        return ""
    units = float(balance[1])
    cost = float(rate[1]) if rate else 0
    if compact:
        suffix = " unidades" if lang in ("es", "gl") else " units"
        result = f"{units:.2f}{suffix}"
        if rate:
            result += f"   ·   {cost:g}{suffix}/h"
            if not re.search(r"Active assignments:\s*1\b", text, re.I):
                result += " total"
        return result
    if lang in ("es", "gl"):
        return f"{units:.2f} unidades" + (f"   ·   {cost:g}/h   ·   ≈ {units/cost:.1f} h de saldo" if cost else "")
    return f"{units:.2f} units" + (f"   ·   {cost:g}/h   ·   ≈ {units/cost:.1f} h left" if cost else "")


_SHA256_RE = re.compile(r"[0-9a-f]{64}")
# Un solo validador compartido con models.py: valido al sincronizar == valido al cargar.
_valid_gguf_rows = models.valid_gguf_rows
_valid_safetensors_rows = models.valid_safetensors_rows


class CatalogSyncResult(int):
    """Numero de perfiles escritos; conserva los avisos de filas omitidas."""

    def __new__(cls, value, warnings=()):
        result = super().__new__(cls, value)
        result.warnings = tuple(warnings)
        return result


def _read_limited(url, limit=CATALOG_MAX_BYTES, allowed_hosts=RAW_CATALOG_HOSTS):
    with urlopen(url, timeout=12, allowed_hosts=allowed_hosts) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Catálogo demasiado grande")
    return raw


def _fsync_dir(path):
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _stage_bytes(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        try:
            if path.read_bytes() == raw:
                return None
        except OSError:
            pass
    # Startup and manual refresh can overlap. Never share a staging file.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return tmp


def _write_atomic_bytes(path, raw):
    tmp = None
    try:
        tmp = _stage_bytes(path, raw)
        if tmp is None:
            return False
        os.replace(tmp, path)
        tmp = None
        _fsync_dir(path.parent)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return True


def _write_catalog_pair(path, raw_gguf, st_path, raw_st):
    """Escribe ambos catalogos; si el segundo replace falla, restaura el primero."""
    staged = []
    old = {}
    replaced = []
    try:
        for target, raw in ((path, raw_gguf), (st_path, raw_st)):
            tmp = _stage_bytes(target, raw)
            if tmp is not None:
                staged.append((target, tmp))
                old[target] = target.read_bytes() if target.is_file() else None
        for target, tmp in staged:
            os.replace(tmp, target)
            replaced.append(target)
        for target, _tmp in staged:
            _fsync_dir(target.parent)
    except Exception:
        for target in replaced:
            previous = old.get(target)
            try:
                if previous is None:
                    target.unlink(missing_ok=True)
                else:
                    _write_atomic_bytes(target, previous)
            except OSError:
                pass
        for _target, tmp in staged:
            if _target not in replaced:
                tmp.unlink(missing_ok=True)
        raise
    finally:
        for _target, tmp in staged:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def sync_catalog(path):
    path = Path(path)
    base = f"https://raw.githubusercontent.com/{REPO}/main/"
    raw_gguf = _read_limited(base + "catalog.json")
    raw_st = _read_limited(base + "catalog_safetensors.json")
    try:
        rows = json.loads(raw_gguf.decode("utf-8-sig"))
        st_rows = json.loads(raw_st.decode("utf-8-sig"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError("Catálogo no válido") from exc
    good_rows, gguf_problems = models.filter_gguf_rows(rows)
    good_st_rows, st_problems = models.filter_safetensors_rows(st_rows)
    problems = tuple(gguf_problems + st_problems)
    for problem in problems:
        warnings.warn("catalogo: " + problem, RuntimeWarning, stacklevel=2)
    if not good_rows:
        detail = "; ".join(gguf_problems) or "sin filas"
        raise ValueError(f"Catálogo GGUF sin filas válidas: {detail}")
    if not good_st_rows:
        detail = "; ".join(st_problems) or "sin filas"
        raise ValueError(f"Catálogo Safetensors sin filas válidas: {detail}")
    # Si no se omitio ninguna fila se conservan los bytes originales; si se
    # salto una fila mala, se escribe solo lo valido (sin fallback mudo).
    if gguf_problems:
        raw_gguf = json.dumps(good_rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if st_problems:
        raw_st = json.dumps(good_st_rows, ensure_ascii=False, indent=1).encode("utf-8")
    _write_catalog_pair(path, raw_gguf, path.with_name("catalog_safetensors.json"), raw_st)
    return CatalogSyncResult(len(good_rows), problems)


def latest(version):
    with urlopen(f"https://api.github.com/repos/{REPO}/releases/latest", timeout=12,
                 allowed_hosts=RELEASE_API_HOSTS) as r:
        raw = r.read(RELEASE_MAX_BYTES + 1)
    if len(raw) > RELEASE_MAX_BYTES:
        raise ValueError("Respuesta de version demasiado grande")
    try:
        release = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("Respuesta de version no valida") from exc
    if not isinstance(release, dict) or not isinstance(release.get("tag_name"), str):
        raise ValueError("Respuesta de version no valida")
    tag = release["tag_name"]
    if re.fullmatch(r"v\d+\.\d+\.\d+", tag) and tuple(map(int, tag[1:].split("."))) > tuple(map(int, version.split("."))):
        return release


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1048576):
            digest.update(chunk)
    return digest.hexdigest()


def _free_bytes(path):
    try:
        return shutil.disk_usage(str(path)).free
    except OSError:
        return None


def _existing_parent(path):
    path = Path(path)
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _ensure_free(path, needed, message):
    free = _free_bytes(_existing_parent(path))
    if free is None:
        raise ValueError("No se pudo comprobar el espacio libre en disco")
    if free < needed:
        raise ValueError(message)


def _default_install_root():
    local = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    return local / "Programs" / "ColabBridge"


def _version_tuple(version):
    if isinstance(version, str) and re.fullmatch(r"\d+\.\d+\.\d+", version):
        return tuple(int(part) for part in version.split("."))
    return None


def _safe_relative_path(value):
    if not isinstance(value, str) or not 0 < len(value) <= 300:
        return False
    parts = value.replace("\\", "/").split("/")
    return (not value.startswith(("/", "\\")) and "\\" not in value
            and ".." not in parts and not re.match(r"[A-Za-z]:", value))


def _required_files(version=None):
    return tuple(name for name in REQUIRED_INSTALL_FILES
                 if version is None or version >= FILES_ADDED_IN.get(name, (0, 0, 0)))


def _verify_package(folder, require_manifest=False, version=None):
    """Comprueba archivos imprescindibles y el manifiesto SHA-256 si existe.

    require_manifest=True se usa para paquetes nuevos (descarga/staging);
    las instalaciones legacy anteriores a la primera version con manifiesto
    pueden aceptarse sin el al comprobar versiones ya presentes. `version`
    (tupla) limita los imprescindibles a los que ya traia esa version.
    """
    required = _required_files(version)
    folder = Path(folder)
    if not folder.is_dir():
        return False
    for relative in required:
        path = folder / relative
        try:
            if not path.is_file() or path.stat().st_size <= 0:
                return False
        except OSError:
            return False
    manifest = folder / MANIFEST_NAME
    if not manifest.exists():
        return not require_manifest
    try:
        data = json.loads(manifest.read_text("utf-8"))
    except (OSError, UnicodeError, ValueError):
        return False
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict) or not files:
        return False
    if not set(required) <= set(files):
        return False
    for relative, entry in files.items():
        if not _safe_relative_path(relative):
            return False
        if not isinstance(entry, dict):
            return False
        size, sha = entry.get("size"), entry.get("sha256")
        if type(size) is not int or size < 0 or not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            return False
        path = folder / relative
        try:
            if not path.is_file() or path.stat().st_size != size:
                return False
            if _sha256_file(path) != sha:
                return False
        except OSError:
            return False
    return True


def _verify_zip(archive):
    """Valida numero de entradas, tamano descomprimido y ratio de compresion."""
    infos = archive.infolist()
    if len(infos) > MAX_ZIP_ENTRIES:
        raise ValueError("Paquete con demasiadas entradas")
    total = compressed = 0
    for info in infos:
        name = info.filename
        parts = name.replace("\\", "/").split("/")
        if (not name or name.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", name)
                or ".." in parts or (info.external_attr >> 16) & 0o170000 == 0o120000):
            raise ValueError("Ruta no válida en el paquete")
        if info.is_dir():
            continue
        if info.file_size < 0 or info.compress_size < 0:
            raise ValueError("Paquete no válido")
        total += info.file_size
        compressed += max(1, info.compress_size)
    if total > MAX_UNCOMPRESSED_BYTES:
        raise ValueError("Paquete demasiado grande al descomprimir")
    if total and total / compressed > MAX_COMPRESSION_RATIO:
        raise ValueError("Ratio de compresión no válido")
    return total


def download(release, root=None):
    name = "Colab-Bridge-Windows-x64.zip"
    asset = next((a for a in release.get("assets", []) if a.get("name") == name), None)
    if asset is None:
        raise ValueError("Paquete no encontrado")
    tag = release.get("tag_name", "")
    url = f"https://github.com/{REPO}/releases/download/{tag}/{name}"
    digest_value = asset.get("digest")
    if (not re.fullmatch(r"v\d+\.\d+\.\d+", tag) or asset.get("browser_download_url") != url
            or not isinstance(digest_value, str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest_value)):
        raise ValueError("Paquete sin verificación")
    size = asset.get("size")
    if type(size) is not int or not 0 < size <= MAX_DOWNLOAD_BYTES:
        raise ValueError("Tamaño de paquete no válido")
    home = Path.home()
    temp_dir = Path(tempfile.gettempdir())
    install_root = _default_install_root() if root is None else Path(root)
    _ensure_free(temp_dir, size + 16 * 1024 ** 2,
                 "Poco espacio temporal para descargar la actualización")
    _ensure_free(home, size * 3 + 64 * 1024 ** 2,
                 "Poco espacio en disco para extraer la actualización")
    _ensure_free(install_root, size * 3 + 64 * 1024 ** 2,
                 "Poco espacio en el destino de instalación para la actualización")
    digest = hashlib.sha256()
    deadline = time.monotonic() + MAX_DOWNLOAD_SECONDS
    total = 0
    with tempfile.TemporaryFile() as out:
        with urlopen(url, timeout=60, allowed_hosts=GITHUB_ASSET_HOSTS,
                     deadline=deadline) as response:
            headers = getattr(response, "headers", None)
            length = headers.get("Content-Length") if headers is not None else None
            if length not in (None, ""):
                try:
                    declared = int(length)
                except (TypeError, ValueError):
                    raise ValueError("Tamaño de paquete no válido")
                if declared != size:
                    raise ValueError("Tamaño de paquete no válido")
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError("Descarga de actualización agotada")
                try:
                    response.fp.raw._sock.settimeout(max(0.001, remaining))
                except Exception:
                    pass
                chunk = response.read(1048576)
                if not chunk:
                    break
                total += len(chunk)
                if total > size:
                    raise ValueError("Paquete demasiado grande")
                digest.update(chunk)
                out.write(chunk)
        if total != size or "sha256:" + digest.hexdigest() != digest_value:
            raise ValueError("SHA-256 incorrecto")
        try:
            with ZipFile(out) as z:
                total_size = _verify_zip(z)
                z.getinfo("Colab-Bridge/Colab-Bridge.exe")
                _ensure_free(home, total_size + 32 * 1024 ** 2,
                             "Poco espacio en disco para extraer la actualización")
                _ensure_free(install_root, total_size + 32 * 1024 ** 2,
                             "Poco espacio en el destino de instalación para la actualización")
                folder = Path(tempfile.mkdtemp(prefix="ColabBridge-", dir=home))
                try:
                    _mark_staging(folder)
                    z.extractall(folder)
                    if not _verify_package(folder / "Colab-Bridge", require_manifest=True):
                        raise ValueError("Paquete incompleto o dañado")
                except Exception:
                    shutil.rmtree(folder, ignore_errors=True)
                    raise
        except KeyError as exc:
            raise ValueError("Paquete incompleto") from exc
    return folder / "Colab-Bridge"


def _version_from_install(folder):
    try:
        text = (folder / "colab_t3.py").read_text("utf-8-sig")
    except (OSError, UnicodeError):
        return ""
    match = re.search(r"^VERSION\s*=\s*['\"]([^'\"]+)['\"]", text, re.M)
    return match.group(1) if match else ""


def _valid_install(folder, version, require_manifest=None):
    parsed = _version_tuple(version)
    if parsed is None or _version_from_install(folder) != version:
        return False
    if require_manifest is None:
        # Tolerancia legacy solo para versiones anteriores a la primera con manifiesto.
        require_manifest = parsed >= MANIFEST_REQUIRED_FROM
    return _verify_package(folder, require_manifest=require_manifest, version=parsed)


def _ps_quote(value):
    # PowerShell tambien cierra la cadena con comillas tipograficas.
    return "'" + re.sub("(['\u2018\u2019\u201a\u201b])", r"\1\1", str(value)) + "'"


def _version_folders(root):
    """Return managed semantic-version folders, excluding temporary staging."""
    try:
        if not root.is_dir():
            return []
        folders = list(root.iterdir())
    except OSError:
        return []
    result = []
    for folder in folders:
        try:
            if (folder.is_dir() and not folder.is_symlink()
                    and re.fullmatch(r"\d+\.\d+\.\d+", folder.name)):
                result.append(folder)
        except OSError:
            continue
    return result


def _running_install_version(root):
    """Version de la instalacion en ejecucion (si el proceso vive bajo root)."""
    try:
        base = Path(root).resolve()
    except OSError:
        return None
    for candidate in (Path(sys.executable), Path(sys.argv[0]) if sys.argv else None):
        if candidate is None:
            continue
        try:
            relative = candidate.resolve().relative_to(base)
        except (OSError, ValueError):
            continue
        if len(relative.parts) >= 2 and re.fullmatch(r"\d+\.\d+\.\d+", relative.parts[0]):
            return relative.parts[0]
    return None


DOWNLOAD_STAGING_MAX_AGE = 24 * 3600
INSTALL_LOCK_TIMEOUT = 300.0
STAGING_MARKER = ".colab-bridge-staging"
STAGING_MARKER_VALUE = "colab-bridge-staging-v1"


def _mark_staging(folder):
    folder = Path(folder)
    (folder / STAGING_MARKER).write_text(STAGING_MARKER_VALUE + "\n", encoding="ascii")


def _is_marked_staging(folder):
    """Solo es nuestro el staging que lleva el marcador esperado."""
    folder = Path(folder)
    try:
        if not folder.is_dir() or folder.is_symlink():
            return False
        marker = folder / STAGING_MARKER
        if not marker.is_file() or marker.is_symlink():
            return False
        with marker.open("r", encoding="ascii", errors="ignore") as stream:
            return stream.read(128).strip() == STAGING_MARKER_VALUE
    except OSError:
        return False


def _cleanup_staging(root):
    """Elimina staging propio marcado (.<version>-*) de instalaciones interrumpidas."""
    if not root.is_dir():
        return
    for version_dir in _version_folders(root):
        pattern = re.compile(r"\." + re.escape(version_dir.name) + r"-.+")
        try:
            entries = list(version_dir.iterdir())
        except OSError:
            continue
        for entry in entries:
            if (pattern.fullmatch(entry.name) and _is_marked_staging(entry)):
                shutil.rmtree(entry, ignore_errors=True)


def _cleanup_download_staging(max_age=DOWNLOAD_STAGING_MAX_AGE):
    """Elimina extracciones propias marcadas y antiguas (nunca carpetas del usuario)."""
    home = Path.home()
    now = time.time()
    try:
        entries = list(home.iterdir())
    except OSError:
        return
    for entry in entries:
        if (not entry.name.startswith("ColabBridge-")
                or not _is_marked_staging(entry)):
            continue
        try:
            if now - entry.stat().st_mtime > max_age:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def _previous_version(root, current):
    candidates = [folder.name for folder in _version_folders(root)
                  if folder.name != current
                  and _valid_install(folder / "Colab-Bridge", folder.name)]
    return max(candidates, key=lambda value: tuple(map(int, value.split("."))), default=None)


def _recognizable_install_dir(install, version=None):
    """True solo si la carpeta es una instalacion reconocible de Colab Bridge."""
    install = Path(install)
    try:
        if not install.is_dir() or install.is_symlink():
            return False
        if not (install / "Colab-Bridge.exe").is_file():
            return False
        found = _version_from_install(install)
        if not found or (version is not None and found != version):
            return False
        return (install / "studio.py").is_file()
    except OSError:
        return False


def _recognizable_install(folder):
    """True solo si la version contiene una instalacion reconocible de Colab Bridge."""
    return _recognizable_install_dir(Path(folder) / "Colab-Bridge")


def _cleanup_old_installs(root, current, previous):
    """Keep the new version, one valid rollback and the running version.

    Solo elimina versiones con una instalacion reconocible; si el usuario
    guardo archivos propios dentro de una version, se conservan.
    """
    keep = {current}
    if previous:
        keep.add(previous)
    running = _running_install_version(root)
    if running:
        keep.add(running)
    for folder in _version_folders(root):
        if folder.name in keep or not _recognizable_install(folder):
            continue
        shutil.rmtree(folder / "Colab-Bridge", ignore_errors=True)
        try:
            folder.rmdir()
        except OSError:
            pass


def install(release, root=None):
    """Install a verified Windows release side-by-side and return its executable."""
    tag = release.get("tag_name", "")
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise ValueError("Release no válida")
    if root is None:
        root = _default_install_root()
    else:
        root = Path(root)
    # El mutex cubre limpieza, descarga y staging: dos instalaciones no pueden
    # borrarse el staging ni pisar la misma version a la vez.
    with cli.file_lock(root / ".install.lock", timeout=INSTALL_LOCK_TIMEOUT):
        return _install_locked(release, root)


def _install_locked(release, root):
    version = release["tag_name"][1:]
    _cleanup_staging(root)
    _cleanup_download_staging()
    destination = root / version / "Colab-Bridge"
    executable = destination / "Colab-Bridge.exe"
    previous = _previous_version(root, version)
    if _valid_install(destination, version):
        _cleanup_old_installs(root, version, previous)
        return executable

    extracted = download(release, root=root)
    staging = None
    try:
        if not _valid_install(extracted, version, require_manifest=True):
            raise ValueError("Package version does not match release")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{version}-", dir=destination.parent))
        _mark_staging(staging)
        shutil.copytree(extracted, staging, dirs_exist_ok=True)
        if not _valid_install(staging, version, require_manifest=True):
            raise ValueError("Installed package failed verification")
        if destination.exists() or destination.is_symlink():
            # A previous interrupted copy is not a valid installation. Replace
            # it only after the verified staging copy is ready to be renamed,
            # and only if it is ours (marked staging or recognizable install).
            if _valid_install(destination, version):
                return executable
            recognized = (destination.is_dir() and not destination.is_symlink()
                          and (_is_marked_staging(destination)
                               or _recognizable_install_dir(destination, version)))
            if not recognized:
                raise ValueError(
                    f"La carpeta de destino {destination} ya existe y no se reconoce "
                    "como una instalacion de Colab Bridge; no se borra. Revisala o "
                    "muevela manualmente antes de instalar.")
            shutil.rmtree(destination)
        staging.replace(destination)
        (destination / STAGING_MARKER).unlink(missing_ok=True)
        if not _valid_install(destination, version, require_manifest=True):
            shutil.rmtree(destination, ignore_errors=True)
            raise ValueError("Installed package failed verification")
        _cleanup_old_installs(root, version, previous)
        return executable
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        # download() creates this private marked staging directory; never remove
        # a caller-supplied or pre-existing installation during cleanup.
        if _is_marked_staging(extracted.parent):
            shutil.rmtree(extracted.parent, ignore_errors=True)


def _known_desktop_folder():
    """Return SHGetKnownFolderPath(FOLDERID_Desktop), if available."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        import uuid
        from ctypes import wintypes

        class GUID(ctypes.Structure):
            _fields_ = [("Data", ctypes.c_ubyte * 16)]

        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        ole32 = ctypes.WinDLL("ole32", use_last_error=True)
        shell32.SHGetKnownFolderPath.argtypes = [
            ctypes.POINTER(GUID), wintypes.DWORD, wintypes.HANDLE,
            ctypes.POINTER(ctypes.c_wchar_p)]
        shell32.SHGetKnownFolderPath.restype = ctypes.c_long
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        ole32.CoTaskMemFree.restype = None
        guid = GUID.from_buffer_copy(
            uuid.UUID("B4BFCC3A-DB2C-424C-B029-7FE99A87C641").bytes_le)
        path = ctypes.c_wchar_p()
        try:
            result = shell32.SHGetKnownFolderPath(
                ctypes.byref(guid), 0, None, ctypes.byref(path))
            if result == 0 and path.value:
                return Path(path.value)
        finally:
            if path.value:
                ole32.CoTaskMemFree(ctypes.cast(path, ctypes.c_void_p))
    except (ImportError, AttributeError, OSError):
        pass
    return None


def _desktop_folder():
    """Resolve the real Desktop folder, including OneDrive redirection."""
    known = _known_desktop_folder()
    if known is not None:
        return known
    candidates = []
    if os.name == "nt":
        try:
            import winreg
        except ImportError:
            winreg = None
        if winreg is not None:
            base = r"Software\Microsoft\Windows\CurrentVersion\Explorer"
            for key_name in ("Shell Folders", "User Shell Folders"):
                try:
                    with winreg.OpenKey(
                            winreg.HKEY_CURRENT_USER, base + "\\" + key_name) as key:
                        value, _ = winreg.QueryValueEx(key, "Desktop")
                    if value:
                        candidates.append(Path(os.path.expandvars(value)))
                except OSError:
                    continue
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    if candidates:
        return candidates[0]
    return Path.home() / "Desktop"


def _shortcut_candidates(desktop, start):
    """Busca accesos .lnk por carpeta; el filtro por destino va en PowerShell."""
    found = []
    for base in (desktop, start):
        try:
            if Path(base).is_dir():
                found.extend(sorted(Path(base).rglob("*.lnk")))
        except OSError:
            continue
    return found


def update_shortcuts(executable, links=None, root=None):
    """Point managed Colab Bridge shortcuts (any name) at a newly installed executable.

    Solo actualiza accesos cuyo destino sea un Colab-Bridge.exe dentro de la
    raiz gestionada (no copias portables ajenas). La lista de accesos viaja
    por archivo temporal para no superar el limite de linea de comandos.
    Devuelve cuantos accesos se actualizaron realmente.
    """
    global LAST_SHORTCUT_ERROR
    LAST_SHORTCUT_ERROR = ""
    executable = Path(executable)
    if links is None:
        appdata = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
        start = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        desktop = _desktop_folder()
        links = _shortcut_candidates(desktop, start)
    existing = []
    for link in links:
        # Path.is_file lanza PermissionError si no se pueden leer los atributos.
        if os.path.isfile(link):
            existing.append(Path(link))
    if not existing:
        return 0
    if root is None:
        if (executable.parent.name == "Colab-Bridge"
                and re.fullmatch(r"\d+\.\d+\.\d+", executable.parent.parent.name)):
            root = executable.parent.parent.parent
        else:
            root = executable.parent
    root = Path(root)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json",
                                         delete=False) as handle:
            tmp_path = Path(handle.name)
            json.dump([str(link) for link in existing], handle, ensure_ascii=False)
        script = (
            # Sin @(...): en PowerShell 5.1 ConvertFrom-Json emite la lista como un
            # solo objeto y el bucle recibiria todas las rutas juntas.
            f"$links=Get-Content -LiteralPath {_ps_quote(tmp_path)} -Raw -Encoding UTF8 | ConvertFrom-Json; "
            "$shell=New-Object -ComObject WScript.Shell; "
            f"$root=([System.IO.Path]::GetFullPath({_ps_quote(root)})).TrimEnd('\\') + '\\'; "
            "$updated=0; "
            "foreach ($p in $links) { try { if (Test-Path -LiteralPath $p) { "
            "$s=$shell.CreateShortcut($p); "
            "if ($s.TargetPath -and ([System.IO.Path]::GetFileName($s.TargetPath) -ieq 'Colab-Bridge.exe')) { "
            "$target=[System.IO.Path]::GetFullPath($s.TargetPath); "
            "if ($target.StartsWith($root,[System.StringComparison]::OrdinalIgnoreCase)) { "
            f"$s.TargetPath={_ps_quote(executable)}; "
            f"$s.WorkingDirectory={_ps_quote(executable.parent)}; $s.Save(); $updated++ }} }} }} }} "
            # Un acceso ilegible no debe impedir que se actualicen los demas.
            "catch { [Console]::Error.WriteLine($_.Exception.Message) } }; "
            "Write-Output $updated"
        )
        result = subprocess.run(["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden",
                                 "-Command", script], check=True, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=30)
        try:
            return int(str(result.stdout).strip().splitlines()[-1])
        except (ValueError, IndexError, AttributeError):
            return 0
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        LAST_SHORTCUT_ERROR = str(exc)
        print("[!] No se pudieron actualizar los accesos directos: " + str(exc),
              file=sys.stderr)
        return 0
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def install_and_activate(release):
    executable = install(release)
    update_shortcuts(executable)
    return executable


def restart_script(executable, pid):
    """Wait for the current Python process to exit before starting the new one."""
    executable = Path(executable)
    return (
        f"try {{ Wait-Process -Id {int(pid)} -ErrorAction Stop }} catch {{ }}; "
        f"Start-Process -FilePath {_ps_quote(executable)} "
        f"-WorkingDirectory {_ps_quote(executable.parent)}"
    )
