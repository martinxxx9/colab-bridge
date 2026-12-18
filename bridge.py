"""Perfiles, textos de ayuda, descargas y actualizaciones de Colab Bridge."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

REPO = "martinxxx9/colab-bridge"
LANGUAGES = {"en": "English", "es": "Español", "gl": "Galego"}

CLIENTS = {
    "T3 Code": {
        "en": "Settings → Providers → enable/refresh OpenCode. Pick Colab, test 17 × 3.",
        "es": "Settings → Providers → activa/actualiza OpenCode. Elige Colab y prueba 17 × 3.",
        "gl": "Settings → Providers → activa/actualiza OpenCode. Escolle Colab e proba 17 × 3.",
    },
    "API compatible with OpenAI": {
        "en": "Use OpenAI Compatible with the URL, model and key from Session.",
        "es": "Usa OpenAI Compatible con URL, modelo y clave de Conexión.",
        "gl": "Usa OpenAI Compatible co URL, modelo e clave de Sesión.",
    },
    "OpenCode": {
        "en": "Run opencode in your project; /models → Colab.",
        "es": "Ejecuta opencode en tu proyecto; /models → Colab.",
        "gl": "Executa opencode no teu proxecto; /models → Colab.",
    },
    "Cline": {
        "en": "Cline settings → OpenAI Compatible → URL, key, model.",
        "es": "Ajustes de Cline → OpenAI Compatible → URL, clave, modelo.",
        "gl": "Axustes de Cline → OpenAI Compatible → URL, clave, modelo.",
    },
    "Continue": {
        "en": "Add an openai model: apiBase, apiKey, model.",
        "es": "Añade un modelo openai: apiBase, apiKey, model.",
        "gl": "Engade un modelo openai: apiBase, apiKey, model.",
    },
    "Open WebUI": {
        "en": "Admin → Settings → Connections → OpenAI with URL and key.",
        "es": "Admin → Settings → Connections → OpenAI con URL y clave.",
        "gl": "Admin → Settings → Connections → OpenAI con URL e clave.",
    },
    "Python": {
        "en": "Run runtime\\python.exe examples\\chat.py.",
        "es": "Ejecuta runtime\\python.exe examples\\chat.py.",
        "gl": "Executa runtime\\python.exe examples\\chat.py.",
    },
    "curl": {
        "en": "Run bash examples/chat.sh (port 18080).",
        "es": "Ejecuta bash examples/chat.sh (puerto 18080).",
        "gl": "Executa bash examples/chat.sh (porto 18080).",
    },
}


def client_text(client, lang="en"):
    texts = CLIENTS[client]
    return texts.get(lang, texts["en"])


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


def sync_catalog(path):
    with urlopen(f"https://raw.githubusercontent.com/{REPO}/main/catalog.json", timeout=12) as r:
        raw = r.read(256000)
    rows = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError("Catálogo no válido")
    for row in rows:
        name, repo, kind, q4, q6, kv, limit, *extra = row
        if not (isinstance(row, list) and isinstance(name, str) and 0 < len(name) <= 90 and
                isinstance(kind, str) and 0 < len(kind) <= 40 and
                re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+-GGUF", repo) and ".." not in repo and
                all(type(n) in (float, int) and 0 < n < 1024 for n in [q4] + ([] if q6 is None else [q6])) and
                type(kv) == type(limit) == int and 0 < kv <= 4096 and 4096 <= limit <= 1048576 and
                len(extra) <= 3):
            raise ValueError("Perfil no válido")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == raw:
        return len(rows)
    # Startup and manual refresh can overlap. Never share a staging file.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_bytes(raw)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return len(rows)


def latest(version):
    with urlopen(f"https://api.github.com/repos/{REPO}/releases/latest", timeout=12) as r:
        release = json.load(r)
    tag = release["tag_name"]
    if re.fullmatch(r"v\d+\.\d+\.\d+", tag) and tuple(map(int, tag[1:].split("."))) > tuple(map(int, version.split("."))):
        return release


def download(release):
    name = "Colab-Bridge-Windows-x64.zip"
    asset = next(a for a in release["assets"] if a["name"] == name)
    tag = release["tag_name"]
    url = f"https://github.com/{REPO}/releases/download/{tag}/{name}"
    if asset["browser_download_url"] != url or not asset.get("digest"):
        raise ValueError("Paquete sin verificación")
    digest = hashlib.sha256()
    with tempfile.TemporaryFile() as out:
        with urlopen(url, timeout=60) as response:
            while chunk := response.read(1048576):
                digest.update(chunk)
                out.write(chunk)
        if "sha256:" + digest.hexdigest() != asset["digest"]:
            raise ValueError("SHA-256 incorrecto")
        with ZipFile(out) as z:
            z.getinfo("Colab-Bridge/Colab-Bridge.exe")
            folder = Path(tempfile.mkdtemp(prefix="ColabBridge-", dir=Path.home()))
            try:
                z.extractall(folder)
            except Exception:
                shutil.rmtree(folder, ignore_errors=True)
                raise
    return folder / "Colab-Bridge"


def _version_from_install(folder):
    try:
        text = (folder / "colab_t3.py").read_text("utf-8-sig")
    except (OSError, UnicodeError):
        return ""
    match = re.search(r"^VERSION\s*=\s*['\"]([^'\"]+)['\"]", text, re.M)
    return match.group(1) if match else ""


def _valid_install(folder, version):
    return (folder / "Colab-Bridge.exe").is_file() and _version_from_install(folder) == version


def _ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def _version_folders(root):
    """Return managed semantic-version folders, excluding temporary staging."""
    if not root.is_dir():
        return []
    try:
        folders = list(root.iterdir())
    except OSError:
        return []
    return [folder for folder in folders
            if folder.is_dir() and not folder.is_symlink()
            and re.fullmatch(r"\d+\.\d+\.\d+", folder.name)]


def _previous_version(root, current):
    candidates = [folder.name for folder in _version_folders(root)
                  if folder.name != current
                  and _valid_install(folder / "Colab-Bridge", folder.name)]
    return max(candidates, key=lambda value: tuple(map(int, value.split("."))), default=None)


def _cleanup_old_installs(root, current, previous):
    """Keep the new version and one valid rollback; remove other managed versions."""
    keep = {current}
    if previous:
        keep.add(previous)
    for folder in _version_folders(root):
        if folder.name not in keep:
            shutil.rmtree(folder, ignore_errors=True)


def install(release, root=None):
    """Install a verified Windows release side-by-side and return its executable."""
    tag = release.get("tag_name", "")
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise ValueError("Release no válida")
    version = tag[1:]
    if root is None:
        local = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        root = local / "Programs" / "ColabBridge"
    else:
        root = Path(root)
    destination = root / version / "Colab-Bridge"
    executable = destination / "Colab-Bridge.exe"
    previous = _previous_version(root, version)
    if _valid_install(destination, version):
        _cleanup_old_installs(root, version, previous)
        return executable

    extracted = download(release)
    staging = None
    try:
        if not _valid_install(extracted, version):
            raise ValueError("Package version does not match release")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{version}-", dir=destination.parent))
        shutil.copytree(extracted, staging, dirs_exist_ok=True)
        if not _valid_install(staging, version):
            raise ValueError("Installed package failed verification")
        if destination.exists():
            # A previous interrupted copy is not a valid installation. Replace
            # it only after the verified staging copy is ready to be renamed.
            if _valid_install(destination, version):
                return executable
            if destination.is_dir():
                shutil.rmtree(destination)
            else:
                destination.unlink()
        staging.replace(destination)
        if not _valid_install(destination, version):
            shutil.rmtree(destination, ignore_errors=True)
            raise ValueError("Installed package failed verification")
        _cleanup_old_installs(root, version, previous)
        return executable
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        # download() creates this private staging directory; never remove a
        # caller-supplied or pre-existing installation during cleanup.
        if extracted.parent.name.startswith("ColabBridge-"):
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


def update_shortcuts(executable, links=None):
    """Point Colab Bridge shortcuts at a newly installed executable."""
    executable = Path(executable)
    if links is None:
        appdata = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
        start = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        desktop = _desktop_folder()
        links = [desktop / "Colab Bridge.lnk", desktop / "Colab-Bridge.lnk",
                 start / "Colab Bridge.lnk", start / "Colab-Bridge.lnk"]
    for link in links:
        link = Path(link)
        if not link.is_file():
            continue
        script = (
            f"$p={_ps_quote(link)}; if (Test-Path $p) {{ "
            "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($p); "
            "if ([System.IO.Path]::GetFileName($s.TargetPath) -ieq 'Colab-Bridge.exe') { "
            f"$s.TargetPath={_ps_quote(executable)}; "
            f"$s.WorkingDirectory={_ps_quote(executable.parent)}; $s.Save(); }} }}"
        )
        subprocess.run(["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden",
                        "-Command", script], check=True, capture_output=True, timeout=30)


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
