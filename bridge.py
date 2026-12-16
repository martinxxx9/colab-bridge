"""Perfiles, textos de ayuda, descargas y actualizaciones de Colab Bridge."""
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

REPO = "martinxxx9/colab-bridge"
LANGUAGES = {"en": "English", "es": "Español"}

CLIENTS = {
    "T3 Code": {
        "en": "Install OpenCode and T3 Code. In T3 Code open Settings → Providers. Enable OpenCode if needed and click Refresh provider status. In the model picker search for “Colab”. Open a chat and ask it to calculate 17 × 3.",
        "es": "Instala OpenCode y T3 Code. En T3 Code entra en Settings → Providers. Activa OpenCode si hace falta y pulsa Refresh provider status. En el selector de modelo busca «Colab». Abre un chat y pídele que calcule 17 × 3.",
    },
    "API compatible with OpenAI": {
        "en": "Open your local client and choose OpenAI Compatible. Copy the URL, model and key from the Session screen. Send a test message. This session's key is used.",
        "es": "Abre tu cliente local. Elige OpenAI Compatible. Copia URL, modelo y clave desde Conexión. Envía un mensaje de prueba. Se usa la clave de esta sesión.",
    },
    "OpenCode": {
        "en": "Open a terminal in your project and run opencode. Type /models and choose the Colab model. Ask how much 17 × 3 is. You can also copy the test command from the Session screen or let Colab Bridge open OpenCode for you.",
        "es": "Abre una terminal en tu proyecto. Ejecuta opencode. Escribe /models y elige el modelo de Colab. Pregunta cuánto es 17 × 3. También puedes copiar el comando de inicio desde aquí.",
    },
    "Cline": {
        "en": "Open Cline in VS Code and go to its settings. Select OpenAI Compatible. Paste the base URL, the key and the model identifier. Save and try a file-reading task.",
        "es": "Abre Cline en VS Code y entra en sus ajustes. Selecciona OpenAI Compatible. Pega la URL base, la clave y el identificador de modelo. Guarda y prueba una tarea de lectura.",
    },
    "Continue": {
        "en": "Open Continue in VS Code. In the local configuration add a model with the openai provider. Put the URL in apiBase, the key in apiKey and the identifier in model. Save, select the model and test the chat.",
        "es": "Abre Continue en VS Code. En la configuración local añade un modelo con proveedor openai. Usa la URL en apiBase, la clave en apiKey y el identificador en model. Guarda, selecciona el modelo y prueba el chat.",
    },
    "Open WebUI": {
        "en": "In a local installation with access to this same localhost, open Admin Panel → Settings → Connections. Add an OpenAI connection, paste the URL and key and select the model. If you use Docker, localhost belongs to the container. Keep the tunnel private.",
        "es": "En una instalación local con acceso a este mismo localhost, abre Admin Panel → Settings → Connections. Añade una conexión OpenAI, pega URL y clave y selecciona el modelo. Si usas Docker, localhost pertenece al contenedor. Mantén el túnel privado.",
    },
    "Python": {
        "en": "From the program folder run runtime\\python.exe examples\\chat.py on Windows or python3 examples/chat.py on Linux and macOS. Enter the URL, model and key when prompted.",
        "es": "Desde la carpeta del programa ejecuta runtime\\python.exe examples\\chat.py en Windows o python3 examples\\chat.py en Linux y macOS. Introduce URL, modelo y clave cuando se soliciten.",
    },
    "curl": {
        "en": "Open Bash in the application folder. Run bash examples/chat.sh and enter the model and key. The example uses port 18080.",
        "es": "Abre Bash en la carpeta de la aplicación. Ejecuta bash examples/chat.sh e introduce modelo y clave. El ejemplo usa el puerto 18080.",
    },
}


def client_text(client, lang="en"):
    texts = CLIENTS[client]
    return texts["es"] if lang == "es" else texts["en"]


def client_steps(client, lang="en"):
    """Pasos de la guía para conectar un cliente concreto."""
    if lang == "es":
        return [
            ("Tu cuenta", "Pulsa Conectar Google. Si aparece Abrir Google, autoriza tu cuenta en el navegador, pega el código aquí y pulsa Enviar. Nunca compartas el código."),
            ("Tu gráfica", "Elige la GPU y el cliente. Pulsa Buscar GPU. El programa espera y mide la memoria. El consumo empieza al asignarse la VM. Si Colab indica falta de capacidad, puedes esperar o cancelar con el botón rojo."),
            ("Tu modelo", "Selecciona un perfil y pulsa Instalar y conectar. La selección automática omite este paso. Si activaste Drive, autoriza el acceso en el navegador y pulsa Enviar. Si falla, vuelve a Gráficas y desmarca Drive para usar la misma VM sin caché."),
            ("Conectar " + client, client_text(client, "es")),
            ("Comprobar y salir", "Prueba el chat integrado. Si funciona aquí y falla en el cliente, revisa el modelo, la URL y la clave actual. Al terminar pulsa Liberar GPU y espera la confirmación. Si falla, revisa las sesiones en Colab."),
        ]
    return [
        ("Your account", "Click Connect Google. If Open Google appears, authorize your account in the browser, paste the code here and click Send. Never share the code."),
        ("Your GPU", "Choose the GPU and the connection. Click Find GPU. The program waits and measures memory. Billing starts when the VM is assigned. If Colab reports no capacity you can wait, or cancel with the red button."),
        ("Your model", "Select a profile and click Install & connect. Automatic selection skips this step. If you enabled Drive, authorize access in the browser and click Send. If it fails, go back to GPUs and uncheck Drive to reuse the same VM without cache."),
        ("Connect " + client, client_text(client, "en")),
        ("Test and exit", "Try the built-in chat. If it works here but fails in your client, check the model, URL and current key. When you finish click Release GPU and wait for confirmation. If it fails, check the sessions in Colab."),
    ]


def app_steps(lang="en"):
    """Guía de la propia aplicación Colab Bridge."""
    if lang == "es":
        return [
            ("Abrir y conectar Google", "Colab Bridge se abre en reposo: no reserva ni gasta unidades hasta que pulsas Buscar GPU. La primera vez pulsa Conectar Google, autoriza tu cuenta en el navegador, pega el código en la casilla y pulsa Enviar. Si aparece Abrir Google, ábrelo para obtener el código."),
            ("Paso 1 · Elegir gráfica", "Elige una tarjeta de GPU. La primera opción pide A100, H100 y G4 en ese orden. Ajusta la espera máxima, la RAM ampliada, la conexión de destino y la caché opcional de Drive. Pulsa Buscar GPU. Mientras busca puedes parar con el botón rojo Cancelar búsqueda. El consumo empieza en cuanto Colab asigna una VM."),
            ("Paso 2 · Elegir modelo", "La app lee la VRAM real con nvidia-smi. Elige cuantización, contexto y un modelo que quepa; los que no caben aparecen desactivados. Pulsa Instalar y conectar. Se instalan llama.cpp y el modelo y se abre el túnel SSH privado automáticamente. Si activaste Drive, autoriza el acceso en el navegador y pulsa Enviar."),
            ("Paso 3 · Usar la conexión", "Abre T3 Code, OpenCode o el cliente que hayas elegido y sigue su guía. En Guía paso a paso tienes las instrucciones de cada conexión en cualquier momento. También puedes probar el modelo con el botón Probar chat de la pantalla Tu sesión."),
            ("Vigilar y liberar", "En la pantalla Tu sesión consulta velocidad, VRAM, temperatura, saldo y tiempo. Pulsa Liberar GPU para detener la VM de Colab y dejar de consumir; el botón solo está activo cuando hay una VM en uso. En Opciones puedes activar Liberar GPU al cerrar para hacerlo automáticamente al cerrar la ventana."),
            ("Opciones e idioma", "El botón Opciones reúne diagnóstico, registros, catálogo, actualizaciones, el tema oscuro o claro y el idioma English o Español. Con Ver actividad puedes mostrar u ocultar la consola de registro del CLI en cualquier momento; el botón Copiar de la consola copia su contenido."),
        ]
    return [
        ("Open and sign in", "Colab Bridge opens idle: it does not reserve a VM or spend units until you click Find GPU. The first time, click Connect Google, authorize your account in the browser, paste the code into the box and click Send. If Open Google appears, open it to get the code."),
        ("Step 1 · Choose a GPU", "Pick a GPU card. The first option asks for A100, H100 and G4 in that order. Adjust the maximum wait, extended RAM, destination connection and optional Drive cache. Click Find GPU. While it searches you can stop it with the red Cancel search button. Billing starts as soon as Colab assigns a VM."),
        ("Step 2 · Choose a model", "The app reads the real VRAM with nvidia-smi. Choose quantization, context size and a model that fits; models that do not fit are disabled. Click Install & connect. llama.cpp and the model are installed and the private SSH tunnel is opened automatically. If you enabled Drive, authorize access in the browser and click Send."),
        ("Step 3 · Use the connection", "Open T3 Code, OpenCode or the client you selected and follow its guide. The Step-by-step guide always has the instructions for every connection. You can also test the model with the Test chat button on the Session screen."),
        ("Monitor and release", "On the Session screen check speed, VRAM, temperature, balance and time. Click Release GPU to stop the Colab VM and stop billing; the button is only active while a VM is in use. In Options you can enable Release GPU on close to do it automatically when you close the window."),
        ("Options and language", "The Options button holds diagnostics, logs, catalog updates, app updates, the dark or light theme and the English or Español language. View activity shows or hides the CLI log console at any time; the Copy button in the console copies its contents."),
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
        suffix = " unidades" if lang == "es" else " units"
        result = f"{units:.2f}{suffix}"
        if rate:
            result += f"   ·   {cost:g}{suffix}/h"
            if not re.search(r"Active assignments:\s*1\b", text, re.I):
                result += " total"
        return result
    if lang == "es":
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
                kind in ("General", "Razonamiento", "Programación") and
                re.fullmatch(r"[\w-][\w.-]*/[\w][\w.-]*-GGUF", repo) and ".." not in repo and
                all(type(n) in (float, int) and 0 < n < 1024 for n in [q4] + ([] if q6 is None else [q6])) and
                type(kv) == type(limit) == int and 0 < kv <= 4096 and 4096 <= limit <= 131072 and
                len(extra) <= 1 and all(re.fullmatch(r"[\w.-]+\.gguf", f) for f in extra)):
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
