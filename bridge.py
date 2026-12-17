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
LANGUAGES = {"en": "English", "es": "Español", "gl": "Galego"}

CLIENTS = {
    "T3 Code": {
        "en": "Install OpenCode and T3 Code. In T3 Code open Settings → Providers. Enable OpenCode if needed and click Refresh provider status. In the model picker search for “Colab”. Open a chat and ask it to calculate 17 × 3.",
        "es": "Instala OpenCode y T3 Code. En T3 Code entra en Settings → Providers. Activa OpenCode si hace falta y pulsa Refresh provider status. En el selector de modelo busca «Colab». Abre un chat y pídele que calcule 17 × 3.",
        "gl": 'Instala OpenCode e T3 Code. En Settings → Providers activa OpenCode e preme Refresh provider status. Busca «Colab» no selector de modelos e pregunta canto é 17 × 3.',
        "gl": 'Instala OpenCode e T3 Code. En Settings → Providers activa OpenCode e preme Refresh provider status. Busca «Colab» no selector de modelos e pregunta canto é 17 × 3.',
    },
    "API compatible with OpenAI": {
        "en": "Open your local client and choose OpenAI Compatible. Copy the URL, model and key from the Session screen. Send a test message. This session's key is used.",
        "es": "Abre tu cliente local. Elige OpenAI Compatible. Copia URL, modelo y clave desde Conexión. Envía un mensaje de prueba. Se usa la clave de esta sesión.",
        "gl": 'Escolle OpenAI Compatible no cliente local. Copia o URL, o modelo e a clave da sesión e envía unha mensaxe de proba.',
    },
    "OpenCode": {
        "en": "Open a terminal in your project and run opencode. Type /models and choose the Colab model. Ask how much 17 × 3 is. You can also copy the test command from the Session screen or let Colab Bridge open OpenCode for you.",
        "es": "Abre una terminal en tu proyecto. Ejecuta opencode. Escribe /models y elige el modelo de Colab. Pregunta cuánto es 17 × 3. También puedes copiar el comando de inicio desde aquí.",
        "gl": 'Abre un terminal no teu proxecto e executa opencode. Escribe /models, escolle o modelo de Colab e pregunta canto é 17 × 3.',
    },
    "Cline": {
        "en": "Open Cline in VS Code and go to its settings. Select OpenAI Compatible. Paste the base URL, the key and the model identifier. Save and try a file-reading task.",
        "es": "Abre Cline en VS Code y entra en sus ajustes. Selecciona OpenAI Compatible. Pega la URL base, la clave y el identificador de modelo. Guarda y prueba una tarea de lectura.",
        "gl": 'Abre os axustes de Cline en VS Code. Escolle OpenAI Compatible, pega o URL base, a clave e o identificador do modelo. Garda e proba a ler un ficheiro.',
    },
    "Continue": {
        "en": "Open Continue in VS Code. In the local configuration add a model with the openai provider. Put the URL in apiBase, the key in apiKey and the identifier in model. Save, select the model and test the chat.",
        "es": "Abre Continue en VS Code. En la configuración local añade un modelo con proveedor openai. Usa la URL en apiBase, la clave en apiKey y el identificador en model. Guarda, selecciona el modelo y prueba el chat.",
        "gl": 'En Continue, engade un modelo co provedor openai na configuración local. Introduce o URL en apiBase, a clave en apiKey e o identificador en model. Garda e proba o chat.',
    },
    "Open WebUI": {
        "en": "In a local installation with access to this same localhost, open Admin Panel → Settings → Connections. Add an OpenAI connection, paste the URL and key and select the model. If you use Docker, localhost belongs to the container. Keep the tunnel private.",
        "es": "En una instalación local con acceso a este mismo localhost, abre Admin Panel → Settings → Connections. Añade una conexión OpenAI, pega URL y clave y selecciona el modelo. Si usas Docker, localhost pertenece al contenedor. Mantén el túnel privado.",
        "gl": 'Abre Admin Panel → Settings → Connections nunha instalación local. Engade unha conexión OpenAI, pega o URL e a clave e escolle o modelo. En Docker, localhost pertence ao contedor. Mantén o túnel privado.',
    },
    "Python": {
        "en": "From the program folder run runtime\\python.exe examples\\chat.py on Windows or python3 examples/chat.py on Linux and macOS. Enter the URL, model and key when prompted.",
        "es": "Desde la carpeta del programa ejecuta runtime\\python.exe examples\\chat.py en Windows o python3 examples\\chat.py en Linux y macOS. Introduce URL, modelo y clave cuando se soliciten.",
        "gl": 'Desde o cartafol do programa executa runtime\\python.exe examples\\chat.py en Windows ou python3 examples/chat.py en Linux e macOS. Introduce o URL, o modelo e a clave cando se soliciten.',
    },
    "curl": {
        "en": "Open Bash in the application folder. Run bash examples/chat.sh and enter the model and key. The example uses port 18080.",
        "es": "Abre Bash en la carpeta de la aplicación. Ejecuta bash examples/chat.sh e introduce modelo y clave. El ejemplo usa el puerto 18080.",
        "gl": 'Abre Bash no cartafol da aplicación. Executa bash examples/chat.sh e introduce o modelo e a clave. O exemplo usa o porto 18080.',
    },
}


def client_text(client, lang="en"):
    texts = CLIENTS[client]
    return texts.get(lang, texts["en"])


def client_steps(client, lang="en"):
    """Pasos de la guía para conectar un cliente concreto."""
    if lang == "gl":
        return [
            ("A túa conta", "Preme Conectar Google. Autoriza a conta no navegador, pega o código e preme Enviar. Non compartas o código."),
            ("A túa gráfica", "Escolle a GPU e o cliente. Preme Buscar GPU. O consumo comeza ao asignar a VM. Se non hai capacidade, podes agardar ou cancelar."),
            ("O teu modelo", "Escolle un perfil GGUF (llama.cpp) ou Safetensors (vLLM; NemoChonk usa o fork de Mistral e esixe H100/H200) e preme Instalar e conectar. O motor automático escolle o axeitado e unha GPU incompatible márcase antes de descargar. A selección automática omite este paso. Se usas Drive, autoriza o acceso e preme Enviar."),
            ("Conectar " + client, client_text(client, "gl")),
            ("Comprobar e saír", "Proba o chat. Se falla no cliente, revisa o modelo, o URL e a clave. Ao rematar, preme Liberar GPU e agarda a confirmación. Se falla, revisa as sesións en Colab."),
        ]
    if lang == "es":
        return [
            ("Tu cuenta", "Pulsa Conectar Google. Si aparece Abrir Google, autoriza tu cuenta en el navegador, pega el código aquí y pulsa Enviar. Nunca compartas el código."),
            ("Tu gráfica", "Elige la GPU y el cliente. Pulsa Buscar GPU. El programa espera y mide la memoria. El consumo empieza al asignarse la VM. Si Colab indica falta de capacidad, puedes esperar o cancelar con el botón rojo."),
            ("Tu modelo", "Selecciona un perfil GGUF (llama.cpp) o Safetensors (vLLM; NemoChonk usa el fork de Mistral y exige H100/H200) y pulsa Instalar y conectar. El motor automático elige el adecuado y una GPU incompatible se marca antes de descargar. La selección automática omite este paso. Si activaste Drive, autoriza el acceso en el navegador y pulsa Enviar. Si falla, vuelve a Gráficas y desmarca Drive para usar la misma VM sin caché."),
            ("Conectar " + client, client_text(client, "es")),
            ("Comprobar y salir", "Prueba el chat integrado. Si funciona aquí y falla en el cliente, revisa el modelo, la URL y la clave actual. Al terminar pulsa Liberar GPU y espera la confirmación. Si falla, revisa las sesiones en Colab."),
        ]
    return [
        ("Your account", "Click Connect Google. If Open Google appears, authorize your account in the browser, paste the code here and click Send. Never share the code."),
        ("Your GPU", "Choose the GPU and the connection. Click Find GPU. The program waits and measures memory. Billing starts when the VM is assigned. If Colab reports no capacity you can wait, or cancel with the red button."),
        ("Your model", "Select a GGUF profile (llama.cpp) or a Safetensors one (vLLM; NemoChonk uses the Mistral fork and requires H100/H200) and click Install & connect. The automatic engine picks the right one and an incompatible GPU is flagged before downloading. Automatic selection skips this step. If you enabled Drive, authorize access in the browser and click Send. If it fails, go back to GPUs and uncheck Drive to reuse the same VM without cache."),
        ("Connect " + client, client_text(client, "en")),
        ("Test and exit", "Try the built-in chat. If it works here but fails in your client, check the model, URL and current key. When you finish click Release GPU and wait for confirmation. If it fails, check the sessions in Colab."),
    ]


def app_steps(lang="en"):
    if lang == "gl":
        return [
            ("Conectar Google", "En Colab Bridge preme Conectar Google. Autoriza a conta no navegador, pega o código e preme Enviar."),
            ("Escoller gráfica", "Escolle unha GPU e un destino. Preme Buscar GPU. Podes cancelar a busca. O consumo comeza cando Colab asigna a máquina."),
            ("Escoller modelo", "Activa Cabe na VRAM e consulta a ficha. Preme Instalar e conectar. Drive está desactivado por defecto e só serve para conservar os modelos entre sesións; se o activas, autoriza o acceso."),
            ("Probar a conexión", "Preme Probar chat ou escolle o cliente no menú superior desta guía para configuralo."),
            ("Liberar a GPU", "Ao rematar, preme Liberar GPU para deter o consumo. En Opcións podes activar a liberación ao pechar."),
            ("Personalizar a aplicación", "En Opcións cambia o idioma e o tema ou actualiza o catálogo. Ver actividade amosa o rexistro."),
        ]
    if lang == "es":
        return [
            ("Conectar Google", "En Colab Bridge pulsa Conectar Google. Autoriza en el navegador, pega el código y pulsa Enviar."),
            ("Elegir gráfica", "Elige una tarjeta de GPU y un destino. Pulsa Buscar GPU. Puedes cancelar la búsqueda. El consumo empieza cuando Colab asigna la máquina."),
            ("Elegir modelo", "Activa Cabe en VRAM y consulta la ficha. Pulsa Instalar y conectar. Drive está desactivado por defecto y solo sirve para conservar los modelos entre sesiones; si lo activas, autoriza el acceso."),
            ("Probar la conexión", "Pulsa Probar chat o elige tu cliente en el menú superior de esta guía para configurarlo."),
            ("Liberar la GPU", "Al terminar, pulsa Liberar GPU para detener el consumo. En Opciones puedes activar la liberación al cerrar."),
            ("Personalizar la app", "En Opciones cambia el idioma y el tema o actualiza el catálogo. Ver actividad muestra el registro."),
        ]
    return [
        ("Connect Google", "In Colab Bridge, click Connect Google. Authorize in your browser, paste the code and click Send."),
        ("Choose a GPU", "Pick a GPU and destination, then click Find GPU. You can cancel the search. Billing starts when Colab assigns a VM."),
        ("Choose a model", "Enable Fits in VRAM and check Model details. Click Install & connect. Drive is off by default and only keeps models between sessions; authorize it if you enable the cache."),
        ("Test the connection", "Click Test chat or select your client at the top of this guide for setup instructions."),
        ("Release the GPU", "Click Release GPU when done to stop billing. You can enable Release GPU on close in Options."),
        ("Customize the app", "Use Options for language, theme and catalog updates. View activity opens the log."),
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
