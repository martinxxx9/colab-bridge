"""Perfiles, ayudas y descargas de Colab Bridge."""
import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

REPO = "martinxxx9/colab-bridge"
CLIENTS = {
    "T3 Code": "Instala OpenCode y T3 Code. En T3 Code entra en Settings → Providers. Activa OpenCode si hace falta y pulsa Refresh provider status. En el selector de modelo busca «Colab». Abre un chat y pídele que calcule 17 × 3.",
    "API compatible con OpenAI": "Abre tu cliente local. Elige OpenAI Compatible. Copia URL, modelo y clave desde Conexión. Envía un mensaje de prueba. Se usa la clave de esta sesión.",
    "OpenCode": "Abre una terminal en tu proyecto. Ejecuta opencode. Escribe /models y elige el modelo de Colab. Pregunta cuánto es 17 × 3. También puedes copiar el comando de inicio desde aquí.",
    "Cline": "Abre Cline en VS Code y entra en sus ajustes. Selecciona OpenAI Compatible. Pega la URL base, la clave y el identificador de modelo. Guarda y prueba una tarea de lectura.",
    "Continue": "Abre Continue en VS Code. En la configuración local añade un modelo con proveedor openai. Usa la URL en apiBase, la clave en apiKey y el identificador en model. Guarda, selecciona el modelo y prueba el chat.",
    "Open WebUI": "En una instalación local con acceso a este mismo localhost, abre Admin Panel → Settings → Connections. Añade una conexión OpenAI, pega URL y clave y selecciona el modelo. Si usas Docker, localhost pertenece al contenedor. Mantén el túnel privado.",
    "Python": "Desde la carpeta del programa ejecuta runtime\\python.exe examples\\chat.py en Windows o python3 examples/chat.py en Linux y macOS. Introduce URL, modelo y clave cuando se soliciten.",
    "curl": "Abre Bash en la carpeta de la aplicación. Ejecuta bash examples/chat.sh e introduce modelo y clave. El ejemplo usa el puerto 18080.",
}


def guide(client, stage):
    steps = [
        ("Tu cuenta", "Pulsa Conectar Google. Si aparece Abrir Google, autoriza tu cuenta en el navegador, pega el código aquí y pulsa Enviar. Nunca compartas el código."),
        ("Tu gráfica", "Elige la GPU y el cliente. Pulsa Buscar GPU. El programa espera y mide la memoria. El consumo empieza al asignarse la VM. Si Colab indica falta de capacidad, puedes esperar o cancelar."),
        ("Tu modelo", "Selecciona un perfil y pulsa Instalar y conectar. La selección automática omite este paso. Si activaste Drive, autoriza el acceso en el navegador y pulsa Enviar. Si falla, vuelve a Gráficas y desmarca Drive para usar la misma VM sin caché."),
        ("Conectar " + client, CLIENTS[client]),
        ("Comprobar y salir", "Prueba el chat integrado. Si funciona aquí y falla en el cliente, revisa el modelo, la URL y la clave actual. Al terminar pulsa Liberar GPU y espera la confirmación. Si falla, revisa las sesiones en Colab.")
    ]
    return "\n\n".join(("▶ " if i==stage else "")+str(i+1)+". "+title+"\n"+body for i,(title,body) in enumerate(steps))


def usage(text):
    balance = re.search(r"balance:\s*([\d.]+)",text,re.I)
    rate = re.search(r"usage rate:\s*([\d.]+)",text,re.I)
    if not balance:
        return ""
    units = float(balance[1])
    cost = float(rate[1]) if rate else 0
    return f"{units:.2f} unidades" + (f"   ·   {cost:g}/h   ·   ≈ {units/cost:.1f} h de saldo" if cost else "")


def sync_catalog(path):
    with urlopen(f"https://raw.githubusercontent.com/{REPO}/main/catalog.json",timeout=12) as r:
        raw = r.read(256000)
    rows = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(rows,list) or not 1<=len(rows)<=100:
        raise ValueError("Catálogo no válido")
    for row in rows:
        name,repo,kind,q4,q6,kv,limit,*extra = row
        if not (isinstance(row,list) and isinstance(name,str) and 0<len(name)<=90 and
                kind in ("General","Razonamiento","Programación") and
                re.fullmatch(r"[\w-][\w.-]*/[\w][\w.-]*-GGUF",repo) and ".." not in repo and
                all(type(n) in (float,int) and 0<n<1024 for n in [q4]+([] if q6 is None else [q6])) and
                type(kv)==type(limit)==int and 0<kv<=4096 and 4096<=limit<=131072 and
                len(extra)<=1 and all(re.fullmatch(r"[\w.-]+\.gguf",f) for f in extra)):
            raise ValueError("Perfil no válido")
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return len(rows)


def latest(version):
    with urlopen(f"https://api.github.com/repos/{REPO}/releases/latest",timeout=12) as r:
        release=json.load(r)
    tag=release["tag_name"]
    if re.fullmatch(r"v\d+\.\d+\.\d+",tag) and tuple(map(int,tag[1:].split(".")))>tuple(map(int,version.split("."))):
        return release


def download(release):
    name="Colab-Bridge-Windows-x64.zip"
    asset=next(a for a in release["assets"] if a["name"]==name)
    tag=release["tag_name"]
    url=f"https://github.com/{REPO}/releases/download/{tag}/{name}"
    if asset["browser_download_url"]!=url or not asset.get("digest"):
        raise ValueError("Paquete sin verificación")
    folder=Path(tempfile.mkdtemp(prefix="ColabBridge-",dir=Path.home()))
    target=folder/name
    digest=hashlib.sha256()
    with urlopen(url,timeout=60) as response,target.open("wb") as out:
        while chunk:=response.read(1048576):
            digest.update(chunk)
            out.write(chunk)
    if "sha256:"+digest.hexdigest()!=asset["digest"]:
        target.unlink()
        raise ValueError("SHA-256 incorrecto")
    with ZipFile(target) as z:
        z.extractall(folder)
    return folder/"Colab-Bridge"
