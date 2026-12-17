"""Build on Windows x64 with Python 3.12. Only explicit application files enter the ZIP."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
OUT = ROOT / "dist" / "Colab-Bridge"
RUN = OUT / "runtime"
files = ["bridge.py","galician.py","studio.py","models.py","backends.py","catalog.json","catalog_safetensors.json","colab_t3.py","colab.ico","colab-logo.png","google-g.png","remote/agent.py",
         "LICENSE","THIRD_PARTY.md","README.md","Launcher.cs","requirements-win.txt","build_windows.py"]
files.extend(["licenses/GPL-3.0.txt","licenses/LGPL-3.0.txt","licenses/colab-grab.txt",
              "examples/chat.py","examples/chat.sh","docs/bridge.png","docs/bridge-light.png","docs/guide.png"])

if not RUN.exists():
    if sys.version_info[:2] != (3,12):
        raise SystemExit("Use Python 3.12 x64")
    OUT.mkdir(parents=True,exist_ok=True)
    data = urllib.request.urlopen("https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip",timeout=120).read()
    if hashlib.sha256(data).hexdigest() != "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3":
        raise SystemExit("SHA256 del runtime incorrecto")
    import io
    with zipfile.ZipFile(io.BytesIO(data)) as runtime_zip:
        runtime_zip.extractall(RUN)
stamp = RUN.parent / ".requirements.sha256"
fingerprint = hashlib.sha256(Path("requirements-win.txt").read_bytes()).hexdigest()
if (RUN / "packages").exists():
    if (not stamp.is_file() or stamp.read_text(encoding="ascii") != fingerprint
            or not (RUN / "packages" / "colab_cli").is_dir()):
        raise SystemExit("Dependencias incompletas o distintas. Compila en una copia limpia.")
else:
    subprocess.run([sys.executable,"-m","pip","install","--no-compile","--target",str(RUN/"packages"),"-r","requirements-win.txt"],check=True)
    stamp.write_text(fingerprint, encoding="ascii")
(RUN/"python312._pth").write_text("python312.zip\n.\npackages\n..\nimport site\n",encoding="ascii")
for name in files:
    (OUT/name).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(name,OUT/name)
compiler=Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
subprocess.run([compiler,"/nologo","/target:winexe","/win32icon:colab.ico","/out:"+str(OUT/"Colab-Bridge.exe"),"Launcher.cs"],check=True)
subprocess.run([RUN/"python.exe","-B","-c","import studio, colab_t3; assert colab_t3.PORTABLE"],cwd=OUT,check=True)
subprocess.run([RUN/"python.exe","-B","-m","colab_cli.cli","version"],cwd=OUT,check=True)
def needed_for_widgets(path):
    """Keep the Qt Widgets runtime, image readers and Windows platform support."""
    if path.parts[0] in {"qml", "resources", "include", "lib", "metatypes",
                         "typesystems", "doc", "glue", "scripts"}:
        return False
    if path.parts[0] == "plugins":
        return path.parts[1] in {"platforms", "styles", "iconengines", "imageformats",
                                 "platforminputcontexts", "generic"}
    if path.parts[0] == "translations":
        return path.name.startswith("qtbase_")
    if path.suffix == ".pyd":
        return path.stem in {"QtCore", "QtGui", "QtWidgets"}
    if path.name.startswith("Qt6") and path.suffix == ".dll":
        return path.stem in {"Qt6Core", "Qt6Gui", "Qt6Widgets", "Qt6Svg", "Qt6Network"}
    return path.suffix not in {".exe", ".lib", ".pyi"} and path.name not in {
        "pyside6qml.abi3.dll", "opengl32sw.dll"}


if "--prepare" not in sys.argv:
    archive=OUT.parent/"Colab-Bridge-Windows-x64.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        def add(f):
            z.write(f,f.relative_to(OUT.parent))
        for name in [*files,"Colab-Bridge.exe"]:
            add(OUT/name)
        for f in RUN.rglob("*"):
            qt = RUN/"packages/PySide6"
            if f.is_relative_to(qt) and f.is_file() and not needed_for_widgets(f.relative_to(qt)):
                continue
            if f.is_relative_to(RUN/"packages/tornado/test"):
                continue
            if f.is_file() and "__pycache__" not in f.parts and f.parent!=RUN/"packages/bin" and f.suffix!=".pyc":
                add(f)
    # Test the actual shipped libraries, outside the full build environment.
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        root = Path(tmp)/OUT.name
        python = root/"runtime/python.exe"
        subprocess.run([python, "-B", "-c",
                        "import studio; app=studio.QApplication([]); w=studio.Studio(); "
                        "assert not w.grab().isNull()"], cwd=root, check=True,
                       env=dict(os.environ, BRIDGE_OFFLINE="1", COLAB_T3_HOME=tmp,
                                QT_QPA_PLATFORM="offscreen"))
        subprocess.run([python, "-B", "-m", "colab_cli.cli", "version"], cwd=root, check=True)
    with open(archive, "rb") as stream:
        print(archive, hashlib.file_digest(stream, "sha256").hexdigest())
