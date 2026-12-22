"""Build on Windows x64 with Python 3.12 from a clean output directory.

Only explicit application files enter the ZIP; install-manifest.json records
SHA-256 and size of every shipped file. The final archive is created as a
temporary file and only renamed after smoke-testing the real shipped binaries.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if sys.version_info[:2] != (3, 12) or struct.calcsize("P") * 8 != 64:
    raise SystemExit("Use Python 3.12 x64")
OUT = ROOT / "dist" / "Colab-Bridge"
RUN = OUT / "runtime"
APP_FILES = ["bridge.py", "galician.py", "studio.py", "ui_theme.py", "ui_widgets.py",
             "models.py", "backends.py", "catalog.json", "catalog_safetensors.json",
             "colab_t3.py", "win32_proc.py", "colab.ico",
             "colab-logo.png", "google-g.png", "remote/agent.py",
             "LICENSE", "THIRD_PARTY.md", "README.md", "Launcher.cs",
             "requirements-win.txt", "build_windows.py"]
APP_FILES.extend(["licenses/GPL-3.0.txt", "licenses/LGPL-3.0.txt", "licenses/colab-grab.txt",
                  "examples/chat.py", "examples/chat.sh", "docs/bridge.png",
                  "docs/bridge-light.png", "docs/models.png", "docs/dashboard.png",
                  "docs/guide.png", "docs/multimotor.md"])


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


def runtime_members():
    qt = RUN / "packages" / "PySide6"
    for item in sorted(RUN.rglob("*")):
        if not item.is_file():
            continue
        if item.is_relative_to(qt) and not needed_for_widgets(item.relative_to(qt)):
            continue
        if item.is_relative_to(RUN / "packages" / "tornado" / "test"):
            continue
        if ("__pycache__" in item.parts or item.parent == RUN / "packages" / "bin"
                or item.suffix == ".pyc"):
            continue
        yield item


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


# Directorio limpio siempre: nunca se reutiliza runtime ni packages antiguos.
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
data = urllib.request.urlopen(
    "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip",
    timeout=120).read()
if hashlib.sha256(data).hexdigest() != "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3":
    raise SystemExit("SHA256 del runtime incorrecto")
with zipfile.ZipFile(io.BytesIO(data)) as runtime_zip:
    runtime_zip.extractall(RUN)
subprocess.run([sys.executable, "-m", "pip", "install", "--no-compile",
                "--target", str(RUN / "packages"), "-r", "requirements-win.txt"], check=True)
(RUN / "python312._pth").write_text("python312.zip\n.\npackages\n..\nimport site\n",
                                    encoding="ascii")
for name in APP_FILES:
    (OUT / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(name, OUT / name)
compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
subprocess.run([compiler, "/nologo", "/target:winexe", "/win32icon:colab.ico",
                "/out:" + str(OUT / "Colab-Bridge.exe"), "Launcher.cs"], check=True)
subprocess.run([RUN / "python.exe", "-B", "-c",
                "import studio, colab_t3; assert colab_t3.PORTABLE"], cwd=OUT, check=True)
subprocess.run([RUN / "python.exe", "-B", "-m", "colab_cli.cli", "version"], cwd=OUT, check=True)

shipped = list(APP_FILES) + ["Colab-Bridge.exe"] + [
    item.relative_to(OUT).as_posix() for item in runtime_members()]
files_by_path: dict[str, dict[str, int | str]] = {}
manifest = {"schema": 1, "files": files_by_path}
for relative in sorted(set(shipped)):
    path = OUT / relative
    files_by_path[relative] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
(OUT / "install-manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
if "--prepare" in sys.argv:
    raise SystemExit(0)

archive = OUT.parent / "Colab-Bridge-Windows-x64.zip"
tmp_archive = None
try:
    with tempfile.NamedTemporaryFile(dir=OUT.parent, prefix=archive.name + ".",
                                     suffix=".tmp", delete=False) as handle:
        tmp_archive = Path(handle.name)
    with zipfile.ZipFile(tmp_archive, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        entries = [*APP_FILES, "install-manifest.json", "Colab-Bridge.exe",
                   *(item.relative_to(OUT).as_posix() for item in runtime_members())]
        for relative in entries:
            z.write(OUT / relative, "Colab-Bridge/" + relative)
    with tmp_archive.open("r+b") as stream:
        os.fsync(stream.fileno())
    # Test the actual shipped libraries and binaries, outside the build environment.
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(tmp_archive) as z:
            z.extractall(tmp)
        root = Path(tmp) / "Colab-Bridge"
        python = root / "runtime/python.exe"
        pythonw = root / "runtime/pythonw.exe"
        env = dict(os.environ, BRIDGE_OFFLINE="1", COLAB_T3_HOME=str(Path(tmp) / "state"),
                   QT_QPA_PLATFORM="offscreen")
        subprocess.run([python, "-B", "-c",
                        "import studio; app=studio.QApplication([]); w=studio.Studio(); "
                        "assert not w.grab().isNull()"], cwd=root, check=True, env=env, timeout=180)
        subprocess.run([python, "-B", "-m", "colab_cli.cli", "version"], cwd=root,
                       check=True, env=env, timeout=120)
        subprocess.run([pythonw, "-B", "-c",
                        "import studio, colab_t3; assert colab_t3.PORTABLE"],
                       cwd=root, check=True, env=env, timeout=180)
        subprocess.run([root / "Colab-Bridge.exe"], cwd=root, check=True,
                       env=dict(env, COLAB_BRIDGE_SMOKE="1"), timeout=180)
        subprocess.run([python, "-B", "-c",
                        "from pathlib import Path; import bridge; root=Path('.').resolve(); "
                        "assert (root/'install-manifest.json').is_file(); "
                        "assert bridge._verify_package(root); "
                        "assert bridge._valid_install(root, bridge._version_from_install(root))"],
                       cwd=root, check=True, env=env, timeout=180)
    os.replace(tmp_archive, archive)
    tmp_archive = None
finally:
    if tmp_archive is not None:
        tmp_archive.unlink(missing_ok=True)
print(archive, sha256_file(archive))
