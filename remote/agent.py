"""Agente remoto de colab-t3. Se ejecuta dentro del kernel de Colab con:

    colab exec -s SESION --timeout 0 -f <archivo>

El orquestador local antepone una linea `PARAMS = json.loads(...)`. Acciones:
bootstrap, cloudflared, status, logs y stop.

Solo usa la biblioteca estandar; instala `huggingface_hub[hf_xet]` si falta.
"""

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

WORK = Path("/content/colab-t3")
MODELS = Path("/content/models")
DOWNLOADS = WORK / "downloads"
STATE_PATH = WORK / "server.json"
SERVER_LOG = WORK / "llama-server.log"
TUNNEL_STATE = WORK / "tunnel.json"
TUNNEL_LOG = WORK / "cloudflared.log"
CLOUDFLARED_BIN = WORK / "cloudflared"
RESULT_PREFIX = "COLAT3_RESULT="

CUDA_FLAVOR = "ubuntu-cuda-12.8-x64"
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/"
    "cloudflared-linux-amd64"
)

# Debe fijarse antes de importar huggingface_hub para que no llene la salida de
# `colab exec` con barras de progreso (miles de lineas con \r).
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# En Colab, huggingface_hub intenta leer HF_TOKEN del vault de la UI (y espera
# hasta agotar el timeout). El repo es publico: no hace falta token implicito.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def log(message=""):
    print(f"[colab-t3] {message}", flush=True)


def emit_result(payload, ok=True):
    data = dict(payload)
    data["ok"] = bool(ok)
    print(RESULT_PREFIX + json.dumps(data, ensure_ascii=True, separators=(",", ":")), flush=True)


class Heartbeat:
    """Imprime una linea cada `interval` segundos mientras dura una operacion larga."""

    def __init__(self, label, interval=20):
        self.label = label
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self._started = 0.0

    def _run(self):
        while not self._stop.wait(self.interval):
            log(f"{self.label}... ({int(time.time() - self._started)} s)")

    def __enter__(self):
        self._started = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        return False


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
    os.replace(str(tmp), str(path))


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def tail_file(path, lines=40):
    if lines <= 0:
        return "\n".join(read_text(path).splitlines()[-lines:]) or "(sin salida)"
    # Read backwards until the first retained line is complete.
    try:
        with Path(path).open("rb") as stream:
            pos = stream.seek(0, 2)
            chunks = []
            remaining = lines + 1
            while pos and remaining > 0:
                size = min(pos, 16384)
                pos -= size
                stream.seek(pos)
                chunk = stream.read(size)
                chunks.append(chunk)
                remaining -= chunk.count(b"\n")
        text = b"".join(reversed(chunks)).decode("utf-8", errors="replace")
    except OSError:
        return "(sin salida)"
    if not text:
        return "(sin salida)"
    return "\n".join(text.splitlines()[-lines:])


def run(cmd, env=None, cwd=None, check=True, quiet=False, timeout=None):
    proc = subprocess.run(
        [str(c) for c in cmd],
        env=env,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if not quiet and (proc.stdout or "").strip():
        print(proc.stdout.rstrip(), flush=True)
    if check and proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").strip().splitlines()[-8:])
        raise RuntimeError(
            f"fallo `{Path(str(cmd[0])).name}` (codigo {proc.returncode})"
            + (f":\n{tail}" if tail else "")
        )
    return proc


def http_json(url, api_key=None, timeout=6, method="GET", payload=None):
    """Peticion HTTP local. Devuelve (status|None, body|None, raw)."""
    headers = {}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    if api_key:
        # La clave pertenece al endpoint original, nunca al destino de una redirección.
        req.add_unredirected_header("Authorization", "Bearer " + api_key)
    opener = LOCAL_OPENER if ("127.0.0.1" in url or "localhost" in url) else urllib.request.build_opener()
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
    except Exception as exc:
        return None, None, str(exc)


def server_health(port):
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/health", timeout=4)
    return status == 200, status, body


def served_model_ids(port, api_key):
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/v1/models", api_key, timeout=8)
    ids = []
    if status == 200 and isinstance(body, dict):
        for item in body.get("data") or []:
            if isinstance(item, dict) and item.get("id"):
                ids.append(str(item["id"]))
    return ids


def served_context(port, api_key, fallback):
    status, body, _raw = http_json(f"http://127.0.0.1:{port}/props", api_key, timeout=8)
    if status == 200 and isinstance(body, dict):
        dgs = body.get("default_generation_settings")
        if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), int) and dgs["n_ctx"] > 0:
            return dgs["n_ctx"]
        if isinstance(body.get("n_ctx"), int) and body["n_ctx"] > 0:
            return body["n_ctx"]
    return fallback


def pid_alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            stat = stat_path.read_text(encoding="utf-8", errors="replace")
            state_char = stat.rsplit(")", 1)[1].split()[0]
            if state_char == "Z":
                return False
        except (OSError, IndexError):
            return False
    return True


def terminate_pid(pid, label, grace=15):
    if not pid_alive(pid):
        return
    log(f"Deteniendo {label} (PID {pid})...")
    try:
        os.killpg(int(pid), signal.SIGTERM)
    except OSError:
        try:
            os.kill(int(pid), signal.SIGTERM)
        except OSError:
            return
    deadline = time.time() + grace
    while time.time() < deadline:
        if not pid_alive(pid):
            return
        time.sleep(0.3)
    for fn in (lambda: os.killpg(int(pid), signal.SIGKILL), lambda: os.kill(int(pid), signal.SIGKILL)):
        try:
            fn()
        except OSError:
            pass


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", int(port))) == 0


# ---------------------------------------------------------------------------
# GPU y contexto
# ---------------------------------------------------------------------------

def detect_gpu():
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi no existe: la sesion de Colab no tiene GPU.")
    try:
        proc = run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"],
            quiet=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("nvidia-smi no respondio en 30 s.")
    rows = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not rows:
        raise RuntimeError("nvidia-smi no devolvio ninguna GPU.")
    parts = [p.strip() for p in rows[0].split(",")]
    if len(parts) < 3:
        raise RuntimeError(f"Salida inesperada de nvidia-smi: {rows[0]!r}")
    return {
        "name": parts[0],
        "vram_mib": int(float(parts[1])),
        "vram_free_mib": int(float(parts[2])),
        "driver": parts[3] if len(parts) > 3 else "?",
        "temperature": parts[4] if len(parts)>4 else "—",
        "utilization": parts[5] if len(parts)>5 else "—",
    }


def resolve_context(params, gpu):
    """Contexto pedido o automatico segun VRAM (A100 40GB -> 32768; 80GB -> 131072)."""
    model_file = str(params.get("model_file") or "")
    vram_mib = int(gpu["vram_mib"])
    if "qwen4-35b" in model_file.lower() and vram_mib < 30000:
        raise RuntimeError(
            f"VRAM insuficiente ({vram_mib} MiB) para {model_file}. "
            "Se necesita una A100 de 40 GB u 80 GB."
        )
    requested = int(params.get("context") or 0)
    if requested > 0:
        log(f"Contexto solicitado: {requested}")
        return requested
    if vram_mib >= 70000:
        context = 131072
    elif vram_mib >= 35000:
        context = 32768
    elif vram_mib >= 20000:
        context = 16384
    else:
        context = 8192
    log(f"Contexto automatico para {vram_mib / 1024:.1f} GiB de VRAM: {context}")
    return context


def resolve_output(requested_output, context):
    output = int(requested_output or 16384)
    if context > 0 and output > context:
        output = max(1024, context // 2)
        log(f"Aviso: salida maxima ajustada a {output} para caber en el contexto {context}.")
    return output


# ---------------------------------------------------------------------------
# llama.cpp precompilado
# ---------------------------------------------------------------------------

def find_llama_server(root):
    root = Path(root)
    if not root.exists():
        return None
    matches = sorted((p for p in root.rglob("llama-server") if p.is_file()),
                     key=lambda p: (len(p.parts), str(p)))
    return matches[0] if matches else None


def llama_assets(tag):
    return [
        (f"llama-{tag}-bin-{CUDA_FLAVOR}.tar.gz", "llama.cpp + CUDA"),
        (f"cudart-llama-{tag}-bin-{CUDA_FLAVOR}.tar.gz", "runtime CUDA 12.8"),
    ]


def build_runtime_env(tag_dir):
    lib_dirs = []
    root = Path(tag_dir)
    for item in [root] + sorted(root.rglob("*.so*")):
        folder = item if item.is_dir() else item.parent
        key = str(folder)
        if key not in lib_dirs:
            lib_dirs.append(key)
    env = os.environ.copy()
    previous = env.get("LD_LIBRARY_PATH", "")
    if previous:
        lib_dirs.append(previous)
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
    return env


def validate_llama(server, env):
    log("Comprobando llama.cpp y dispositivos CUDA...")
    try:
        dev = run([server, "--list-devices"], env=env, check=False, quiet=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise RuntimeError("llama-server --list-devices no respondio en 180 s.")
    output = dev.stdout or ""
    for line in output.splitlines():
        if line.strip():
            log("  " + line.strip()[:200])
    if dev.returncode != 0 or "CUDA" not in output.upper():
        raise RuntimeError(
            "llama.cpp no detecta el dispositivo CUDA en esta VM. "
            "Prueba con otro --llama-tag o revisa el driver.\n" + tail_file_text(output, 10)
        )


def tail_file_text(text, lines=10):
    rows = [r for r in (text or "").splitlines() if r.strip()]
    return "\n".join(rows[-lines:])


def ensure_llama(tag):
    tag = str(tag or "b13335")
    tag_dir = WORK / f"llama-{tag}"
    server = find_llama_server(tag_dir)
    # llama-server alone can be left behind when the CUDA download fails.
    for filename, label in llama_assets(tag):
        complete = tag_dir / f".{filename}.complete"
        if complete.is_file() and server is not None:
            continue
        complete.unlink(missing_ok=True)
        DOWNLOADS.mkdir(parents=True, exist_ok=True)
        tag_dir.mkdir(parents=True, exist_ok=True)
        archive = DOWNLOADS / filename
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{filename}"
        log(f"Descargando {label} ({filename})...")
        try:
            with Heartbeat(f"Descargando {filename}"):
                run(["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "3",
                     "--connect-timeout", "20", "-sS", "-o", archive, url],
                    quiet=True, timeout=900)
        except Exception as exc:
            raise RuntimeError(
                f"No se pudo descargar {filename} del release {tag} de llama.cpp: {exc}"
            )
        log(f"Extrayendo {filename}...")
        run(["tar", "-xzf", archive, "-C", tag_dir], timeout=300)
        try:
            archive.unlink()
        except OSError:
            pass
        complete.touch()
    server = find_llama_server(tag_dir)
    if server is None:
        raise RuntimeError(f"No se encontro llama-server tras extraer el release {tag}.")
    try:
        server.chmod(server.stat().st_mode | 0o111)
    except OSError:
        pass
    env = build_runtime_env(tag_dir)
    if not env.get("_COLAT3_VALIDATED"):
        validate_llama(server, env)
    return server, tag_dir, env


# ---------------------------------------------------------------------------
# GGUF (Hugging Face Hub)
# ---------------------------------------------------------------------------

def ensure_hf_hub():
    try:
        import huggingface_hub
        import hf_xet  # noqa: F401
        if hasattr(huggingface_hub, "hf_hub_download"):
            return huggingface_hub
    except Exception:
        pass
    log("Instalando huggingface_hub[hf_xet] (para descargar el GGUF)...")
    with Heartbeat("Instalando huggingface_hub"):
        run([sys.executable, "-m", "pip", "install", "-q", "-U",
             "--disable-pip-version-check", "huggingface_hub[hf_xet]>=0.36"], timeout=600)
    import importlib
    importlib.invalidate_caches()
    import huggingface_hub
    return huggingface_hub


def ensure_model(repo, filename):
    filename = str(filename)
    hub = ensure_hf_hub()
    try:
        hub.utils.disable_progress_bars()
    except Exception:
        pass
    folder = MODELS / repo
    cached=folder/filename
    if str(MODELS).startswith("/content/drive/") and cached.is_file() and cached.stat().st_size>1048576:
        with cached.open("rb") as stream:
            if stream.read(4)==b"GGUF":
                log("Reutilizando GGUF de Google Drive.")
                return cached
    folder.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    started = time.time()

    def beat():
        while not stop.wait(2):
            try:
                partial = sum(f.stat().st_size for f in folder.rglob("*.incomplete"))
            except OSError:
                continue
            log(f"TRANSFER_GIB={partial / 1024**3:.2f}")
            log(f"Descargando {filename}... ({int(time.time() - started)} s)")

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    log(f"Descargando {repo} :: {filename} (se reanuda si ya existe)...")
    try:
        path = Path(hub.hf_hub_download(repo_id=str(repo), filename=filename, local_dir=str(folder)))
    finally:
        stop.set()
    if not path.is_file() or path.stat().st_size < 1024 * 1024:
        raise RuntimeError(f"La descarga de {filename} no produjo un archivo valido.")
    log(f"Listo: {filename} ({path.stat().st_size / 1024**3:.2f} GiB, {int(time.time() - started)} s)")
    return path


# ---------------------------------------------------------------------------
# llama-server
# ---------------------------------------------------------------------------

def expected_config(params, context):
    return {
        "repo": params.get("repo", ""),
        "alias": str(params["alias"]),
        "model_file": str(params["model_file"]),
        "mmproj_file": str(params.get("mmproj_file") or ""),
        "context": int(context),
        "port": int(params["port"]),
        "api_key": str(params["api_key"]),
        "llama_tag": str(params.get("llama_tag") or "b13335"),
    }


def bootstrap_result(state, served, context, output, reused):
    cfg = state.get("config", {})
    return {
        "action": "bootstrap",
        "reused": bool(reused),
        "gpu_name": state.get("gpu", "?"),
        "vram_mib": state.get("vram_mib"),
        "vram_gib": round((state.get("vram_mib") or 0) / 1024.0, 1),
        "driver": state.get("driver", "?"),
        "context": int(context),
        "output": int(output),
        "alias": cfg.get("alias"),
        "served_model_id": served,
        "port": cfg.get("port"),
        "server_pid": state.get("pid"),
        "model_file": cfg.get("model_file"),
        "mmproj_file": cfg.get("mmproj_file") or "",
        "llama_tag": cfg.get("llama_tag"),
        "model_path": state.get("model_path"),
        "model_size_gb": state.get("model_size_gb"),
    }


def wait_ready(pid, port, api_key, alias, timeout, describe=False):
    started = time.time()
    last_note = 0.0
    while time.time() - started < timeout:
        if not pid_alive(pid):
            raise RuntimeError("llama-server termino durante el arranque.\n" + tail_file(SERVER_LOG, 40))
        alive, _status, _body = server_health(port)
        if alive:
            ids = served_model_ids(port, api_key)
            if ids:
                served = alias if alias in ids else ids[0]
                if served != alias:
                    log(f"Aviso: llama-server sirve el modelo como {served!r} (alias pedido {alias!r}).")
                return served
        now = time.time()
        if now - last_note >= 15:
            log(f"  esperando a que llama-server cargue el modelo... ({int(now - started)} s)")
            last_note = now
            if describe:
                last = [ln for ln in tail_file(SERVER_LOG, 4).splitlines() if ln.strip()]
                if last and last[-1] != "(sin salida)":
                    log("  log: " + last[-1][:180])
        time.sleep(2)
    raise RuntimeError(f"llama-server no estuvo listo tras {timeout} s.\n" + tail_file(SERVER_LOG, 40))


def stop_server(state=None):
    state = state if state is not None else read_json(STATE_PATH)
    if isinstance(state, dict):
        cf_pid = state.get("cloudflared_pid")
        if cf_pid and pid_alive(cf_pid):
            terminate_pid(cf_pid, "cloudflared")
        pid = state.get("pid")
        if pid and pid_alive(pid):
            terminate_pid(pid, "llama-server")
    try:
        STATE_PATH.unlink(missing_ok=True)
    except OSError:
        pass


def action_bootstrap(params):
    global MODELS
    if params.get("drive"):
        drive = Path("/content/drive/MyDrive")
        if not drive.is_dir() or not os.path.ismount("/content/drive"):
            raise RuntimeError("Monta Google Drive en esta VM desde Colab o desactiva la caché de Drive.")
        MODELS = drive / "ColabBridge" / "models"
        MODELS.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    gpu = detect_gpu()
    log(f"GPU: {gpu['name']} | VRAM: {gpu['vram_mib'] / 1024:.1f} GiB | driver {gpu['driver']}")
    context = resolve_context(params, gpu)
    output = resolve_output(params.get("output"), context)
    cfg = expected_config(params, context)
    port = cfg["port"]
    api_key = cfg["api_key"]
    alias = cfg["alias"]

    # 1) Reutilizar un servidor ya levantado con esta misma configuracion.
    old = read_json(STATE_PATH)
    if not params.get("restart") and isinstance(old, dict) and old.get("config") == cfg and pid_alive(old.get("pid")):
        log("El servidor ya esta configurado con estos parametros; comprobando salud...")
        try:
            served = wait_ready(old["pid"], port, api_key, alias,
                                timeout=int(params.get("load_timeout") or 900))
            ctx_now = served_context(port, api_key, context)
            out_now = resolve_output(output, ctx_now)
            log("Servidor reutilizado; no hace falta descargar ni reiniciar nada.")
            return bootstrap_result(old, served, ctx_now, out_now, reused=True)
        except RuntimeError as exc:
            log(f"El servidor existente no esta sano ({str(exc).splitlines()[0]}); se reiniciara.")

    # 2) Cualquier servidor anterior con otra configuracion debe liberar GPU/puerto.
    if old:
        stop_server(old)

    # 3) Espacio en disco antes de descargar nada.
    free = shutil.disk_usage(MODELS if params.get("drive") else "/content").free
    model_cached = (MODELS / cfg["repo"] / cfg["model_file"]).is_file()
    needed = 8.0 if model_cached else float(params.get("size_gib") or 34) + 8.0
    if free / 1024**3 < needed:
        raise RuntimeError(
            f"Poco espacio en /content: {free / 1024**3:.1f} GiB libres; se necesitan ~{needed:.0f} GiB."
        )

    # 4) Binarios, modelo y arranque.
    server, tag_dir, env = ensure_llama(cfg["llama_tag"])
    model_path = ensure_model(params["repo"], cfg["model_file"])
    mmproj_path = ensure_model(params["repo"], cfg["mmproj_file"]) if cfg["mmproj_file"] else None

    if port_in_use(port):
        raise RuntimeError(
            f"El puerto remoto {port} esta ocupado por otro proceso. Usa --remote-port."
        )

    cmd = [str(server), "-m", str(model_path)]
    if mmproj_path is not None:
        cmd += ["--mmproj", str(mmproj_path)]
    cmd += [
        "-ngl", "99",
        "-c", str(context),
        "--parallel", "1",
        "--jinja",
        "--no-webui",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", alias,
        "--api-key", api_key,
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "20",
        "--min-p", "0.0",
    ]

    WORK.mkdir(parents=True, exist_ok=True)
    log("Iniciando llama-server...")
    with open(SERVER_LOG, "wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(tag_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    state = {
        "pid": proc.pid,
        "config": cfg,
        "gpu": gpu["name"],
        "vram_mib": int(gpu["vram_mib"]),
        "driver": gpu["driver"],
        "model_path": str(model_path),
        "mmproj_path": str(mmproj_path) if mmproj_path else None,
        "model_size_gb": round(model_path.stat().st_size / 1024**3, 2),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cloudflared_pid": None,
        "tunnel_url": None,
    }
    write_json(STATE_PATH, state)
    log(f"llama-server PID {proc.pid}; esperando a que cargue el modelo (puede tardar varios minutos)...")
    try:
        served = wait_ready(proc.pid, port, api_key, alias,
                            timeout=int(params.get("load_timeout") or 900), describe=True)
    except Exception:
        stop_server(state)
        raise
    ctx_now = served_context(port, api_key, context)
    if ctx_now != context:
        log(f"Aviso: llama-server reporta contexto real {ctx_now} (se pidio {context}).")
    out_now = resolve_output(output, ctx_now)
    log(f"llama-server listo en 127.0.0.1:{port} (modelo: {served}, contexto: {ctx_now}, salida: {out_now})")
    return bootstrap_result(state, served, ctx_now, out_now, reused=False)


# ---------------------------------------------------------------------------
# Tunel cloudflared (alternativa cuando el tunel SSH no esta disponible)
# ---------------------------------------------------------------------------

def _cloudflared_url():
    text = read_text(TUNNEL_LOG)
    match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", text)
    return match.group(0) if match else None


def _url_works(root_url, api_key):
    status, _body, _raw = http_json(root_url.rstrip("/") + "/v1/models", api_key, timeout=12)
    return status == 200


def action_cloudflared(params):
    state = read_json(STATE_PATH)
    if not isinstance(state, dict):
        raise RuntimeError("No hay ningun llama-server remoto en marcha.")
    port = int(state["config"]["port"])
    api_key = str(state["config"].get("api_key") or "")
    cf_pid = state.get("cloudflared_pid")
    old_url = state.get("tunnel_url")
    if cf_pid and pid_alive(cf_pid) and old_url and _url_works(old_url, api_key):
        log(f"cloudflared ya esta en marcha: {old_url}")
        return {"action": "cloudflared", "reused": True, "tunnel_url": old_url, "port": port}
    if cf_pid and pid_alive(cf_pid):
        terminate_pid(cf_pid, "cloudflared")
        state["cloudflared_pid"] = None
        state["tunnel_url"] = None
        write_json(STATE_PATH, state)

    if not CLOUDFLARED_BIN.is_file():
        WORK.mkdir(parents=True, exist_ok=True)
        log("Descargando cloudflared (tunel alternativo)...")
        with Heartbeat("Descargando cloudflared"):
            run(["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "3",
                 "--connect-timeout", "20", "-sS", "-o", CLOUDFLARED_BIN, CLOUDFLARED_URL],
                quiet=True, timeout=600)
    try:
        CLOUDFLARED_BIN.chmod(CLOUDFLARED_BIN.stat().st_mode | 0o111)
    except OSError:
        pass

    log(f"Abriendo tunel Cloudflare hacia http://127.0.0.1:{port} ...")
    with open(TUNNEL_LOG, "wb") as tunnel_file:
        proc = subprocess.Popen(
            [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--protocol", "http2",
             "--http-host-header", f"localhost:{port}", "--url", f"http://127.0.0.1:{port}"],
            stdin=subprocess.DEVNULL,
            stdout=tunnel_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    deadline = time.time() + 60
    tunnel_url = None
    last_note = 0.0
    while time.time() < deadline:
        if not pid_alive(proc.pid):
            raise RuntimeError("cloudflared termino antes de publicar una URL.\n" + tail_file(TUNNEL_LOG, 25))
        tunnel_url = _cloudflared_url()
        if tunnel_url:
            break
        now = time.time()
        if now - last_note >= 10:
            log(f"  esperando la URL de cloudflared... ({int(60 - (deadline - now))} s)")
            last_note = now
        time.sleep(0.7)
    if not tunnel_url:
        terminate_pid(proc.pid, "cloudflared")
        raise RuntimeError("cloudflared no publico una URL en 60 s.\n" + tail_file(TUNNEL_LOG, 25))

    state["cloudflared_pid"] = proc.pid
    state["tunnel_url"] = tunnel_url
    write_json(STATE_PATH, state)
    log(f"Tunel Cloudflare listo: {tunnel_url}")
    return {"action": "cloudflared", "reused": False, "tunnel_url": tunnel_url, "port": port}


# ---------------------------------------------------------------------------
# status / logs / stop
# ---------------------------------------------------------------------------

def vm_resources():
    resources = {}
    try:
        memory = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                memory[key] = int(value.split()[0])
        total = memory["MemTotal"]
        available = memory["MemAvailable"]
        resources.update(ram_total=total * 1024, ram_used=(total - available) * 1024)
    except (OSError, KeyError, ValueError, IndexError):
        pass
    try:
        disk = shutil.disk_usage("/content")
        resources.update(disk_total=disk.total, disk_used=disk.used)
    except OSError:
        pass
    return resources


def action_status(params):
    gpu = None
    gpu_error = None
    try:
        gpu = detect_gpu()
    except Exception as exc:
        gpu_error = str(exc)
    state = read_json(STATE_PATH)
    if not isinstance(state, dict):
        state = {}
    cfg = state.get("config") or {}
    port = int(cfg.get("port") or params.get("port") or 8090)
    api_key = str(cfg.get("api_key") or params.get("api_key") or "")
    alive, health_status, _body = server_health(port)
    ids = served_model_ids(port, api_key) if alive else []
    return {
        **vm_resources(),
        "action": "status",
        "gpu_name": gpu["name"] if gpu else None,
        "vram_gib": round(gpu["vram_mib"] / 1024.0, 1) if gpu else None,
        "gpu_error": gpu_error,
        "temperature": gpu["temperature"] if gpu else None,
        "utilization": gpu["utilization"] if gpu else None,
        "free_gib": round(gpu["vram_free_mib"] / 1024, 2) if gpu else None,
        "server_running": bool(alive and state.get("pid") and pid_alive(state.get("pid"))),
        "health_status": health_status,
        "model_ids": ids,
        "context": served_context(port, api_key, cfg.get("context")) if alive else None,
        "server_pid": state.get("pid"),
        "cloudflared_running": bool(state.get("cloudflared_pid") and pid_alive(state.get("cloudflared_pid"))),
        "tunnel_url": state.get("tunnel_url"),
    }


def action_logs(params):
    lines = int(params.get("lines") or 80)
    log(f"===== llama-server.log (ultimas {lines} lineas) =====")
    print(tail_file(SERVER_LOG, lines), flush=True)
    if Path(TUNNEL_LOG).exists():
        log("===== cloudflared.log (ultimas 40 lineas) =====")
        print(tail_file(TUNNEL_LOG, 40), flush=True)
    return {"action": "logs", "lines": lines}


def action_stop(params):
    stop_server()
    try:
        TUNNEL_STATE.unlink(missing_ok=True)
    except OSError:
        pass
    return {"action": "stop", "stopped": True}


# ---------------------------------------------------------------------------
# Entrada
# ---------------------------------------------------------------------------

def main():
    params = globals().get("PARAMS") or {}
    action = params.get("action") or "bootstrap"
    try:
        if action == "bootstrap":
            result = action_bootstrap(params)
        elif action == "cloudflared":
            result = action_cloudflared(params)
        elif action == "status":
            result = action_status(params)
        elif action == "logs":
            result = action_logs(params)
        elif action == "stop":
            result = action_stop(params)
        else:
            raise RuntimeError(f"Accion remota desconocida: {action!r}")
        emit_result(result, ok=True)
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        message = str(exc) or exc.__class__.__name__
        # No relanzamos como SystemExit: en Jupyter/IPython eso ensucia la
        # salida con un traceback de ultratb. El orquestador detecta ok=false.
        log("ERROR: " + message.replace("\n", "\n[colab-t3] "))
        emit_result({"action": action, "error": message}, ok=False)


if __name__ == "__main__":
    main()
