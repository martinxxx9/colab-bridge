"""Perfiles estimados. Tamaños en GiB, coste de caché en KiB por token."""
import json
import re
import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote, urlparse
from urllib.request import urlopen

import backends


# Resolve filenames and sizes on demand, like a pasted Hugging Face URL.
ABIRAY_GSQ_REPO = "Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF"
ABIRAY_I1_REPO = "Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF"
EXTRA_REPOS = (
    ABIRAY_GSQ_REPO,
    ABIRAY_I1_REPO,
    "sergiogmn/Inkling-2-Mini-Cyber-GGUF",
    "rayanupc/Llama-3.2-3B-Cyber-Abliterated-GGUF",
    "mradermacher/Qwen3.5-9B-CyberSecurity-Abliterated-i1-GGUF",
    "mradermacher/GPT-OSS-Cybersecurity-20B-Merged-advanced-abliterated-GGUF",
    "mradermacher/GPT-OSS-Cybersecurity-20B-Merged-informed-abliterated-GGUF",
    "IMPERUM/Imperum-CybersecurityLLM-v1.0-GGUF",
    "unsloth/Qwen3.5-4B-GGUF",
    "unsloth/Qwen3.5-9B-GGUF",
    "unsloth/Qwen3.5-27B-GGUF",
    "unsloth/gpt-oss-20b-GGUF",
    "unsloth/Qwen3-Coder-Next-GGUF",
)

# Categorias estables: el catalogo remoto puede seguir usando etiquetas en
# espanol o ingles, pero la UI filtra y traduce por clave canonica.
CATEGORY_ALIASES = {
    "programacion": "Coding", "programación": "Coding", "coding": "Coding", "programming": "Coding",
    "razonamiento": "Reasoning", "reasoning": "Reasoning",
    "general": "General",
    "vision": "Vision", "visión": "Vision",
    "externo": "External", "external": "External",
    "todos": "All", "all": "All",
}


def normalize_category(value):
    text = str(value or "General").strip() or "General"
    return CATEGORY_ALIASES.get(text.casefold(), text)


_VISION_ARCHITECTURES = frozenset({
    "qwen2vlforconditionalgeneration", "qwen2_5_vlforconditionalgeneration",
    "qwen3vlforconditionalgeneration", "gemma3forconditionalgeneration",
    "pixtralforconditionalgeneration", "llavaforconditionalgeneration",
    "llavanextforconditionalgeneration", "idefics2forconditionalgeneration",
    "idefics3forconditionalgeneration", "internvlforconditionalgeneration",
    "minicpmvforconditionalgeneration", "mllamaforconditionalgeneration",
})


def config_vision(config, architecture="", model_type=""):
    """Vision por config.json (vision_config/vision_tower) o arquitectura VL."""
    config = config if isinstance(config, dict) else {}
    for key in ("vision_config", "vision_tower"):
        if isinstance(config.get(key), dict) or config.get(key):
            return True
    if config.get("image_token_index") is not None:
        return True
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        for key in ("vision_config", "vision_tower"):
            if isinstance(text_config.get(key), dict) or text_config.get(key):
                return True
    arch = str(architecture or ((config.get("architectures") or [""])[0]) or "").lower()
    kind = str(model_type or config.get("model_type") or "").lower()
    if arch in _VISION_ARCHITECTURES:
        return True
    if arch.endswith("forconditionalgeneration") and any(
            tag in arch for tag in ("vl", "vision", "pixtral", "llava", "gemma3", "idefics", "internvl")):
        return True
    return any(tag in kind for tag in ("_vl", "vision", "pixtral", "llava"))


def _reasoning_profile(repo, name, category, architecture="", model_type="", backend="llamacpp"):
    if backend == "vllm-mistral-fork" or repo == backends.NEMOCHONK_REPO:
        return True, "mistral"
    text = f"{repo} {name} {architecture} {model_type}".lower()
    base = f"{repo} {name}".lower()
    # GPT-OSS razona por diseno.
    if "gptoss" in text or "gpt-oss" in text or "gpt_oss" in text:
        return True, "openai_gptoss"
    # Variantes de razonamiento explicitas; la arquitectura sola no basta
    # (DeepSeek-V3, GLM-4, Qwen3-Instruct/VL/Coder no razonan).
    if "deepseek" in base and any(tag in base for tag in ("deepseek-r1", "deepseek_r1", "-r1", "_r1", " r1", "reasoner")):
        return True, "deepseek_r1"
    if "qwq" in base:
        return True, "deepseek_r1"
    if "magistral" in base:
        return True, "mistral"
    if "thinking" in base:
        if "qwen" in base:
            return True, "qwen3"
        if "glm" in base:
            return True, "glm45"
        if "deepseek" in base:
            return True, "deepseek_r1"
        return True, ""
    if "glm" in base and any(tag in base for tag in (
            "glm-4.5", "glm-4.6", "glm-4.7", "glm4.5", "glm4.6", "glm4.7", "glm-5", "glm5")):
        return True, "glm45"
    if category == "Reasoning":
        # En GGUF el catalogo ya marca el perfil; llama-server solo necesita el
        # booleano. En Safetensors exigimos una variante explicita arriba.
        if backend == "llamacpp":
            return True, "qwen3" if "qwen" in base else ""
        return False, ""
    return False, ""


def _sampling_profile(repo, name, category, architecture="", model_type="", backend="llamacpp"):
    if backend == "vllm-mistral-fork" or repo == backends.NEMOCHONK_REPO:
        return {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    if backend != "llamacpp":
        return {}  # vLLM usa el generation_config del repositorio
    text = f"{repo} {name} {architecture} {model_type}".lower()
    if "coder" in text or "qwen3-4b-instruct" in text:
        return {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
    if category == "Reasoning" or "qwen3" in text:
        return {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    if "llama-3.3" in text or "llama 3.3" in text:
        return {"temperature": 0.6, "top_p": 0.9, "top_k": 20}
    return {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


@dataclass(frozen=True)
class Model:
    name: str
    repo: str
    file: str
    category: str
    size: float
    kv: int
    limit: int
    projection: str = ""
    quant: str = ""
    # Multimotor: valores por defecto = comportamiento GGUF historico.
    format: str = "gguf"
    backend: str = "llamacpp"
    architecture: str = ""
    params_total_b: float = 0.0
    params_active_b: float = 0.0
    quant_label: str = ""
    download_gib: float = 0.0
    files: tuple = ()
    gpu_requirement: str = ""
    vision: bool = False
    note: str = ""
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    reasoning: bool = False
    reasoning_parser: str = ""

    @property
    def backend_label(self):
        motor = backends.BACKENDS.get(self.backend)
        return motor.label if motor else self.backend

    @property
    def format_label(self):
        return "Safetensors" if self.format == "safetensors" else "GGUF"

    def memory(self, context, vision=False):
        if self.format == "gguf":
            return self.size + max(2.4, self.size * .12) + context * self.kv / 1048576 + (1.2 if vision and self.projection else 0)
        # MoE: residen los parametros TOTALES aunque se activen pocos por token.
        return backends.estimate_memory_gib(self.size, self.kv, context, self.backend)

    def context(self, available, vision=False, requested=0):
        if self.projection and available < 48 and not requested and self.limit >= 32768:
            requested = 32768 if self.memory(32768, vision) <= available else 0
        if requested:
            options = [requested]
        elif self.format == "gguf":
            options = [131072, 65536, 32768, 16384, 8192, 4096]
        else:
            options = [1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096]
        budget = available if self.format == "gguf" else available * .95
        return next((n for n in options if n <= self.limit and self.memory(n, vision) <= budget), 0)

    def compatibility(self, gpu_name="", vram_gib=0, compute_capability=None, context=0):
        return backends.compatibility(self.backend, gpu_name, vram_gib,
                                      compute_capability, self.size, self.kv, context)

    def args(self, context, vision):
        alias = re.sub("[^a-z0-9]+", "-", self.name.lower()).strip("-")[:44] or "model"
        identity = self.repo + "/" + self.file + ("," + ",".join(self.files) if self.files else "")
        alias += "-" + hashlib.sha256(identity.encode()).hexdigest()[:7]
        base = ["up", "--existing", "--test-tools", "--tunnel", "ssh", "--provider", "colab",
                "--repo", self.repo, "--model-file", self.file, "--alias", alias,
                "--display-name", self.name + " · Colab", "--context", str(context),
                "--output", str(min(16384, context // 2)), "--size-gib", str(self.size)]
        sampling = []
        if self.temperature is not None:
            sampling += ["--temperature", f"{self.temperature:g}"]
        if self.top_p is not None:
            sampling += ["--top-p", f"{self.top_p:g}"]
        if self.top_k is not None:
            sampling += ["--top-k", str(self.top_k)]
        if self.min_p is not None:
            sampling += ["--min-p", f"{self.min_p:g}"]
        reasoning = (["--reasoning"] if self.reasoning else ["--no-reasoning"])
        if self.reasoning_parser:
            reasoning += ["--reasoning-parser", self.reasoning_parser]
        if self.format == "gguf":
            extra = [*(["--quant", self.quant] if self.quant else []),
                     "--context-limit", str(self.limit),
                     *sampling, *reasoning]
            if self.files:
                extra += ["--format", "gguf", "--model-files", ",".join(self.files)]
            if self.download_gib:
                extra += ["--download-gib", str(self.download_gib)]
            mmproj = (["--mmproj-file", self.projection] if vision and self.projection
                      else ["--no-mmproj"])
            return base + extra + mmproj
        # Safetensors: la cuantizacion Q4/Q6 no aplica; motor automatico ya
        # resuelto y archivos exactos a descargar en la VM.
        return base + ["--backend", self.backend, "--format", self.format,
                       "--architecture", self.architecture,
                       "--model-files", ",".join(self.files),
                       "--kv-kib", str(self.kv), "--context-limit", str(self.limit),
                       "--download-gib", str(self.download_gib or self.size),
                       *sampling, *reasoning,
                       *(["--vision"] if self.vision else []), "--no-mmproj"]


@lru_cache(maxsize=4)
def _catalog_rows(source, mtime_ns, size, inode):
    # sync_catalog replaces the file atomically. Invalidate even for same-size updates.
    return json.loads(source.read_text("utf-8-sig"))


@lru_cache(maxsize=4)
def _safetensors_rows(source, mtime_ns, size, inode):
    return json.loads(source.read_text("utf-8-sig"))


@lru_cache(maxsize=8)
def _safetensors_models(source, mtime_ns, size, inode):
    rows = _safetensors_rows(source, mtime_ns, size, inode)
    models_list = []
    for row in rows if isinstance(rows, list) else []:
        try:
            files = tuple(row["files"])
            category = normalize_category(row.get("category", "General"))
            backend = row.get("backend", "vllm")
            architecture = row.get("architecture", "")
            repo = row["repo"]
            name = row["name"]
            reasoning, parser = _reasoning_profile(repo, name, category, architecture, "", backend)
            sampling = _sampling_profile(repo, name, category, architecture, "", backend)
            models_list.append(Model(
                name, repo, files[0], category,
                float(row["size_gib"]), int(row.get("kv_kib", 128)),
                int(row.get("context", 32768)),
                format="safetensors", backend=backend,
                architecture=architecture,
                params_total_b=float(row.get("params_total_b", 0)),
                params_active_b=float(row.get("params_active_b", 0)),
                quant_label=row.get("quant", ""),
                download_gib=float(row.get("download_gib", row["size_gib"])),
                files=files, gpu_requirement=row.get("gpu_requirement", ""),
                vision=bool(row.get("vision")), note=row.get("note", ""),
                reasoning=reasoning, reasoning_parser=parser, **sampling))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return tuple(models_list)


def safetensors_catalog(path=None):
    """Catalogo Safetensors separado: catalog.json sigue siendo solo GGUF
    posicional para no romper sync_catalog ni clientes viejos."""
    source = path if path and path.is_file() else Path(__file__).with_name("catalog_safetensors.json")
    try:
        stat = source.stat()
        models_list = _safetensors_models(source, stat.st_mtime_ns, stat.st_size, stat.st_ino)
    except (OSError, ValueError):
        return
    yield from models_list


@lru_cache(maxsize=8)
def _gguf_models(quant, source, mtime_ns, size, inode):
    rows = _catalog_rows(source, mtime_ns, size, inode)
    models_list = []
    for name, repo, category, q4, q6, kv, limit, *extras in rows:
        size_gib = q4 if quant == "Q4_K_M" else q6
        if size_gib:
            projection = extras[0] if extras else ""
            file = extras[1] if len(extras) > 1 and extras[1] else (
                repo.split("/")[1].removesuffix("-GGUF") + "-" + quant + ".gguf")
            quant_label = extras[2] if len(extras) > 2 else ""
            display_quant = quant_label.split(" · ", 1)[0] if quant_label else quant
            category = normalize_category(category)
            reasoning, parser = _reasoning_profile(repo, name, category, "", "", "llamacpp")
            sampling = _sampling_profile(repo, name, category, "", "", "llamacpp")
            models_list.append(Model(
                name + " · " + display_quant, repo, file, category, size_gib, kv, limit,
                projection, quant=quant, quant_label=quant_label,
                reasoning=reasoning, reasoning_parser=parser, **sampling))
    return tuple(models_list)


def catalog(quant, path=None):
    source = path if path and path.is_file() else Path(__file__).with_name("catalog.json")
    stat = source.stat()
    yield from _gguf_models(quant, source, stat.st_mtime_ns, stat.st_size, stat.st_ino)
    # La cuantizacion Q4/Q6 solo aplica a GGUF; los Safetensors se listan
    # siempre con su cuantizacion nativa.
    yield from safetensors_catalog()


def hf_json(path):
    with urlopen("https://huggingface.co/api/models" + path, timeout=18) as response:
        return json.loads(response.read(12000000))


# Archivos que un repo Safetensors puede aportar a la inferencia. Todo lo
# demas (codigo .py, auto_map, trust_remote_code) se rechaza: nunca se
# ejecuta codigo arbitrario procedente de un repositorio.
SAFE_CONFIG_FILES = frozenset({
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
    "merges.txt", "tokenizer.model", "chat_template.jinja",
    "preprocessor_config.json", "processor_config.json",
    "params.json", "tekken.json",
})
SAFE_FILE_RE = re.compile(r"[\w.+/-]+\.(safetensors|json|txt|model|jinja)$", re.I)


def hf_file_json(repo, filename):
    url = f"https://huggingface.co/{repo}/raw/main/{filename}"
    with urlopen(url, timeout=18) as response:
        return json.loads(response.read(4000000))


def _safe_sibling(item):
    f = item.get("rfilename", "")
    size = item.get("size")
    return (isinstance(size, int) and size > 0 and isinstance(f, str)
            and not f.startswith(("/", "-", ".")) and ".." not in f
            and bool(SAFE_FILE_RE.fullmatch(f)))


GGUF_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)


def _gguf_sibling(item):
    f, size = item.get("rfilename", ""), item.get("size")
    return (isinstance(size, int) and size >= 2**20 and isinstance(f, str)
            and re.fullmatch(r"[\w.+/-]+\.gguf", f, re.I)
            and not f.startswith(("/", "-", ".")) and ".." not in f)


def _gguf_results(repo, siblings):
    items = [i for i in siblings if _gguf_sibling(i)]
    groups = {}
    standalone = []
    for item in items:
        f = item["rfilename"]
        if re.search("mmproj", f, re.I) or re.search(r"(?:^|/)dflash-", f, re.I):
            continue
        match = GGUF_SHARD_RE.fullmatch(f)
        if match:
            key = (match.group("prefix"), int(match.group("total")))
            groups.setdefault(key, []).append((int(match.group("index")), item))
        else:
            standalone.append(item)

    results = []
    for (prefix, total), shards in groups.items():
        ordered = sorted(shards, key=lambda pair: pair[0])
        if (total < 1 or len(shards) != total
                or [index for index, _ in ordered] != list(range(1, total + 1))):
            continue
        names = tuple(item["rfilename"] for _, item in ordered)
        size = sum(item["size"] for _, item in ordered)
        results.append(Model(prefix.rsplit("/", 1)[-1], repo, names[0], "Externo",
                             size / 2**30, 256, 8192, files=names,
                             download_gib=size / 2**30))

    projection = next((i["rfilename"] for i in items
                       if re.search("mmproj", i["rfilename"], re.I)), "")
    if repo == ABIRAY_GSQ_REPO:
        # Esta publicacion entrega el backbone como 00001 y la tabla PLE
        # como ngram/*.gguf. llama-server acepta ese shard por --shard,
        # sin renombrar ni ejecutar codigo del repositorio.
        ngrams = [i for i in standalone if i["rfilename"].startswith("ngram/")]
        for (prefix, total), shards in groups.items():
            if total != 2 or len(shards) != 1:
                continue
            main = next((item for index, item in shards if index == 1), None)
            if main is None:
                continue
            match = re.search(r"-((?:IQ|Q)[A-Za-z0-9_]+)-00001-of-00002\.gguf$",
                              main["rfilename"], re.I)
            quant = match.group(1) if match else "GGUF"
            for ngram in ngrams:
                ngram_name = ngram["rfilename"]
                ngram_quant = ngram_name.rsplit("/", 1)[-1].removesuffix(".gguf").rsplit("-", 1)[-1]
                names = (main["rfilename"], ngram_name)
                download = (main["size"] + ngram["size"]) / 2**30
                results.append(Model(
                    f"{prefix.rsplit('/', 1)[-1]} · {ngram_quant} engram",
                    repo, names[0], "Externo", main["size"] / 2**30, 256, 131072,
                    projection=projection, params_total_b=35, params_active_b=3,
                    quant_label=f"{quant} · GSQ-RCO uncensored/abliterated",
                    download_gib=download, files=names, vision=bool(projection),
                    note="El shard ngram se carga en RAM; se pasa como shard adicional."))

    for item in standalone:
        f = item["rfilename"]
        # Un ngram de un repo con shards es un componente, no un modelo
        # independiente; ofrecerlo como tal descargaria solo una tabla PLE.
        if groups and f.startswith("ngram/"):
            continue
        if repo == ABIRAY_I1_REPO:
            quant = f.rsplit("-", 1)[-1].removesuffix(".gguf")
            results.append(Model(f[:-5], repo, f, "Externo", item["size"] / 2**30,
                                 256, 131072, projection=projection,
                                 params_total_b=35, params_active_b=3,
                                 quant_label=quant, vision=bool(projection)))
        else:
            results.append(Model(f[:-5], repo, f, "Externo", item["size"] / 2**30, 256, 8192))
    return results


def inspect_repo(repo, data):
    """Modelos instalables de un repo HF ya consultado (GGUF y/o Safetensors).

    Un repo Safetensors con arquitectura desconocida o que exija codigo
    remoto devuelve un Model con backend vacio y la nota del motivo: la UI
    lo muestra incompatible y no se descarga nada.
    """
    siblings = [i for i in data.get("siblings", []) if isinstance(i, dict)]
    results = _gguf_results(repo, siblings)
    shards = [i for i in siblings if _safe_sibling(i)
              and i["rfilename"].lower().endswith(".safetensors")]
    if not shards:
        return results
    names = {i["rfilename"].rsplit("/", 1)[-1] for i in siblings
             if isinstance(i.get("rfilename"), str)}
    needed = [i for i in siblings if _safe_sibling(i) and (
        i["rfilename"].lower().endswith(".safetensors")
        or i["rfilename"].rsplit("/", 1)[-1] in SAFE_CONFIG_FILES
        or i["rfilename"].lower().endswith(".safetensors.index.json"))]
    files = tuple(sorted(i["rfilename"] for i in needed))
    download = sum(i["size"] for i in needed) / 2**30
    weights = sum(i["size"] for i in shards) / 2**30
    config = data.get("config") or {}
    config = dict(config) if isinstance(config, dict) else {}
    architecture = ""
    model_type = str(config.get("model_type") or "")
    archs = config.get("architectures") or []
    if archs:
        architecture = str(archs[0])

    def merge_config(raw):
        nonlocal config, architecture, model_type
        if not isinstance(raw, dict):
            return
        merged = dict(raw)
        merged.update({k: v for k, v in config.items() if v not in (None, "", [])})
        config = merged
        model_type = str(config.get("model_type") or model_type)
        architecture = str((config.get("architectures") or [architecture or ""])[0])
        if config.get("auto_map"):
            architecture = architecture or "auto_map"

    if "config.json" in names:
        family = f"{architecture} {model_type}".lower()
        wants_vision_config = any(tag in family for tag in (
            "mistral3", "vl", "vision", "gemma3", "pixtral", "llava", "internvl"))
        if not architecture or not config or (wants_vision_config and not config_vision(config, architecture, model_type)):
            try:
                # Los datos de la API pueden ser parciales (o faltar): completa
                # con config.json para vision, contexto y arquitectura.
                merge_config(hf_file_json(repo, "config.json"))
            except Exception:
                pass
    mistral_native = {"params.json", "tekken.json"} <= names
    if mistral_native:
        architecture = architecture or "MistralNative"
    backend, reason = backends.choose_backend(
        "safetensors", architecture, model_type, files, repo)
    if config.get("auto_map") or architecture == "auto_map":
        backend, reason = "", "remote-code"
    note = ""
    if not backend:
        note = ("Arquitectura no verificada para vLLM; no se simula soporte."
                if reason == "unknown-architecture" else
                "Exige codigo remoto (auto_map/trust_remote_code); rechazado por seguridad."
                if reason == "remote-code" else
                "Sin motor compatible conocido; no se simula soporte.")
    limit = 32768
    for key in ("max_position_embeddings", "max_model_len", "n_ctx"):
        value = config.get(key)
        if isinstance(value, int) and 4096 <= value <= 2097152:
            limit = value
            break
    if repo == backends.NEMOCHONK_REPO:
        return results + list(safetensors_catalog())
    vision = config_vision(config, architecture, model_type)
    category = normalize_category("Vision" if vision else "General")
    reasoning, parser = _reasoning_profile(repo, repo.split("/")[1], category, architecture,
                                           model_type, backend)
    sampling = _sampling_profile(repo, repo.split("/")[1], category, architecture,
                                 model_type, backend)
    results.append(Model(
        repo.split("/")[1], repo, files[0] if files else "", "Externo",
        round(weights, 2), 128, limit, format="safetensors", backend=backend,
        architecture=architecture or model_type, download_gib=round(download, 2),
        files=files, note=note, vision=vision,
        reasoning=reasoning, reasoning_parser=parser, **sampling))
    return results


def search(query):
    value = query.strip()
    parsed = urlparse(value)
    repo = value
    filename = ""
    if (parsed.scheme in ("http", "https")
            and parsed.netloc.lower() in ("huggingface.co", "www.huggingface.co")):
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        if len(parts) >= 2:
            repo = "/".join(parts[:2])
            if len(parts) >= 5 and parts[2] == "blob":
                filename = "/".join(parts[4:])
    else:
        for prefix in ("https://huggingface.co/", "http://huggingface.co/",
                       "huggingface.co/", "www.huggingface.co/"):
            if repo.startswith(prefix):
                repo = repo[len(prefix):]
                break
        repo = repo.strip("/")
        parts = repo.split("/")
        if len(parts) >= 5 and parts[2] == "blob":
            filename = "/".join(parts[4:])
        repo = "/".join(parts[:2])
    if "/" not in repo:
        if repo.lower().endswith(".gguf"):
            # El QLineEdit puede mostrar solo el final de una URL larga. Si
            # pegas el nombre exacto de uno de los repos nuevos, lo resolvemos
            # sin necesidad de adivinar el propietario desde el nombre.
            for candidate in (ABIRAY_GSQ_REPO, ABIRAY_I1_REPO):
                data = hf_json("/" + candidate + "?blobs=true")
                if data.get("private") or data.get("gated"):
                    continue
                if any(isinstance(i, dict) and i.get("rfilename") == repo
                       for i in data.get("siblings", [])):
                    results = inspect_repo(candidate, data)
                    return [m for m in results if m.file == repo or repo in m.files]
        hits = hf_json("?limit=18&search=" + quote(repo))
        return [r["id"] for r in hits if not r.get("private") and not r.get("gated")]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or ".." in repo:
        raise ValueError("Repositorio no válido")
    data = hf_json("/" + repo + "?blobs=true")
    if data.get("private") or data.get("gated"):
        return []
    results = inspect_repo(repo, data)
    if filename:
        results = [m for m in results if m.file == filename or filename in m.files]
    return results
