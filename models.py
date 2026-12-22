"""Perfiles estimados. Tamaños en GiB, coste de caché en KiB por token."""
import json
import math
import os
import io
import re
import hashlib
import struct
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote, urlparse, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import backends

# Hosts de Hugging Face (API, raw y CDN firmado) por los que puede redirigir
# una peticion. La autorizacion va como cabecera no redirigida.
HF_TRUSTED_HOSTS = ("huggingface.co", ".huggingface.co", "hf.co", ".hf.co")

# Si no se puede derivar la KV del modelo, margen conservador (KiB/token)
# para no ofrecer un contexto que provoque OOM.
UNKNOWN_KV_KIB = 512
# Si un catalogo antiguo no trae el tamano real del proyector mmproj, se usa
# un margen conservador explicito en vez de un 1.2 GiB silencioso.
UNKNOWN_PROJECTION_GIB = 2.0
GGUF_RANGE_BYTES = 2 * 1024 * 1024
# Presupuesto unico de VRAM para estimaciones (vLLM se lanza con 0.92 real).
MEMORY_UTILIZATION = 0.92
CONTEXT_OPTIONS = (1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096)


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
    "pixtralforconditionalgeneration", "mistral3forconditionalgeneration",
    "llama4forconditionalgeneration",
    "llavaforconditionalgeneration",
    "llavanextforconditionalgeneration", "idefics2forconditionalgeneration",
    "idefics3forconditionalgeneration", "internvlforconditionalgeneration",
    "minicpmvforconditionalgeneration", "mllamaforconditionalgeneration",
})
# model_type VL exactos (nunca coincidencias por substring).
_VISION_MODEL_TYPES = frozenset({
    "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe",
    "pixtral", "mistral3", "llama4", "llava", "llava_next",
    "idefics2", "idefics3", "internvl", "mllama", "minicpmv",
})


def _config_architecture(config):
    """Primera arquitectura de config.json solo si es una lista de cadenas."""
    archs = config.get("architectures") if isinstance(config, dict) else None
    if isinstance(archs, (list, tuple)) and archs:
        return str(archs[0] or "")
    return ""


def config_vision(config, architecture="", model_type=""):
    """Vision solo por vision_config/vision_tower no vacios, arquitectura VL
    conocida o model_type VL exacto.

    Un vision_config vacio no declara vision; preprocessor_config.json,
    processor_config.json o un sufijo generico ForConditionalGeneration
    (audio, texto, etc.) tampoco.
    """
    config = config if isinstance(config, dict) else {}
    containers = [config]
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        containers.append(text_config)
    for container in containers:
        for key in ("vision_config", "vision_tower"):
            value = container.get(key)
            if isinstance(value, dict):
                if value:
                    return True
            elif value:
                return True
    arch = str(architecture or _config_architecture(config) or "").lower()
    if arch in _VISION_ARCHITECTURES:
        return True
    kind = str(model_type or config.get("model_type") or "").strip().lower()
    return kind in _VISION_MODEL_TYPES


_REASONING_QWEN35_ARCHS = frozenset({
    "qwen3_5forcausallm", "qwen3_5moeforcausallm",
})
_REASONING_QWEN35_TYPES = frozenset({"qwen3_5", "qwen3_5_moe",
                                     "qwen3.5", "qwen3.5_moe"})
_REASONING_NEMOTRON_ARCHS = frozenset({
    "nemotronhforcausallm", "nemotronforcausallm", "cascadeforcausallm",
})
_REASONING_NEMOTRON_TYPES = frozenset({
    "nemotron_h", "nemotron", "nemotronh", "cascade3", "cascade_3",
})
_REASONING_QWEN35_TOKEN_RE = re.compile(
    r"(?:^|[/\s_-])qwen3[._]5(?:[/\s_.:-]|$)")
_DEEPSEEK_R1_RE = re.compile(
    r"(?:^|[/\s_.-])(?:deepseek[-_]?r1|deepseekr1)(?:$|[/\s_.-])")
_GLM45_TOKEN_RE = re.compile(
    r"(?:^|[/\s_.-])(?:glm[-_]?4[._]?(?:5|6|7)|glm[-_]?5)(?:$|[/\s_.-])")


def _catalog_reasoning_family(blob):
    """Familia por tokens exactos cuando no hay arquitectura/config.

    Limitacion del catalogo GGUF sin metadatos: el nombre/repo puede declarar
    una familia legitima aunque el modelo real sea otro; solo se evita que un
    substring suelto (p. ej. notqwen3) herede parser.
    """
    if _CASCADE3_RE.search(blob):
        return "nemotron"
    if _REASONING_QWEN35_TOKEN_RE.search(blob):
        return "qwen3_5"
    if _QWEN3_FAMILY_RE.search(blob):
        return "qwen3"
    if _QWEN2_FAMILY_RE.search(blob):
        return "qwen2"
    if re.search(r"(?:^|[/\s_-])deepseek(?:$|[/\s_.-])", blob):
        return "deepseek"
    if re.search(r"(?:^|[/\s_-])glm4?(?:$|[/\s_.-])", blob):
        return "glm4"
    if re.search(r"(?:^|[/\s_-])gpt[-_]?oss(?:$|[/\s_.-])", blob):
        return "gptoss"
    if re.search(r"(?:^|[/\s_-])llama(?:$|[/\s_.-])", blob):
        return "llama"
    if re.search(r"(?:^|[/\s_-])(?:mistral|magistral|pixtral)(?:$|[/\s_.-])", blob):
        return "mistral"
    return "other"


def _reasoning_family(arch, kind, blob):
    # Tokens de variante 3.5/Cascade 3 en repo/nombre prevalecen sobre una
    # arquitectura/model_type Qwen3 generica para no heredar parser qwen3.
    if _REASONING_QWEN35_TOKEN_RE.search(blob):
        return "qwen3_5"
    if _CASCADE3_RE.search(blob):
        return "nemotron"
    if arch or kind:
        if arch in _REASONING_QWEN35_ARCHS or kind in _REASONING_QWEN35_TYPES:
            return "qwen3_5"
        if arch in _REASONING_NEMOTRON_ARCHS or kind in _REASONING_NEMOTRON_TYPES:
            return "nemotron"
        if arch in _DEEPSEEK_ARCHS or kind in _DEEPSEEK_TYPES:
            return "deepseek"
        if arch in _QWEN3_ARCHS or kind in _QWEN3_TYPES:
            return "qwen3"
        if arch in _QWEN2_ARCHS or kind in _QWEN2_TYPES:
            return "qwen2"
        if arch in _SAMPLING_LLAMA_ARCHS or kind == "llama":
            return "llama"
        if arch in _GLM_ARCHS or kind in _GLM_TYPES:
            return "glm4"
        if arch in _MISTRAL_ARCHS or kind in _MISTRAL_TYPES:
            return "mistral"
        if arch in _GPTOSS_ARCHS or kind in _GPTOSS_TYPES:
            return "gptoss"
        return "other"
    return _catalog_reasoning_family(blob)


def _reasoning_profile(repo, name, category, architecture="", model_type="", backend="llamacpp"):
    if backend == "vllm-mistral-fork" or repo == backends.NEMOCHONK_REPO:
        return True, "mistral"
    arch = str(architecture or "").strip().lower()
    kind = str(model_type or "").strip().lower()
    blob = f"{repo} {name}".lower()
    family = _reasoning_family(arch, kind, blob)
    # GPT-OSS razona por diseno.
    if family == "gptoss":
        return True, "openai_gptoss"
    # DeepSeek-R1 y sus destilados Qwen/Llama usan deepseek_r1; DeepSeek-V3,
    # GLM-4, Qwen3-Instruct o Qwen3.5-Thinking no heredan parser por substring.
    if family in ("deepseek", "qwen2", "qwen3", "llama"):
        if _DEEPSEEK_R1_RE.search(blob) or (
                family == "deepseek" and any(tag in blob for tag in (
                    "deepseek-r1", "deepseek_r1", "-r1", "_r1", " r1", "reasoner"))):
            return True, "deepseek_r1"
    if family in ("qwen2", "qwen3") and "qwq" in blob:
        return True, "deepseek_r1"
    if family == "mistral" and "magistral" in blob:
        return True, "mistral"
    if "thinking" in blob:
        if family == "qwen3":
            return True, "qwen3"
        if family == "qwen3_5":
            return True, ""
        if family == "glm4":
            return True, "glm45"
        if family == "deepseek":
            return True, "deepseek_r1"
        if family == "nemotron":
            return True, ""
        return False, ""
    if family == "glm4":
        if _GLM45_TOKEN_RE.search(blob) or any(tag in blob for tag in (
                "glm-4.5", "glm-4.6", "glm-4.7", "glm4.5", "glm4.6", "glm4.7",
                "glm-5", "glm5")):
            return True, "glm45"
        return False, ""
    if category == "Reasoning":
        # En GGUF el catalogo ya marca el perfil; llama-server solo necesita el
        # booleano. En Safetensors exigimos una variante explicita arriba.
        if backend == "llamacpp":
            return True, ("qwen3" if family == "qwen3" else "")
        return False, ""
    return False, ""


_SAMPLING_QWEN_ARCHS = frozenset({
    "qwen2forcausallm", "qwen2moeforcausallm", "qwen2vlforconditionalgeneration",
    "qwen2_5_vlforconditionalgeneration", "qwen3forcausallm", "qwen3moeforcausallm",
    "qwen3vlforconditionalgeneration", "qwen3vlmoeforconditionalgeneration",
    "qwen3_5forcausallm", "qwen3_5moeforcausallm",
})
_SAMPLING_QWEN_TYPES = frozenset({
    "qwen2", "qwen2_moe", "qwen2_vl", "qwen2_5_vl", "qwen3", "qwen3_moe",
    "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe",
})
_SAMPLING_QWEN2_ARCHS = frozenset({
    "qwen2forcausallm", "qwen2moeforcausallm", "qwen2vlforconditionalgeneration",
    "qwen2_5_vlforconditionalgeneration",
})
_SAMPLING_QWEN2_TYPES = frozenset({"qwen2", "qwen2_moe", "qwen2_vl", "qwen2_5_vl"})
_SAMPLING_QWEN3_ARCHS = _SAMPLING_QWEN_ARCHS - _SAMPLING_QWEN2_ARCHS
_SAMPLING_QWEN3_TYPES = _SAMPLING_QWEN_TYPES - _SAMPLING_QWEN2_TYPES
_SAMPLING_LLAMA_ARCHS = frozenset({"llamaforcausallm"})
_SAMPLING_NEMOTRON_ARCHS = frozenset({"nemotronhforcausallm", "nemotronforcausallm"})
_SAMPLING_NEMOTRON_TYPES = frozenset({"nemotron_h", "nemotron", "nemotronh"})
_SAMPLING_MUSE_GLIMMER_TYPES = frozenset({"muse-glimmer", "muse_glimmer"})
_MUSE_GLIMMER_RE = re.compile(r"(?:^|[/\s_-])muse[-_ ]?glimmer(?:[/\s_.:-]|$)")
_QWEN3_FAMILY_RE = re.compile(
    r"(?:^|[/\s_-])qwen3(?:\.[0-9]+)?(?:[/\s_.:-]|$)")
_QWEN2_FAMILY_RE = re.compile(
    r"(?:^|[/\s_-])qwen2(?:\.[0-9]+)?(?:[/\s_.:-]|$)")
_LLAMA33_RE = re.compile(r"(?:^|[/\s_-])llama[-_ ]?3\.3(?:[/\s_.:-]|$)")
_CODER_RE = re.compile(r"(?:^|[/\s_.-])coder(?:[/\s_.-]|$)")
_QWEN3_4B_INSTRUCT_RE = re.compile(
    r"(?:^|[/\s_-])qwen3[-_ ]4b[-_ ]instruct(?:[/\s_.-]|$)")
_CASCADE3_RE = re.compile(
    r"(?:^|[/\s_-])(?:nemotron[-_ ]labs[-_ ])?cascade[-_ ]?3(?:[/\s_.-]|$)")
_DEEPSEEK_ARCHS = frozenset({
    "deepseekv2forcausallm", "deepseekv3forcausallm", "deepseekv32forcausallm",
})
_DEEPSEEK_TYPES = frozenset({"deepseek_v2", "deepseek_v3", "deepseek_v32"})
_QWEN3_ARCHS = _SAMPLING_QWEN3_ARCHS
_QWEN3_TYPES = frozenset({"qwen3", "qwen3_moe", "qwen3_vl", "qwen3_vl_moe"})
_QWEN2_ARCHS = _SAMPLING_QWEN2_ARCHS
_QWEN2_TYPES = _SAMPLING_QWEN2_TYPES
_GLM_ARCHS = frozenset({"glm4forcausallm"})
_GLM_TYPES = frozenset({"glm4"})
_MISTRAL_ARCHS = frozenset({
    "mistralforcausallm", "mistral3forcausallm",
    "pixtralforconditionalgeneration",
})
_MISTRAL_TYPES = frozenset({"mistral", "mistral3", "pixtral"})
_GPTOSS_ARCHS = frozenset({"gptossforcausallm"})
_GPTOSS_TYPES = frozenset({"gpt_oss"})


def _sampling_profile(repo, name, category, architecture="", model_type="", backend="llamacpp"):
    if backend == "vllm-mistral-fork" or repo == backends.NEMOCHONK_REPO:
        return {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    if backend != "llamacpp":
        return {}  # vLLM usa el generation_config del repositorio
    arch = str(architecture or "").strip().lower()
    kind = str(model_type or "").strip().lower()
    blob = f"{repo} {name}".lower()
    family = None
    if arch or kind:
        # Con arquitectura/model_type, la familia es exacta (nunca substring)
        # y el repo solo desempata variante/version dentro de esa familia.
        if arch in _SAMPLING_NEMOTRON_ARCHS or kind in _SAMPLING_NEMOTRON_TYPES:
            family = "nemotron"
        elif arch in _SAMPLING_MUSE_GLIMMER_TYPES or kind in _SAMPLING_MUSE_GLIMMER_TYPES:
            family = "muse_glimmer"
        elif arch in _SAMPLING_QWEN3_ARCHS or kind in _SAMPLING_QWEN3_TYPES:
            family = "qwen3"
        elif arch in _SAMPLING_QWEN2_ARCHS or kind in _SAMPLING_QWEN2_TYPES:
            family = "qwen2"
        elif arch in _SAMPLING_LLAMA_ARCHS or kind == "llama":
            family = "llama"
        else:
            family = "other"
    else:
        # Catalogo GGUF curado: no trae arquitectura/model_type, asi que se
        # exige el nombre de familia como token exacto (nunca substring). Es
        # una limitacion conocida: un nombre/repo de familia legitima con otro
        # modelo real no se puede desmentir sin metadatos; los modelos externos
        # con config/metadatos usan la rama exacta de arriba.
        if _CASCADE3_RE.search(blob):
            family = "nemotron"
        elif _MUSE_GLIMMER_RE.search(blob):
            family = "muse_glimmer"
        elif _QWEN3_FAMILY_RE.search(blob):
            family = "qwen3"
        elif _QWEN2_FAMILY_RE.search(blob):
            family = "qwen2"
        elif _LLAMA33_RE.search(blob):
            family = "llama"
    if family == "nemotron":
        # Defaults publicados por NVIDIA/Jpluethe: top_k desactivado (0).
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 0}
    if family == "muse_glimmer":
        # Defaults publicados por Meta/sergiogmn y en la cabecera GGUF.
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    if family in ("qwen3", "qwen2") and _CODER_RE.search(blob):
        return {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
    if family == "qwen3" and _QWEN3_4B_INSTRUCT_RE.search(blob):
        return {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
    if family == "qwen3" or category == "Reasoning":
        return {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    if family == "llama" and _LLAMA33_RE.search(blob):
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
    # Tamano real del proyector mmproj (GiB) y campos de ficha/licencia.
    projection_gib: float = 0.0
    license: str = ""
    gated: bool = False
    requires_offload: bool = False
    kv_known: bool = True
    # Manifiesto por archivo (mismo orden que files) para verificar en la VM.
    file_sizes: tuple = ()
    file_hashes: tuple = ()
    # Desglose opcional de KV para modelos con capas sliding-window/hibridas.
    kv_full: int = 0
    kv_sliding: int = 0
    kv_window: int = 0
    # model_type de config.json / metadatos GGUF (viaja hasta el agente).
    model_type: str = ""

    @property
    def backend_label(self):
        motor = backends.BACKENDS.get(self.backend)
        return motor.label if motor else self.backend

    @property
    def format_label(self):
        return "Safetensors" if self.format == "safetensors" else "GGUF"

    def _kv_total_kib(self, context):
        context = max(0, int(context or 0))
        if self.kv_window and self.kv_sliding:
            return (self.kv_full * context
                    + self.kv_sliding * min(context, self.kv_window))
        return self.kv * context

    def _projection_memory(self):
        return self.projection_gib if self.projection_gib > 0 else UNKNOWN_PROJECTION_GIB

    def _offload_budget(self, available, ram_gib=0.0):
        vram = float(available or 0)
        ram = float(ram_gib or 0)
        if self.format == "gguf" and vram > 0 and ram > 0:
            return vram * MEMORY_UTILIZATION + ram * 0.75
        return 0.0

    def memory(self, context, vision=False, kv_cache="f16"):
        if self.format == "gguf":
            kv_gib = self._kv_total_kib(context) / 1048576 * backends.kv_cache_factor(kv_cache)
            return (self.size + max(2.4, self.size * .12)
                    + kv_gib
                    + (self._projection_memory() if vision and self.projection else 0))
        # MoE: residen los parametros TOTALES aunque se activen pocos por token.
        context_value = max(0, int(context or 0))
        kv_per_token = (self._kv_total_kib(context_value) / context_value
                        if context_value else 0)
        return backends.estimate_memory_gib(
            self.size, kv_per_token, context_value, self.backend,
            vision=bool(vision and self.vision), kv_cache=kv_cache)

    def context(self, available, vision=False, requested=0, kv_cache="f16", ram_gib=0.0):
        if requested:
            options = [int(requested)]
        else:
            options = list(CONTEXT_OPTIONS)
        if self.requires_offload:
            budget = self._offload_budget(available, ram_gib)
            if budget <= 0:
                return 0
            return next((n for n in options if n <= self.limit and self.memory(n, vision, kv_cache) <= budget), 0)
        budget = available * MEMORY_UTILIZATION
        return next((n for n in options if n <= self.limit and self.memory(n, vision, kv_cache) <= budget), 0)

    def compatibility(self, gpu_name="", vram_gib=0, compute_capability=None, context=0,
                      vision=False, kv_cache="f16", ram_gib=0.0):
        if self.requires_offload:
            budget = self._offload_budget(vram_gib, ram_gib)
            if budget > 0 and budget >= self.memory(4096, vision, kv_cache):
                return "limited", "cpu-offload"
            return "incompatible", "requires-offload"
        # Primero valida motor/arquitectura/minimo de VRAM; la memoria se juzga
        # con self.memory() para compartir KV sliding, mmproj y presupuesto 0.92.
        state, reason = backends.compatibility(self.backend, gpu_name, vram_gib,
                                               compute_capability, 0, 0, 0, kv_cache=kv_cache)
        if state == "incompatible":
            return state, reason
        vram = float(vram_gib or 0)
        size = float(self.size or 0)
        if vram and size:
            budget = vram * MEMORY_UTILIZATION
            needed = self.memory(context, vision, kv_cache)
            if needed > budget:
                floor = self.memory(4096, vision, kv_cache)
                return ("limited", "reduce-context") if floor <= budget else ("incompatible", "vram")
        return state, reason

    def args(self, context, vision, kv_cache="f16"):
        alias = re.sub("[^a-z0-9]+", "-", self.name.lower()).strip("-")[:44] or "model"
        identity = self.repo + "/" + self.file + ("," + ",".join(self.files) if self.files else "")
        alias += "-" + hashlib.sha256(identity.encode()).hexdigest()[:7]
        base = ["up", "--existing", "--test-tools", "--tunnel", "ssh", "--provider", "colab",
                "--repo", self.repo, "--model-file", self.file, "--alias", alias,
                "--display-name", self.name + " · Colab", "--context", str(context),
                "--output", str(min(16384, context // 2)), "--size-gib", str(self.size)]
        if self.gated:
            base.append("--needs-hf-token")
        sampling = []
        if self.temperature is not None:
            sampling += ["--temperature", f"{self.temperature:g}"]
        if self.top_p is not None:
            sampling += ["--top-p", f"{self.top_p:g}"]
        if self.top_k is not None:
            sampling += ["--top-k", str(self.top_k)]
        if self.min_p is not None:
            sampling += ["--min-p", f"{self.min_p:g}"]
        sliding = (["--kv-full-kib", str(self.kv_full),
                    "--kv-sliding-kib", str(self.kv_sliding),
                    "--kv-window", str(self.kv_window)]
                   if self.kv_window and self.kv_sliding else [])
        reasoning = (["--reasoning"] if self.reasoning else ["--no-reasoning"])
        if self.reasoning_parser:
            reasoning += ["--reasoning-parser", self.reasoning_parser]
        kv_arg = ["--kv-kib", str(self.kv)] if self.kv_known else ["--kv-unknown"]
        kv_mode = str(kv_cache or "f16").strip().lower()
        if self.format == "gguf":
            extra = [*(["--quant", self.quant] if self.quant else []),
                     *kv_arg, *sliding,
                     # Explicito siempre: `up` hereda del estado lo que no se indica.
                     "--kv-cache", kv_mode if kv_mode in ("f16", "q8_0", "q4_0") else "auto",
                     "--cpu-offload" if self.requires_offload else "--no-cpu-offload",
                     *(["--projection-gib", f"{self._projection_memory():g}"]
                       if vision and self.projection else []),
                     "--context-limit", str(self.limit),
                     *sampling, *reasoning]
            if self.model_type:
                extra += ["--model-type", self.model_type]
            if self.files:
                extra += ["--format", "gguf", "--model-files", ",".join(self.files)]
            expected_manifest = len(self.files) if self.files else 1
            if len(self.file_sizes) == expected_manifest:
                extra += ["--model-sizes", ",".join(str(int(n)) for n in self.file_sizes)]
            if len(self.file_hashes) == expected_manifest:
                extra += ["--model-hashes", ",".join(str(h or "") for h in self.file_hashes)]
            download = self.download_gib or self.size
            if vision and self.projection:
                download += self._projection_memory()
            if self.download_gib or (vision and self.projection):
                extra += ["--download-gib", str(round(download, 2))]
            mmproj = (["--mmproj-file", self.projection] if vision and self.projection
                      else ["--no-mmproj"])
            return base + extra + mmproj
        # Safetensors: la cuantizacion Q4/Q6 no aplica; motor automatico ya
        # resuelto y archivos exactos a descargar en la VM.
        extra = ["--backend", self.backend, "--format", self.format,
                 "--architecture", str(self.architecture or ""),
                 *(["--model-type", self.model_type] if self.model_type else []),
                 "--model-files", ",".join(self.files),
                 *kv_arg, *sliding,
                 "--kv-cache", kv_mode if kv_mode == "fp8" else "auto",
                 "--context-limit", str(self.limit),
                 "--download-gib", str(self.download_gib or self.size),
                 *sampling, *reasoning,
                 "--no-cpu-offload",
                 "--vision" if vision and self.vision else "--no-vision", "--no-mmproj"]
        if self.file_sizes:
            extra += ["--model-sizes", ",".join(str(int(n)) for n in self.file_sizes)]
        if self.file_hashes:
            extra += ["--model-hashes", ",".join(str(h or "") for h in self.file_hashes)]
        return base + extra


@lru_cache(maxsize=4)
def _catalog_rows(source, mtime_ns, size, inode):
    # sync_catalog replaces the file atomically. Invalidate even for same-size updates.
    return json.loads(source.read_text("utf-8-sig"))


@lru_cache(maxsize=4)
def _safetensors_rows(source, mtime_ns, size, inode):
    return json.loads(source.read_text("utf-8-sig"))


@lru_cache(maxsize=8)
def _safetensors_models(source, mtime_ns, size, inode):
    raw_rows = _safetensors_rows(source, mtime_ns, size, inode)
    rows, problems = filter_safetensors_rows(raw_rows)
    for problem in problems:
        warnings.warn("catalogo Safetensors: " + problem, RuntimeWarning, stacklevel=2)
    if not rows:
        return None
    models_list = []
    for row in rows:
        try:
            files = tuple(row["files"])
            if not files:
                continue
            category = normalize_category(row.get("category", "General"))
            backend = row.get("backend", "vllm")
            architecture = str(row.get("architecture") or "")
            model_type = str(row.get("model_type") or "")
            repo = row["repo"]
            name = row["name"]
            reasoning, parser = _reasoning_profile(repo, name, category, architecture,
                                                   model_type, backend)
            sampling = _sampling_profile(repo, name, category, architecture,
                                         model_type, backend)
            file_sizes = tuple(int(n) for n in (row.get("file_sizes") or ()))
            file_hashes = tuple(str(h or "").lower() for h in (row.get("file_hashes") or ()))
            models_list.append(Model(
                name, repo, files[0], category,
                float(row["size_gib"]), int(row["kv_kib"]),
                int(row.get("context", 32768)),
                format="safetensors", backend=backend,
                architecture=architecture, model_type=model_type,
                params_total_b=float(row.get("params_total_b", 0)),
                params_active_b=float(row.get("params_active_b", 0)),
                quant_label=str(row.get("quant") or ""),
                download_gib=float(row.get("download_gib", row["size_gib"])),
                files=files, gpu_requirement=str(row.get("gpu_requirement") or ""),
                vision=bool(row.get("vision")), note=str(row.get("note") or ""),
                license=str(row.get("license") or ""),
                gated=bool(row.get("gated")),
                requires_offload=bool(row.get("requires_offload", False)),
                file_sizes=file_sizes, file_hashes=file_hashes,
                reasoning=reasoning, reasoning_parser=parser, **sampling))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return tuple(models_list)


def _load_json_list(paths):
    for source in paths:
        if not source.is_file():
            continue
        try:
            stat = source.stat()
            rows = _catalog_rows(source, stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except (OSError, ValueError, UnicodeError):
            continue
        if isinstance(rows, list):
            return rows
    return []


def _bundled(name):
    return Path(__file__).with_name(name)


def safetensors_catalog(path=None):
    """Catalogo Safetensors separado: catalog.json sigue siendo solo GGUF
    posicional para no romper sync_catalog ni clientes viejos."""
    bundled = _bundled("catalog_safetensors.json")
    source = Path(path) if path is not None else bundled
    models_list = None
    external_failed = False
    if source != bundled:
        try:
            stat = source.stat()
            models_list = _safetensors_models(
                source, stat.st_mtime_ns, stat.st_size, stat.st_ino)
            external_failed = models_list is None
        except (OSError, ValueError, UnicodeError):
            models_list = None
            external_failed = source.is_file()
    if models_list is None:
        if external_failed:
            warnings.warn("catalogo Safetensors externo no valido; se usa el empaquetado",
                          RuntimeWarning, stacklevel=2)
        try:
            stat = bundled.stat()
            models_list = _safetensors_models(
                bundled, stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except (OSError, ValueError, UnicodeError):
            models_list = None
    yield from models_list or ()


def _gguf_model(row, quant):
    if not isinstance(row, list) or not 7 <= len(row) <= 14:
        return None
    name, repo, category, q4, q6, kv, limit, *extras = row
    if not (isinstance(name, str) and isinstance(repo, str) and isinstance(category, str)
            and type(kv) is int and type(limit) is int):
        return None
    file_field = extras[1] if len(extras) > 1 and isinstance(extras[1], str) else ""
    quant_label = extras[2] if len(extras) > 2 and isinstance(extras[2], str) else ""
    display_quant = quant_label.split(" · ", 1)[0] if quant_label else quant
    native_quant = bool(file_field and q6 is None)
    if quant == "Q4_K_M":
        size = q4
    elif q6 is not None:
        size = q6
    elif native_quant and quant == "Q6_K":
        # Quant nativa sin Q6_K: se muestra con su etiqueta real en vez de
        # desaparecer de la lista. El quant del perfil es el real, no Q6_K.
        size = q4
    else:
        return None
    if type(size) not in (int, float) or size <= 0:
        return None
    projection = extras[0] if len(extras) > 0 and isinstance(extras[0], str) else ""
    parts = [p for p in file_field.split(",") if p] if file_field else []
    if not parts:
        parts = [repo.split("/")[-1].removesuffix("-GGUF") + "-" + quant + ".gguf"]
    file = parts[0]
    files = tuple(parts) if len(parts) > 1 else ()
    projection_gib = extras[3] if len(extras) > 3 and type(extras[3]) in (int, float) else 0.0
    license_id = extras[4] if len(extras) > 4 and isinstance(extras[4], str) else ""
    gated = bool(extras[5]) if len(extras) > 5 and extras[5] else False
    requires_offload = bool(extras[6]) if len(extras) > 6 and extras[6] else False
    model_quant = (display_quant or "") if native_quant else quant
    category = normalize_category(category)
    reasoning, parser = _reasoning_profile(repo, name, category, "", "", "llamacpp")
    sampling = _sampling_profile(repo, name, category, "", "", "llamacpp")
    return Model(name + " · " + display_quant, repo, file, category, size, kv, limit,
                 projection, quant=model_quant, quant_label=quant_label,
                 download_gib=0.0, files=files,
                 projection_gib=float(projection_gib or 0), license=license_id,
                 gated=gated, requires_offload=requires_offload,
                 reasoning=reasoning, reasoning_parser=parser, **sampling)


@lru_cache(maxsize=8)
def _gguf_models(quant, source, mtime_ns, size, inode):
    raw_rows = _catalog_rows(source, mtime_ns, size, inode)
    rows, problems = filter_gguf_rows(raw_rows)
    for problem in problems:
        warnings.warn("catalogo GGUF: " + problem, RuntimeWarning, stacklevel=2)
    if not rows:
        return None
    models_list = []
    for row in rows:
        try:
            model = _gguf_model(row, quant)
        except (TypeError, ValueError, IndexError, AttributeError):
            continue
        if model is not None:
            models_list.append(model)
    return tuple(models_list)


def catalog(quant, path=None):
    bundled = _bundled("catalog.json")
    source = Path(path) if path else bundled
    models_list = None
    external_failed = False
    if source != bundled:
        try:
            stat = source.stat()
            models_list = _gguf_models(quant, source, stat.st_mtime_ns, stat.st_size, stat.st_ino)
            external_failed = models_list is None
        except (OSError, ValueError, UnicodeError):
            models_list = None
            external_failed = source.is_file()
    if models_list is None:
        if external_failed:
            warnings.warn("catalogo GGUF externo no valido; se usa el empaquetado",
                          RuntimeWarning, stacklevel=2)
        try:
            stat = bundled.stat()
            models_list = _gguf_models(quant, bundled, stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except (OSError, ValueError, UnicodeError):
            models_list = None
    yield from models_list or ()
    # La cuantizacion Q4/Q6 solo aplica a GGUF; los Safetensors se listan
    # siempre con su cuantizacion nativa (del catalogo sincronizado o del empaquetado).
    st_path = Path(path).with_name("catalog_safetensors.json") if path else None
    yield from safetensors_catalog(st_path)


def hf_json(path):
    with _hf_open("https://huggingface.co/api/models" + path, 18) as response:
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


def _safe_model_filename(value):
    return (isinstance(value, str) and 0 < len(value) <= 300
            and not value.startswith(("/", "-", ".")) and ".." not in value
            and "\\" not in value)


_GGUF_FILE_RE = re.compile(r"[\w.+/-]+\.gguf$", re.I)
_REPO_GGUF_RE = re.compile(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+-GGUF")
_REPO_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _finite_number(value, low=0.0, high=1024.0):
    return (type(value) in (int, float) and math.isfinite(value)
            and low <= value < high)


def valid_gguf_row(row):
    """Valida una fila posicional de catalog.json (usada al cargar y al sincronizar)."""
    if not isinstance(row, list) or not 7 <= len(row) <= 14:
        return False
    name, repo, kind, q4, q6, kv, limit, *extra = row
    if not (isinstance(name, str) and 0 < len(name) <= 90
            and isinstance(kind, str) and 0 < len(kind) <= 40
            and isinstance(repo, str) and ".." not in repo
            and _REPO_GGUF_RE.fullmatch(repo)
            and _finite_number(q4, 0.0, 1024.0) and q4 > 0
            and (q6 is None or (_finite_number(q6, 0.0, 1024.0) and q6 > q4))
            and type(kv) is int and 0 < kv <= 4096
            and type(limit) is int and 4096 <= limit <= 1048576):
        return False
    projection = extra[0] if len(extra) > 0 else ""
    if projection not in ("", None) and not (
            _safe_model_filename(projection) and _GGUF_FILE_RE.fullmatch(projection)):
        return False
    files = extra[1] if len(extra) > 1 else ""
    if files not in ("", None):
        if not isinstance(files, str) or len(files) > 1200 or not all(
                _safe_model_filename(part) and _GGUF_FILE_RE.fullmatch(part)
                for part in files.split(",")):
            return False
        parts = files.split(",")
        # Un conjunto de shards debe estar completo, ordenado y sin duplicados.
        if len(set(parts)) != len(parts):
            return False
        shards = [(part, GGUF_SHARD_RE.fullmatch(part)) for part in parts]
        if any(match is not None for _part, match in shards):
            if not all(match is not None for _part, match in shards):
                return False
            prefix = shards[0][1].group("prefix")
            total = int(shards[0][1].group("total"))
            if total < 1 or len(shards) != total:
                return False
            if any(match.group("prefix") != prefix or int(match.group("total")) != total
                   for _part, match in shards):
                return False
            if [int(match.group("index")) for _part, match in shards] != list(range(1, total + 1)):
                return False
    # Un archivo explicito no puede declarar a la vez una columna q6 distinta:
    # al elegir Q6_K se ofreceria el tamano q6 con el archivo explicito.
    if q6 is not None and files not in ("", None):
        return False
    label = extra[2] if len(extra) > 2 else ""
    if label not in ("", None) and not (isinstance(label, str) and len(label) <= 160):
        return False
    projection_gib = extra[3] if len(extra) > 3 else None
    if projection_gib is not None and not _finite_number(projection_gib, 0.0, 1024.0):
        return False
    license_id = extra[4] if len(extra) > 4 else None
    if license_id is not None and not (isinstance(license_id, str) and len(license_id) <= 120):
        return False
    gated = extra[5] if len(extra) > 5 else None
    if gated is not None and not (isinstance(gated, bool) or gated in ("auto", "manual")):
        return False
    requires_offload = extra[6] if len(extra) > 6 else None
    if requires_offload is not None and not isinstance(requires_offload, bool):
        return False
    return True


def _gguf_row_key(row):
    """Identidad de una fila GGUF: nombre visible y (repo, archivos) posibles.

    Sin archivos explicitos la fila puede usarse como Q4_K_M y, si declara q6,
    tambien como Q6_K; se incluyen ambos nombres derivados para detectar
    choques con filas que si los declaren.
    """
    name, repo, _kind, _q4, q6, _kv, _limit, *extra = row
    file_field = extra[1] if len(extra) > 1 and isinstance(extra[1], str) else ""
    parts = tuple(part for part in file_field.split(",") if part)
    if parts:
        identities = frozenset({(repo.casefold(), parts)})
    else:
        base = repo.split("/")[-1].removesuffix("-GGUF")
        files = [(base + "-Q4_K_M.gguf",)]
        if q6 is not None:
            files.append((base + "-Q6_K.gguf",))
        identities = frozenset((repo.casefold(), files_item) for files_item in files)
    return name.strip().casefold(), identities


def _safetensors_row_key(row):
    return (str(row.get("name", "")).strip().casefold(),
            frozenset({(str(row.get("repo", "")).casefold(), tuple(row.get("files") or ()))}))


def _rows_coherent(rows, key):
    names, identities = set(), set()
    for row in rows:
        name, row_identities = key(row)
        if name in names or any(identity in identities for identity in row_identities):
            return False
        names.add(name)
        identities.update(row_identities)
    return True


def valid_gguf_rows(rows):
    return (isinstance(rows, list) and 1 <= len(rows) <= 100
            and all(valid_gguf_row(row) for row in rows)
            and _rows_coherent(rows, _gguf_row_key))


def _filter_rows(rows, validator, key):
    """-> (filas validas y sin duplicados, avisos por fila saltada)."""
    if not isinstance(rows, list) or not rows:
        return [], ["el catalogo no es una lista o esta vacio"]
    if len(rows) > 100:
        return [], [f"demasiadas filas ({len(rows)} > 100)"]
    good, problems = [], []
    names, identities = set(), set()
    for index, row in enumerate(rows, 1):
        if not validator(row):
            problems.append(f"fila {index}: no valida o incoherente")
            continue
        name, row_identities = key(row)
        if name in names or any(identity in identities for identity in row_identities):
            problems.append(f"fila {index}: duplicada")
            continue
        names.add(name)
        identities.update(row_identities)
        good.append(row)
    return good, problems


def filter_gguf_rows(rows):
    """Descarta filas GGUF invalidas o duplicadas y devuelve (filas, avisos)."""
    return _filter_rows(rows, valid_gguf_row, _gguf_row_key)


def filter_safetensors_rows(rows):
    """Descarta filas Safetensors invalidas o duplicadas y devuelve (filas, avisos)."""
    return _filter_rows(rows, valid_safetensors_row, _safetensors_row_key)


_SAFE_ST_BACKENDS = frozenset(
    key for key, motor in backends.BACKENDS.items() if motor.format == "safetensors")


def valid_safetensors_row(row):
    """Valida una fila de catalog_safetensors.json (cargar == sincronizar)."""
    if not isinstance(row, dict):
        return False
    name, repo, files = row.get("name"), row.get("repo"), row.get("files")
    if not (isinstance(name, str) and 0 < len(name) <= 120
            and isinstance(repo, str) and ".." not in repo
            and _REPO_RE.fullmatch(repo)
            and isinstance(files, list) and 1 <= len(files) <= 200
            and all(_safe_model_filename(f) and SAFE_FILE_RE.fullmatch(f) for f in files)
            and len(set(files)) == len(files)
            and any(f.lower().endswith(".safetensors") for f in files)
            and _finite_number(row.get("size_gib"), 0.0, 4096.0)
            and row.get("size_gib") > 0):
        return False
    if "download_gib" in row and not (
            _finite_number(row.get("download_gib"), 0.0, 10000.0)
            and row.get("download_gib") > 0):
        return False
    # kv_kib debe venir explicito: no se asume un 128 optimista por omision.
    if "kv_kib" not in row:
        return False
    kv = row.get("kv_kib")
    context = row.get("context", 32768)
    if not (type(kv) is int and 0 < kv <= 4096
            and type(context) is int and 4096 <= context <= 2097152):
        return False
    backend = row.get("backend", "vllm")
    if not (isinstance(backend, str) and backend in _SAFE_ST_BACKENDS):
        return False
    for key in ("architecture", "model_type", "category", "quant",
                "gpu_requirement", "note", "license"):
        value = row.get(key, "")
        if value is not None and not (isinstance(value, str) and len(value) <= 400):
            return False
    for key in ("params_total_b", "params_active_b"):
        value = row.get(key, 0)
        if not _finite_number(value, 0.0, 10000.0):
            return False
    for key in ("vision", "requires_offload"):
        if key in row and not isinstance(row[key], bool):
            return False
    gated = row.get("gated")
    if gated is not None and not (isinstance(gated, bool) or gated in ("auto", "manual")):
        return False
    if "format" in row and row["format"] != "safetensors":
        return False
    for key, check in (("file_sizes", lambda n: type(n) is int and 0 < n < 10**15),
                       ("file_hashes", lambda h: isinstance(h, str)
                        and (h == "" or _SHA256_RE.fullmatch(h)))):
        values = row.get(key)
        if values is not None:
            if (not isinstance(values, list) or len(values) != len(files)
                    or not all(check(value) for value in values)):
                return False
    # El tamano de descarga debe cuadrar con la suma del manifiesto por archivo.
    sizes = row.get("file_sizes")
    effective_download = row.get("download_gib", row["size_gib"])
    if float(effective_download) < float(row["size_gib"]) - 0.02:
        return False
    if sizes is not None:
        if abs(sum(sizes) / 2**30 - float(effective_download)) > 0.02:
            return False
    return True


def valid_safetensors_rows(rows):
    return (isinstance(rows, list) and 1 <= len(rows) <= 100
            and all(valid_safetensors_row(row) for row in rows)
            and _rows_coherent(rows, _safetensors_row_key))


def _strict_gguf_row(row):
    return valid_gguf_row(row)


def _strict_safetensors_row(row):
    return valid_safetensors_row(row)


def _strict_rows(rows, validator):
    return isinstance(rows, list) and bool(rows) and all(validator(row) for row in rows)


def _host_allowed(url, allowed):
    """Solo https, sin credenciales en la URL y en un host esperado."""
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


# La UI registra aqui como leer el token guardado en el llavero del sistema.
token_provider = None


def env_hf_token():
    return (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or "").strip()


def hf_token():
    """Token del entorno o, si no hay, el que aporte `token_provider`."""
    token = env_hf_token()
    if token or token_provider is None:
        return token
    try:
        return str(token_provider() or "").strip()
    except Exception:
        return ""


def _hf_headers(extra=None):
    headers = {"User-Agent": "colab-bridge/models", "Accept": "*/*"}
    if extra:
        headers.update(extra)
    token = hf_token()
    if token:
        headers["Authorization"] = "Bearer " + token
    return headers


def _hf_open(url, timeout, headers=None):
    if not _host_allowed(url, HF_TRUSTED_HOSTS):
        raise ValueError("URL de Hugging Face no permitida")
    all_headers = _hf_headers(headers)
    auth = all_headers.pop("Authorization", None)
    request = Request(url, headers=all_headers)
    if auth:
        # El token pertenece a huggingface.co, nunca al destino de un redirect.
        request.add_unredirected_header("Authorization", auth)
    opener = build_opener(_SafeRedirectHandler(HF_TRUSTED_HOSTS))
    return opener.open(request, timeout=timeout)


def hf_file_json(repo, filename):
    url = f"https://huggingface.co/{repo}/raw/main/{filename}"
    with _hf_open(url, 18) as response:
        return json.loads(response.read(4000000))


def _safe_sibling(item):
    f = item.get("rfilename", "")
    size = item.get("size")
    return (isinstance(size, int) and size > 0 and isinstance(f, str)
            and not f.startswith(("/", "-", ".")) and ".." not in f
            and bool(SAFE_FILE_RE.fullmatch(f)))


GGUF_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)
_GGUF_GENERIC_TOKENS = frozenset({
    "gguf", "mmproj", "f16", "bf16", "f32", "fp16", "fp32", "fp8", "xs", "xxs", "nl",
    "ud", "xl", "mxfp4", "nvfp4", "fp4", "int4", "int8"})
_GGUF_AUX_TOKENS = frozenset({"imatrix", "draft", "vocab"})


def _gguf_auxiliary_name(filename):
    """True para proyectores, borradores, imatrix o vocabulario, no modelos."""
    path = str(filename).replace("\\", "/").lower()
    if "mmproj" in path or re.search(r"(?:^|/)dflash-", path):
        return True
    segments = [segment for segment in path.split("/") if segment]
    for index, segment in enumerate(segments):
        stem = segment
        if index == len(segments) - 1 and segment.endswith(".gguf"):
            stem = segment[:-5]
        tokens = [token for token in re.split(r"[-_.]+", stem) if token]
        if any(token in _GGUF_AUX_TOKENS or token.startswith("imatrix")
               for token in tokens):
            return True
    return False


def _gguf_sibling(item):
    f, size = item.get("rfilename", ""), item.get("size")
    return (isinstance(size, int) and size >= 2**20 and isinstance(f, str)
            and re.fullmatch(r"[\w.+/-]+\.gguf", f, re.I)
            and not f.startswith(("/", "-", ".")) and ".." not in f)


def _parse_gguf_metadata(data):
    """Extrae metadatos basicos de la cabecera GGUF (tolerante a truncado)."""
    stream = io.BytesIO(data)
    if stream.read(4) != b"GGUF":
        return {}

    def read(fmt):
        size = struct.calcsize(fmt)
        chunk = stream.read(size)
        if len(chunk) != size:
            raise EOFError
        return struct.unpack(fmt, chunk)[0]

    def read_str():
        length = read("<Q")
        if length > len(data):
            raise EOFError
        raw = stream.read(length)
        if len(raw) != length:
            raise EOFError
        return raw.decode("utf-8", "replace")

    fixed = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
             6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def read_value(value_type):
        if value_type in fixed:
            return read(fixed[value_type])
        if value_type == 8:
            return read_str()
        if value_type == 9:
            element_type = read("<I")
            count = read("<Q")
            if element_type == 8:
                for _ in range(count):
                    length = read("<Q")
                    if length > len(data):
                        raise EOFError
                    stream.seek(length, 1)
                return None
            if element_type in fixed:
                if count <= 4096:
                    return [read(fixed[element_type]) for _ in range(count)]
                skip = struct.calcsize(fixed[element_type]) * count
                if skip > len(data):
                    raise EOFError
                stream.seek(skip, 1)
                return None
            raise ValueError("array")
        raise ValueError("tipo GGUF desconocido")

    meta = {}
    try:
        read("<I")  # version
        read("<Q")  # tensor_count
        kv_count = read("<Q")
        for _ in range(kv_count):
            key = read_str()
            if key.startswith("tokenizer."):
                break
            value_type = read("<I")
            value = read_value(value_type)
            if not key.startswith("general.tags"):
                meta[key] = value
    except (EOFError, ValueError, struct.error, OSError):
        pass
    return meta


@lru_cache(maxsize=64)
def _gguf_metadata(repo, filename):
    if os.environ.get("BRIDGE_OFFLINE"):
        return {}
    url = f"https://huggingface.co/{repo}/resolve/main/{quote(str(filename), safe='/')}"
    try:
        with _hf_open(url, 15, {"Range": f"bytes=0-{GGUF_RANGE_BYTES - 1}"}) as response:
            data = response.read(GGUF_RANGE_BYTES)
        return _parse_gguf_metadata(data)
    except Exception:
        return {}


def _gguf_profile(meta):
    """-> (kv_kib, context_limit, kv_known) a partir de metadatos GGUF."""
    if not isinstance(meta, dict) or not isinstance(meta.get("general.architecture"), str):
        return UNKNOWN_KV_KIB, 8192, False
    arch = meta["general.architecture"]

    def get(name):
        return meta.get(f"{arch}.{name}")

    layers = get("block_count")
    context = get("context_length")
    heads = get("attention.head_count")
    kv_heads = get("attention.head_count_kv")
    key_length = get("attention.key_length")
    value_length = get("attention.value_length")
    embedding = get("embedding_length")
    if (not isinstance(key_length, int) and isinstance(embedding, int)
            and isinstance(heads, int) and heads > 0):
        key_length = embedding // heads
    if not isinstance(value_length, int) or isinstance(value_length, bool) or value_length <= 0:
        value_length = key_length
    limit = context if (isinstance(context, int) and not isinstance(context, bool)
                        and 4096 <= context <= 1048576) else 8192
    kv_kib = None
    if isinstance(layers, int) and layers > 0:
        units = None
        if isinstance(kv_heads, list) and kv_heads and all(
                isinstance(v, int) and v >= 0 for v in kv_heads):
            units = sum(kv_heads[:layers]) if len(kv_heads) >= layers else sum(kv_heads)
        elif isinstance(kv_heads, int) and kv_heads > 0:
            units = layers * kv_heads
        if (units and isinstance(key_length, int) and key_length > 0
                and isinstance(value_length, int) and value_length > 0):
            # K y V en F16 (2 bytes por elemento y tensor); key/value pueden diferir.
            kv_kib = int(math.ceil(
                units * (key_length + value_length) * 2 / 1024))
    if not kv_kib:
        return UNKNOWN_KV_KIB, limit, False
    return kv_kib, limit, True


def _positive_int(value):
    return (value if isinstance(value, int) and not isinstance(value, bool)
            and value > 0 else None)


def _context_limit_from_config(config, default=32768):
    """Limite de contexto de config.json, mirando tambien text_config (VL)."""
    if not isinstance(config, dict):
        return default
    configs = []
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        configs.append(text_config)
    configs.append(config)
    for item in configs:
        for key in ("max_position_embeddings", "max_model_len", "n_ctx"):
            value = item.get(key)
            if (isinstance(value, int) and not isinstance(value, bool)
                    and 4096 <= value <= 2097152):
                return value
    return default


def _sliding_layers_from_config(config, layers):
    """-> (full_layers, sliding_layers, window) segun layer_types/patron."""
    window = _positive_int(config.get("sliding_window"))
    layer_types = config.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        names = [str(item or "").lower() for item in layer_types[:layers]]
        sliding = sum(1 for name in names
                      if any(tag in name for tag in ("slid", "local", "window")))
        non_kv = sum(1 for name in names
                     if any(tag in name for tag in ("linear", "mamba", "recurrent", "ssm")))
        if not sliding or not window:
            # Hibridos con capas sin KV (linear/mamba) o sliding sin ventana:
            # las sliding sin window se cuentan como full para no subestimar.
            return max(0, layers - non_kv), 0, 0
        return max(0, layers - sliding - non_kv), sliding, window
    if not window:
        return layers, 0, 0
    if config.get("use_sliding_window") is False:
        return layers, 0, 0
    pattern = _positive_int(config.get("sliding_window_pattern"))
    if pattern and pattern > 1:
        full = layers // pattern
        sliding = layers - full
        return full, sliding, window if sliding else 0
    max_window = _positive_int(config.get("max_window_layers"))
    if max_window and max_window < layers:
        return layers - max_window, max_window, window
    return 0, layers, window


def _kv_layout_from_config(config):
    """Deriva KV (KiB/token) con value_length, sliding/hibridos y MLA."""
    if not isinstance(config, dict):
        return None
    if isinstance(config.get("text_config"), dict):
        merged = dict(config)
        merged.update(config["text_config"])
        config = merged
    layers = _positive_int(config.get("num_hidden_layers", config.get(
        "n_layers", config.get("n_layer"))))
    if not layers:
        return None
    dtype = str(config.get("torch_dtype", config.get("dtype", ""))).lower()
    # Los motores usan KV en bf16/fp16 aunque los pesos sean fp8/int8: contar
    # 2 bytes por elemento es conservador (no subestima a la mitad).
    element_bytes = 4 if dtype in ("float32", "fp32") else 2
    limit_ref = None
    for key in ("max_position_embeddings", "max_model_len", "n_ctx"):
        value = _positive_int(config.get(key))
        if value and 4096 <= value <= 2097152:
            limit_ref = value
            break
    if limit_ref is None:
        limit_ref = 32768
    kv_lora_rank = _positive_int(config.get("kv_lora_rank"))
    if kv_lora_rank:
        # MLA (DeepSeek V2/V3): latent comprimido + key rope por capa/token.
        rope_dim = _positive_int(config.get("qk_rope_head_dim")) or _positive_int(
            config.get("rope_head_dim")) or 0
        per_layer_kib = (kv_lora_rank + rope_dim) * element_bytes / 1024
        full_rate = layers * per_layer_kib
        return {"kv_kib": max(1, int(math.ceil(full_rate))),
                "full_kib": max(1, int(math.ceil(full_rate))),
                "sliding_kib": 0, "window": 0}
    heads = _positive_int(config.get("num_attention_heads", config.get("n_heads")))
    kv_heads = _positive_int(config.get(
        "num_key_value_heads", config.get("n_kv_heads", heads)))
    head_dim = _positive_int(config.get("head_dim"))
    hidden = _positive_int(config.get("hidden_size", config.get(
        "n_embd", config.get("dim"))))
    if not head_dim and hidden and heads and hidden % heads == 0:
        head_dim = hidden // heads
    key_dim = None
    for key in ("key_length", "key_head_dim", "k_head_dim", "qk_head_dim"):
        key_dim = _positive_int(config.get(key))
        if key_dim:
            break
    if not key_dim:
        key_dim = head_dim
    value_dim = None
    for key in ("value_length", "value_head_dim", "v_head_dim"):
        value_dim = _positive_int(config.get(key))
        if value_dim:
            break
    if not value_dim:
        value_dim = key_dim
    if not all(value for value in (kv_heads, key_dim, value_dim)):
        return None
    per_layer_kib = kv_heads * (key_dim + value_dim) * element_bytes / 1024
    full_layers, sliding_layers, window = _sliding_layers_from_config(config, layers)
    full_rate = full_layers * per_layer_kib
    sliding_rate = sliding_layers * per_layer_kib
    if window:
        effective = full_rate + sliding_rate * min(window, limit_ref) / limit_ref
    else:
        effective = full_rate + sliding_rate
    return {
        "kv_kib": max(1, int(math.ceil(effective))),
        "full_kib": int(math.ceil(full_rate)) if full_layers else 0,
        "sliding_kib": int(math.ceil(sliding_rate)) if sliding_layers else 0,
        "window": window if sliding_layers else 0,
    }


def kv_kib_from_config(config):
    """Deriva KiB/token de KV cache (F16) desde un config.json estilo HF."""
    layout = _kv_layout_from_config(config)
    return layout["kv_kib"] if layout else None


def _repo_metadata(data):
    card = data.get("cardData") if isinstance(data.get("cardData"), dict) else {}
    license_id = card.get("license") or ""
    if isinstance(license_id, list):
        license_id = ", ".join(str(x) for x in license_id)
    if license_id == "other" and card.get("license_name"):
        license_id = str(card["license_name"])
    license_id = str(license_id)[:120]
    gated = data.get("gated") in (True, "auto", "manual")
    return license_id, gated


def _gated_note(gated):
    return "Requiere token de Hugging Face (repo gated)." if gated else ""


def _sibling_hash(item):
    lfs = item.get("lfs")
    if not isinstance(lfs, dict):
        return ""
    # La API real de HF usa lfs.sha256; algunos mocks/pruebas usan lfs.oid.
    oid = lfs.get("sha256") or lfs.get("oid") or ""
    return oid.lower() if isinstance(oid, str) and re.fullmatch(r"[0-9a-fA-F]{64}", oid) else ""


_MODEL_TYPE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
# llama.cpp nombra algunas arquitecturas distinto que el model_type de Hugging
# Face, que es el que usan los perfiles de aqui y los parsers del agente.
_GGUF_ARCH_TO_MODEL_TYPE = {
    "gpt-oss": "gpt_oss", "deepseek2": "deepseek_v2",
    "qwen2moe": "qwen2_moe", "qwen2vl": "qwen2_vl",
    "qwen3moe": "qwen3_moe", "qwen3vl": "qwen3_vl", "qwen3vlmoe": "qwen3_vl_moe",
}


def _gguf_model_type(meta):
    value = meta.get("general.architecture") if isinstance(meta, dict) else ""
    if not isinstance(value, str):
        return ""
    value = value.strip()
    # Mismo contrato que aceptan la CLI y el agente; si no, se omite para no
    # bloquear la instalacion por un metadato raro.
    value = value if _MODEL_TYPE_RE.fullmatch(value) else ""
    return _GGUF_ARCH_TO_MODEL_TYPE.get(value.lower(), value)


def _external_gguf_fields(repo, name, meta):
    """Perfil de muestreo/razonamiento derivado de los metadatos GGUF."""
    model_type = _gguf_model_type(meta)
    reasoning, parser = _reasoning_profile(repo, name, "Externo", "", model_type, "llamacpp")
    sampling = _sampling_profile(repo, name, "Externo", "", model_type, "llamacpp")
    return {"model_type": model_type, "reasoning": reasoning,
            "reasoning_parser": parser, **sampling}


def _gguf_results(repo, siblings, *, license_id="", gated=False):
    items = [i for i in siblings if _gguf_sibling(i)]
    groups = {}
    standalone = []
    for item in items:
        f = item["rfilename"]
        if _gguf_auxiliary_name(f):
            continue
        match = GGUF_SHARD_RE.fullmatch(f)
        if match:
            key = (match.group("prefix"), int(match.group("total")))
            groups.setdefault(key, []).append((int(match.group("index")), item))
        else:
            standalone.append(item)
    model_representatives = []
    for (_prefix, total), shards in groups.items():
        ordered = sorted(shards, key=lambda pair: pair[0])
        complete = (total >= 1 and len(shards) == total
                    and [index for index, _ in ordered] == list(range(1, total + 1)))
        if ordered and (complete or repo == ABIRAY_GSQ_REPO):
            model_representatives.append(ordered[0][1]["rfilename"])
    for item in standalone:
        f = item["rfilename"]
        if groups and f.startswith("ngram/"):
            continue
        model_representatives.append(f)

    gated_note = _gated_note(gated)

    def dirname(filename):
        return filename.rsplit("/", 1)[0] if "/" in filename else ""

    def name_tokens(filename):
        name = str(filename).rsplit("/", 1)[-1].lower()
        name = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", name)
        if name.endswith(".gguf"):
            name = name[:-5]
        return {token for token in re.findall(r"[a-z0-9]+", name)
                if len(token) >= 2 and not token.isdigit()
                and token not in _GGUF_GENERIC_TOKENS
                and not re.fullmatch(r"(?:i?q|i)\d+", token)}

    def projection_for(filename):
        """Adjunta solo un mmproj de la misma carpeta que corresponda al modelo."""
        candidates = [i for i in items if re.search("mmproj", i["rfilename"], re.I)]
        if not candidates:
            return "", 0.0
        model_dir = dirname(filename)
        pool = [i for i in candidates if dirname(i["rfilename"]) == model_dir]
        if not pool:
            return "", 0.0
        tokens = name_tokens(filename)
        model_params = {token for token in re.findall(r"\d+(?:\.\d+)?b", filename.lower())}
        specific = []
        generic = []
        for item in pool:
            projector_params = {token for token in
                                re.findall(r"\d+(?:\.\d+)?b", item["rfilename"].lower())}
            if model_params and projector_params and not (model_params & projector_params):
                continue
            candidate_tokens = name_tokens(item["rfilename"])
            if not candidate_tokens:
                generic.append(item)
                continue
            if tokens and not (tokens & candidate_tokens):
                continue
            score = len(tokens & candidate_tokens)
            if score > 0:
                specific.append((-score, item["size"], item["rfilename"], item))
        if specific:
            ranked = specific
        elif generic:
            families = {frozenset(name_tokens(name)) for name in model_representatives
                        if dirname(name) == model_dir}
            if len(families) != 1:
                return "", 0.0
            ranked = [(0, item["size"], item["rfilename"], item) for item in generic]
        else:
            return "", 0.0
        ranked.sort(key=lambda row: (row[0], row[1], row[2]))
        chosen = ranked[0][3]
        return chosen["rfilename"], chosen["size"] / 2**30

    def base_note(note=""):
        parts = [part for part in (note, gated_note) if part]
        return " ".join(parts)

    results = []
    for (prefix, total), shards in groups.items():
        ordered = sorted(shards, key=lambda pair: pair[0])
        if (total < 1 or len(shards) != total
                or [index for index, _ in ordered] != list(range(1, total + 1))):
            continue
        names = tuple(item["rfilename"] for _, item in ordered)
        sizes = tuple(int(item["size"]) for _, item in ordered)
        hashes = tuple(_sibling_hash(item) for _, item in ordered)
        size = sum(item["size"] for _, item in ordered)
        meta = _gguf_metadata(repo, names[0])
        kv, limit, kv_known = _gguf_profile(meta)
        projection, projection_gib = projection_for(names[0])
        name = prefix.rsplit("/", 1)[-1]
        results.append(Model(name, repo, names[0], "Externo",
                             size / 2**30, kv, limit, files=names,
                             file_sizes=sizes, file_hashes=hashes,
                             projection=projection, vision=bool(projection),
                             projection_gib=projection_gib,
                             download_gib=size / 2**30,
                             license=license_id, gated=gated, kv_known=kv_known,
                             **_external_gguf_fields(repo, name, meta),
                             note=base_note()))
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
            meta = _gguf_metadata(repo, main["rfilename"])
            kv, meta_limit, kv_known = _gguf_profile(meta)
            limit = min(meta_limit, 131072)
            projection, projection_gib = projection_for(main["rfilename"])
            for ngram in ngrams:
                ngram_name = ngram["rfilename"]
                ngram_quant = ngram_name.rsplit("/", 1)[-1].removesuffix(".gguf").rsplit("-", 1)[-1]
                names = (main["rfilename"], ngram_name)
                sizes = (int(main["size"]), int(ngram["size"]))
                hashes = (_sibling_hash(main), _sibling_hash(ngram))
                download = (main["size"] + ngram["size"]) / 2**30
                name = f"{prefix.rsplit('/', 1)[-1]} · {ngram_quant} engram"
                results.append(Model(
                    name,
                    repo, names[0], "Externo", main["size"] / 2**30, kv, limit,
                    projection=projection, projection_gib=projection_gib,
                    params_total_b=35, params_active_b=3,
                    quant_label=f"{quant} · GSQ-RCO uncensored/abliterated",
                    download_gib=download, files=names,
                    file_sizes=sizes, file_hashes=hashes, vision=bool(projection),
                    license=license_id, gated=gated, kv_known=kv_known,
                    **_external_gguf_fields(repo, name, meta),
                    note=base_note("El shard ngram se carga en RAM; se pasa como shard adicional.")))

    for item in standalone:
        f = item["rfilename"]
        # Un ngram de un repo con shards es un componente, no un modelo
        # independiente; ofrecerlo como tal descargaria solo una tabla PLE.
        if groups and f.startswith("ngram/"):
            continue
        meta = _gguf_metadata(repo, f)
        kv, meta_limit, kv_known = _gguf_profile(meta)
        projection, projection_gib = projection_for(f)
        item_sizes = (int(item["size"]),)
        item_hashes = (_sibling_hash(item),)
        name = f[:-5]
        if repo == ABIRAY_I1_REPO:
            quant = f.rsplit("-", 1)[-1].removesuffix(".gguf")
            results.append(Model(name, repo, f, "Externo", item["size"] / 2**30,
                                 kv, min(meta_limit, 131072), projection=projection,
                                 projection_gib=projection_gib, params_total_b=35,
                                 params_active_b=3, quant_label=quant,
                                 vision=bool(projection),
                                 file_sizes=item_sizes, file_hashes=item_hashes,
                                 download_gib=item["size"] / 2**30,
                                 license=license_id, gated=gated, kv_known=kv_known,
                                 **_external_gguf_fields(repo, name, meta),
                                 note=base_note()))
        else:
            results.append(Model(
                name, repo, f, "Externo", item["size"] / 2**30, kv, meta_limit,
                projection=projection, projection_gib=projection_gib,
                vision=bool(projection),
                file_sizes=item_sizes, file_hashes=item_hashes,
                download_gib=item["size"] / 2**30,
                license=license_id, gated=gated, kv_known=kv_known,
                **_external_gguf_fields(repo, name, meta),
                note=base_note()))
    return results


def inspect_repo(repo, data):
    """Modelos instalables de un repo HF ya consultado (GGUF y/o Safetensors).

    Un repo Safetensors con arquitectura desconocida o que exija codigo
    remoto devuelve un Model con backend vacio y la nota del motivo: la UI
    lo muestra incompatible y no se descarga nada.
    """
    data = data if isinstance(data, dict) else {}
    raw_siblings = data.get("siblings")
    siblings = [i for i in raw_siblings if isinstance(i, dict)] \
        if isinstance(raw_siblings, list) else []
    license_id, gated = _repo_metadata(data)
    results = _gguf_results(repo, siblings, license_id=license_id, gated=gated)
    safe = [i for i in siblings if _safe_sibling(i)]
    shards = [i for i in safe if i["rfilename"].lower().endswith(".safetensors")]
    if not shards:
        return results
    if repo == backends.NEMOCHONK_REPO:
        return results + list(safetensors_catalog())
    root_items = [i for i in safe if "/" not in i["rfilename"]]
    root_names = {i["rfilename"] for i in root_items}
    root_shards = [i for i in root_items
                   if i["rfilename"].lower().endswith(".safetensors")]
    size_by_name = {i["rfilename"]: i["size"] for i in root_shards}
    index_items = [i for i in safe
                   if i["rfilename"].lower().endswith(".safetensors.index.json")]
    root_index_items = sorted([i for i in index_items if "/" not in i["rfilename"]],
                              key=lambda i: i["rfilename"])
    problem_note = ""
    chosen_index = None
    selected = []
    multiple_index_note = ""
    if index_items and not root_index_items:
        problem_note = ("El índice Safetensors está en una subcarpeta; el conjunto "
                        "debe estar en la raíz del repositorio.")
    elif root_index_items:
        candidate_note = ""
        for candidate in root_index_items:
            index_name = candidate["rfilename"]
            try:
                index_doc = (data.get("safetensors_index")
                             if len(root_index_items) == 1
                             and isinstance(data.get("safetensors_index"), dict)
                             else hf_file_json(repo, index_name))
                weight_map = index_doc.get("weight_map") if isinstance(index_doc, dict) else None
                if not isinstance(weight_map, dict) or not weight_map:
                    raise ValueError("index sin weight_map")
                shard_names = sorted(set(weight_map.values()))
                if not all(isinstance(name, str) and _safe_model_filename(name)
                           and name.lower().endswith(".safetensors") for name in shard_names):
                    raise ValueError("index con shard no válido")
                if any("/" in name for name in shard_names):
                    candidate_note = ("El índice Safetensors apunta a subcarpetas; el "
                                      "conjunto debe estar en la raíz del repositorio.")
                    continue
                missing = [name for name in shard_names if name not in size_by_name]
                if missing:
                    candidate_note = "Falta un shard listado en el índice Safetensors; el modelo no es instalable."
                    continue
                selected = shard_names
                chosen_index = candidate
                break
            except Exception:
                candidate_note = "Índice Safetensors ausente o ilegible; no se puede validar el conjunto de shards."
        if chosen_index is None:
            problem_note = candidate_note or (
                "Índice Safetensors ausente o ilegible; no se puede validar el conjunto de shards.")
        elif len(root_index_items) > 1:
            others = ", ".join(item["rfilename"] for item in root_index_items
                               if item["rfilename"] != chosen_index["rfilename"])
            multiple_index_note = (
                f"Varios índices Safetensors en la raíz; se usa "
                f"{chosen_index['rfilename']} y se ignoran: {others}.")
    elif len(root_shards) > 1:
        # Un juego estándar y completo prefix-00001-of-NNNNN.safetensors es
        # determinista aunque falte el índice; cualquier mezcla ambigua se rechaza.
        shard_names = sorted(i["rfilename"] for i in root_shards)
        matches = [re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.safetensors", name, re.I)
                   for name in shard_names]
        complete_set = False
        if all(matches):
            groups = {(m.group(1), int(m.group(3))) for m in matches}
            if len(groups) == 1:
                _, total = next(iter(groups))
                indices = sorted(int(m.group(2)) for m in matches)
                complete_set = total == len(shard_names) and indices == list(range(1, total + 1))
        if not complete_set:
            problem_note = "Varios .safetensors sin índice; no se puede validar qué archivos forman el modelo."
        selected = shard_names
    elif len(root_shards) == 1:
        name = root_shards[0]["rfilename"]
        match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.safetensors", name, re.I)
        if match and (int(match.group(2)) != 1 or int(match.group(3)) != 1):
            problem_note = ("Falta un shard del conjunto Safetensors; "
                            "el modelo no es instalable.")
        else:
            selected = [name]
    elif shards:
        problem_note = ("Los pesos Safetensors están en una subcarpeta; el conjunto "
                        "debe estar en la raíz del repositorio.")

    mistral_native = {"params.json", "tekken.json"} <= root_names
    tokenizer_names = {"tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                       "tekken.json", "vocab.json"}
    if not problem_note and not ({"config.json"} <= root_names or mistral_native):
        problem_note = "Falta config.json en la raíz; no se puede validar el modelo Safetensors."
    if not problem_note and not (tokenizer_names & root_names):
        problem_note = "Falta el tokenizador en la raíz; no se puede validar el modelo Safetensors."

    needed_map = {}
    for item in root_items:
        name = item["rfilename"]
        if (name in selected or name in SAFE_CONFIG_FILES
                or (chosen_index is not None and name == chosen_index["rfilename"])):
            needed_map[name] = item
    files = tuple(sorted(needed_map))
    download = sum(needed_map[name]["size"] for name in files) / 2**30
    weights = sum(size_by_name.get(name, 0) for name in selected) / 2**30
    config = dict(data.get("config") or {}) if isinstance(data.get("config"), dict) else {}
    architecture = _config_architecture(config)
    model_type = str(config.get("model_type") or "")
    raw_config = None
    offline = bool(os.environ.get("BRIDGE_OFFLINE"))
    if "config.json" in root_names:
        family = f"{architecture} {model_type}".lower()
        wants_vision_config = any(tag in family for tag in (
            "mistral3", "llama4", "vl", "vision", "gemma3", "pixtral", "llava", "internvl"))
        if (not config or (not architecture and not model_type)
                or (wants_vision_config and not config_vision(config, architecture, model_type))
                or (not offline and kv_kib_from_config(config) is None)):
            try:
                # Los datos de la API pueden ser parciales (o faltar): completa
                # con config.json para vision, contexto, arquitectura y KV.
                raw_config = hf_file_json(repo, "config.json")
            except Exception:
                raw_config = None
    if isinstance(raw_config, dict):
        merged = dict(raw_config)
        for key, value in config.items():
            if value not in (None, "", [], {}):
                merged[key] = value
        config = merged
        model_type = model_type or str(config.get("model_type") or "")
        if not architecture:
            architecture = _config_architecture(config)
        if config.get("auto_map"):
            architecture = architecture or "auto_map"
    if mistral_native:
        architecture = architecture or "MistralNative"
    backend, reason = backends.choose_backend(
        "safetensors", architecture, model_type, files, repo)
    if config.get("auto_map") or architecture == "auto_map":
        backend, reason = "", "remote-code"
    note = ""
    if problem_note:
        backend = ""
        note = problem_note
    elif not backend:
        note = ("Arquitectura no verificada para vLLM; no se simula soporte."
                if reason == "unknown-architecture" else
                "Exige codigo remoto (auto_map/trust_remote_code); rechazado por seguridad."
                if reason == "remote-code" else
                "Sin motor compatible conocido; no se simula soporte.")
    if multiple_index_note:
        note = (note + " " if note else "") + multiple_index_note
    limit = _context_limit_from_config(config)
    kv_layout = _kv_layout_from_config(config)
    kv = kv_layout["kv_kib"] if kv_layout else None
    kv_known = kv is not None
    if kv is None:
        kv = UNKNOWN_KV_KIB
        kv_layout = None
    if gated:
        note = (note + " " if note else "") + _gated_note(gated)
    vision = bool(config_vision(config, architecture, model_type))
    category = normalize_category("Vision" if vision else "General")
    reasoning, parser = _reasoning_profile(repo, repo.split("/")[1], category, architecture,
                                           model_type, backend)
    sampling = _sampling_profile(repo, repo.split("/")[1], category, architecture,
                                 model_type, backend)
    sizes = tuple(int(needed_map[name]["size"]) for name in files)
    hashes = tuple(_sibling_hash(needed_map[name]) for name in files)
    results.append(Model(
        repo.split("/")[1], repo, files[0] if files else "", "Externo",
        round(weights, 2), kv, limit, format="safetensors", backend=backend,
        architecture=architecture or model_type, model_type=model_type,
        download_gib=round(download, 2),
        files=files, note=note, license=license_id, gated=gated,
        vision=vision, kv_known=kv_known, file_sizes=sizes, file_hashes=hashes,
        kv_full=kv_layout["full_kib"] if kv_layout else 0,
        kv_sliding=kv_layout["sliding_kib"] if kv_layout else 0,
        kv_window=kv_layout["window"] if kv_layout else 0,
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
                if not isinstance(data, dict) or data.get("private"):
                    continue
                raw_siblings = data.get("siblings")
                if isinstance(raw_siblings, list) and any(
                        isinstance(i, dict) and i.get("rfilename") == repo
                        for i in raw_siblings):
                    results = inspect_repo(candidate, data)
                    return [m for m in results if m.file == repo or repo in m.files]
        hits = hf_json("?limit=18&search=" + quote(repo))
        if not isinstance(hits, list):
            return []
        return [r["id"] for r in hits
                if isinstance(r, dict) and r.get("id") and not r.get("private")]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or ".." in repo:
        raise ValueError("Repositorio no válido")
    data = hf_json("/" + repo + "?blobs=true")
    if not isinstance(data, dict) or data.get("private"):
        return []
    results = inspect_repo(repo, data)
    if filename:
        results = [m for m in results if m.file == filename or filename in m.files]
    return results
