"""Registro extensible de motores de inferencia de Colab Bridge.

Motores reales hoy:
- ``llamacpp``: GGUF (flujo historico, intacto).
- ``vllm``: Safetensors estandar de Hugging Face (config.json) cuya
  arquitectura consta en la lista conservadora de vLLM upstream.
- ``vllm-mistral-fork``: checkpoints nativos Mistral (params.json +
  tekken.json, sin config.json). Hoy es la unica via real para
  mistralai/NemoChonk-Nano-95B-A7B-Preview; vLLM upstream, SGLang y
  Transformers NO soportan esa arquitectura (verificado 2026-12-17 en
  la documentacion oficial de Mistral/Hugging Face).

SGLang y Transformers quedan registrados como futuros/no disponibles:
nunca se simula soporte que no consta.

Este modulo es puro (sin red ni Qt) para poder probarlo offline. El
agente remoto (remote/agent.py) es autocontenido porque viaja solo a la
VM de Colab; duplica las constantes criticas y los tests comprueban que
ambas copias coinciden.
"""
from dataclasses import dataclass

# Presupuesto unico de VRAM para estimaciones (vLLM se lanza con 0.92 real).
MEMORY_UTILIZATION = 0.92

# Factores de escala conservadores de la KV cache respecto a FP16/F16.
KV_CACHE_FACTORS = {
    "auto": 1.0,
    "f16": 1.0,
    "q8_0": 0.52,
    "fp8": 0.52,
    "q4_0": 0.28,
}


def kv_cache_factor(kv_cache="f16"):
    """Multiplicador de memoria de KV cache respecto a F16/FP16."""
    return KV_CACHE_FACTORS.get(str(kv_cache or "f16").strip().lower(), 1.0)

# --- Fork oficial de vLLM de Mistral (NemoChonk / Mistral 5) -----------------
MISTRAL_FORK_REPO = "https://github.com/mistral/Mistral5-NemoChonk-Preview.git"
# Commit de la wheel precompilada fijado por Mistral para Hopper. El clon se
# fija a la misma referencia versionada; si Mistral publica otra, se actualiza
# aqui y en remote/agent.py a la vez (hay un test de paridad).
MISTRAL_FORK_WHEEL_COMMIT = "5443de9e975463966b139b7d0432f074b3f0cfc2"
# vLLM 0.35.0: ultima version de PyPI que declara torch==2.14.0 y
# flashinfer-python==0.7.6.post1 (consultado 2026-12-19).
VLLM_VERSION = "0.35.0"
TORCH_VERSION = "2.14.0"
FLASHINFER_VERSION = "0.7.6.post1"
HF_HUB_VERSION = "2.8.0"
HF_XET_VERSION = "1.8.2"
SETUPTOOLS_VERSION = "80.9.0"
SETUPTOOLS_RUST_VERSION = "1.13.0"
MISTRAL_COMMON_VERSION = "2.0.0rc1"
# Versiones exactas (sin rangos ni -U) para instaladores de la VM.
HF_HUB_PINS = (f"huggingface_hub[hf_xet]=={HF_HUB_VERSION}",
               f"hf-xet=={HF_XET_VERSION}")
VLLM_PINS = (f"vllm=={VLLM_VERSION}", f"torch=={TORCH_VERSION}",
             f"flashinfer-python=={FLASHINFER_VERSION}",
             f"huggingface_hub=={HF_HUB_VERSION}")
MISTRAL_FORK_BUILD_PINS = (f"setuptools=={SETUPTOOLS_VERSION}",
                           f"setuptools-rust=={SETUPTOOLS_RUST_VERSION}",
                           f"mistral-common=={MISTRAL_COMMON_VERSION}")
MISTRAL_FORK_RUNTIME_PINS = (f"torch=={TORCH_VERSION}",
                             f"flashinfer-python=={FLASHINFER_VERSION}",
                             f"huggingface_hub=={HF_HUB_VERSION}")
MISTRAL_FORK_REQUIREMENTS = {
    "python": ">=3.11,<3.15",
    "cuda": "13.x",
    "torch": TORCH_VERSION,
    "flashinfer": FLASHINFER_VERSION,
    "mistral-common": MISTRAL_COMMON_VERSION,
}
NEMOCHONK_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
# 4 shards consolidated-*.safetensors (bytes exactos de la tree API de HF).
NEMOCHONK_SHARDS = (
    ("consolidated-00001-of-00004.safetensors", 19998636842),
    ("consolidated-00002-of-00004.safetensors", 19978548978),
    ("consolidated-00003-of-00004.safetensors", 19998712196),
    ("consolidated-00004-of-00004.safetensors", 3314684526),
)
NEMOCHONK_WEIGHTS_BYTES = sum(size for _name, size in NEMOCHONK_SHARDS)
NEMOCHONK_FILES = tuple(name for name, _size in NEMOCHONK_SHARDS) + (
    "consolidated.safetensors.index.json", "params.json", "tekken.json")
NEMOCHONK_DOWNLOAD_BYTES = NEMOCHONK_WEIGHTS_BYTES + 5169469 + 3908 + 33528416


@dataclass(frozen=True)
class Backend:
    id: str
    label: str
    format: str            # "gguf" | "safetensors"
    available: bool = True
    reason: str = ""       # por que no esta disponible / nota honesta
    # Compute capabilities (major, minor) declaradas por el motor.
    # Vacio = sin restriccion de arquitectura (solo manda la VRAM).
    compute_capabilities: tuple = ()
    min_vram_gib: float = 0.0


BACKENDS = {
    "llamacpp": Backend("llamacpp", "llama.cpp", "gguf"),
    "vllm": Backend("vllm", "vLLM", "safetensors"),
    "vllm-mistral-fork": Backend(
        "vllm-mistral-fork", "vLLM (fork Mistral)", "safetensors",
        compute_capabilities=((9, 0), (10, 0), (10, 3)), min_vram_gib=70.0),
    "sglang": Backend(
        "sglang", "SGLang", "safetensors", available=False,
        reason="SGLang no consta como compatible con los checkpoints "
               "nativos Mistral (params.json/tekken.json); queda como "
               "motor futuro sin soporte simulado."),
    "transformers": Backend(
        "transformers", "Transformers", "safetensors", available=False,
        reason="Transformers no registra la arquitectura NemoChonk/Mistral 5; "
               "queda como motor futuro sin soporte simulado."),
}

# Arquitecturas (config.json -> architectures) con soporte conocido en
# vLLM upstream. Lista conservadora: lo que no este aqui se marca como
# no verificado en vez de prometer que arrancara.
VLLM_ARCHITECTURES = frozenset({
    "LlamaForCausalLM", "MistralForCausalLM", "MixtralForCausalLM",
    "Mistral3ForCausalLM", "PixtralForConditionalGeneration",
    "Qwen2ForCausalLM", "Qwen2MoeForCausalLM", "Qwen2VLForConditionalGeneration",
    "Qwen2_5_VLForConditionalGeneration", "Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM", "Qwen3VLForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration",
    "GemmaForCausalLM", "Gemma2ForCausalLM", "Gemma3ForCausalLM",
    "Gemma3ForConditionalGeneration", "Phi3ForCausalLM", "Phi4ForCausalLM",
    "DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM", "DeepseekV32ForCausalLM",
    "GptOssForCausalLM", "GPTOSSForCausalLM", "CommandRForCausalLM",
    "InternLM2ForCausalLM", "GLM4ForCausalLM", "Glm4ForCausalLM",
    "GraniteForCausalLM", "Starcoder2ForCausalLM", "FalconForCausalLM",
})
VLLM_MODEL_TYPES = frozenset({
    "llama", "mistral", "mistral3", "pixtral", "mixtral", "qwen2", "qwen2_moe",
    "qwen2_vl", "qwen2_5_vl", "qwen3", "qwen3_moe", "qwen3_vl", "qwen3_vl_moe",
    "gemma", "gemma2", "gemma3", "phi3", "phi4", "deepseek_v2", "deepseek_v3",
    "deepseek_v32", "gpt_oss", "cohere", "internlm2", "glm4", "granite",
    "starcoder2", "falcon",
})

# GPU conocidas de Colab: nombre -> (compute capability, VRAM GiB aprox.)
KNOWN_GPUS = {
    "T4": ((7, 5), 15.0), "L4": ((8, 9), 22.5), "A100": ((8, 0), 40.0),
    "H100": ((9, 0), 79.0), "H200": ((9, 0), 140.0), "G4": ((12, 0), 95.0),
    "B200": ((10, 0), 180.0), "GB200": ((10, 0), 180.0),
}


def parse_compute_capability(value):
    """'9.0' / (9, 0) / 'sm90' -> (9, 0); None si no se puede saber."""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            return int(value[0]), int(value[1])
        except (TypeError, ValueError):
            return None
    text = str(value or "").strip().lower().removeprefix("sm")
    if "." in text:
        major, _, minor = text.partition(".")
        if major.isdigit() and minor.isdigit():
            return int(major), int(minor)
    if text.isdigit() and len(text) >= 2:
        return int(text[:-1]), int(text[-1])
    return None


def gpu_compute_capability(gpu_name="", compute_capability=None):
    parsed = parse_compute_capability(compute_capability)
    if parsed:
        return parsed
    name = str(gpu_name or "").upper()
    for key in sorted(KNOWN_GPUS, key=len, reverse=True):
        if key in name:
            return KNOWN_GPUS[key][0]
    return None


def supports_fp8_kv(gpu_name="", compute_capability=None):
    """vLLM solo aplica KV FP8 con CC >= 8.9; CC desconocida = no."""
    cc = gpu_compute_capability(gpu_name, compute_capability)
    return cc is not None and cc >= (8, 9)


def estimate_memory_gib(size_gib, kv_kib, context, backend_id="llamacpp", vision=False,
                        projection_gib=0.0, kv_cache="f16"):
    """Pesos (parametros TOTALES tambien en MoE) + KV + runtime/margen."""
    size = float(size_gib or 0)
    if backend_id == "llamacpp":
        overhead = max(2.4, size * .12)
    elif backend_id == "vllm-mistral-fork":
        overhead = max(4.0, size * .07)   # CUDA graphs, kernels, MTP, vision
    else:
        overhead = max(3.0, size * .08)   # runtime vLLM + activaciones
    kv = (max(0, float(context or 0)) * max(0, float(kv_kib or 0))
          / 1048576 * kv_cache_factor(kv_cache))
    return size + overhead + kv + max(0.0, float(projection_gib or 0)) + (1.2 if vision else 0)


def compatibility(backend_id, gpu_name="", vram_gib=0, compute_capability=None,
                  size_gib=0, kv_kib=0, context=0, kv_cache="f16"):
    """-> (estado, motivo) con estado compatible|limited|incompatible.

    El motivo es un codigo estable; la UI lo traduce. Nunca se descarga un
    modelo incompatible: quien llama debe parar antes de descargar.
    """
    backend = BACKENDS.get(backend_id)
    if backend is None:
        return "incompatible", "unknown-backend"
    if not backend.available:
        return "incompatible", "backend-unavailable"
    cc = gpu_compute_capability(gpu_name, compute_capability)
    if backend.compute_capabilities:
        if cc is None:
            return "incompatible", "gpu-unverified"
        if cc not in backend.compute_capabilities:
            # SM120 (G4/RTX PRO 6000) es Blackwell pero no SM100/103: el fork
            # no lo declara. A100 SM80 tampoco, aunque tenga 80 GB.
            return "incompatible", "gpu-architecture"
    vram = float(vram_gib or 0)
    if backend.min_vram_gib and vram and vram < backend.min_vram_gib:
        return "incompatible", "vram"
    if vram and size_gib:
        needed = estimate_memory_gib(size_gib, kv_kib, context, backend_id, kv_cache=kv_cache)
        if needed > vram * MEMORY_UTILIZATION:
            # Cabe bajando contexto si los pesos + runtime ya caben.
            floor = estimate_memory_gib(size_gib, kv_kib, 4096, backend_id, kv_cache=kv_cache)
            return ("limited", "reduce-context") if floor <= vram * MEMORY_UTILIZATION else ("incompatible", "vram")
    return "compatible", ""


def choose_backend(format, architecture="", model_type="", files=(), repo=""):
    """Motor automatico segun formato/arquitectura. -> (backend_id, motivo).

    backend_id vacio = sin motor real conocido (no se simula soporte).
    """
    names = {str(f).rsplit("/", 1)[-1] for f in files or ()}
    if format == "gguf":
        return "llamacpp", ""
    if format != "safetensors":
        return "", "unknown-format"
    if repo == NEMOCHONK_REPO or {"params.json", "tekken.json"} <= names:
        return "vllm-mistral-fork", ""
    if architecture in VLLM_ARCHITECTURES or model_type in VLLM_MODEL_TYPES:
        return "vllm", ""
    return "", "unknown-architecture"


def mistral_fork_install_commands(workdir):
    """Instalacion fijada del fork, SOLO en la VM remota y solo si se usa."""
    target = str(workdir).rstrip("/") + "/mistral5-vllm"
    return [
        ["git", "clone", "--filter=blob:none", "--no-checkout",
         MISTRAL_FORK_REPO, target],
        ["git", "-C", target, "fetch", "--depth", "1", "origin",
         MISTRAL_FORK_WHEEL_COMMIT],
        ["git", "-C", target, "checkout", "--detach", MISTRAL_FORK_WHEEL_COMMIT],
        ["python3", "-m", "pip", "install", "-q", "--disable-pip-version-check",
         *MISTRAL_FORK_BUILD_PINS],
        ["python3", "-m", "pip", "install", "-q", "--disable-pip-version-check",
         "-e", target, "--no-build-isolation", *MISTRAL_FORK_RUNTIME_PINS],
    ]


def mistral_fork_env():
    return {"VLLM_USE_PRECOMPILED": "1",
            "VLLM_PRECOMPILED_WHEEL_COMMIT": MISTRAL_FORK_WHEEL_COMMIT}


def serve_command(backend_id, *, model, alias, port, api_key, context,
                  gpu_memory_utilization=0.92, kv_cache="auto"):
    """Comando del servidor OpenAI-compatible. Sin trust_remote_code jamas.

    La clave no viaja en argv: vLLM lee VLLM_API_KEY del entorno al lanzarlo.
    """
    kv = str(kv_cache or "auto").strip().lower()
    if backend_id == "vllm-mistral-fork":
        cmd = ["vllm", "serve", model,
               "--host", "127.0.0.1", "--port", str(int(port)),
               "--served-model-name", alias,
               "--tokenizer-mode", "mistral",
               "--config-format", "mistral",
               "--load-format", "mistral",
               "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
               "--reasoning-parser", "mistral",
               "--tool-call-parser", "mistral",
               "--enable-auto-tool-choice",
               "--gpu-memory-utilization", str(gpu_memory_utilization),
               "--max-model-len", str(int(context))]
        if kv == "fp8":
            cmd += ["--kv-cache-dtype", "fp8"]
        return cmd
    if backend_id == "vllm":
        # Sin arquitectura/model_type no hay tool-call-parser verificado: no se
        # anuncia auto-tool-choice. El agente usa su propio serve_command.
        cmd = ["vllm", "serve", model,
               "--host", "127.0.0.1", "--port", str(int(port)),
               "--served-model-name", alias,
               "--gpu-memory-utilization", str(gpu_memory_utilization),
               "--max-model-len", str(int(context))]
        if kv == "fp8":
            cmd += ["--kv-cache-dtype", "fp8"]
        return cmd
    raise ValueError(f"Sin comando de servidor para el motor {backend_id!r}")


def redact(text, secrets=()):
    """Quita claves/tokens de un texto antes de registrarlo o mostrarlo."""
    out = str(text or "")
    for secret in secrets:
        if secret:
            out = out.replace(str(secret), "***")
    import re

    out = re.sub(r"hf_[A-Za-z0-9]{8,}", "***", out)
    out = re.sub(r"(?i)(--api-key[= ]|api[_-]?key[\"'=:\s]+|Bearer\s+)[^\s\"',}]+",
                 r"\1***", out)
    return re.sub(r"https?://[a-z0-9-]+\.trycloudflare\.com(?::\d+)?(?:/[^\s\"'<>]*)?",
                  "***", out, flags=re.I)
