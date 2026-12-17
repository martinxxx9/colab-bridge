# Colab Bridge multimotor

Colab Bridge ejecuta modelos GGUF con llama.cpp y modelos Safetensors con
vLLM, manteniendo la misma API compatible con OpenAI, el túnel SSH y la
integración con T3 Code/OpenCode.

## Motores

| Formato | Motor | Cuándo |
|---|---|---|
| GGUF | llama.cpp | Flujo histórico, intacto. La cuantización Q4_K_M/Q6_K solo aplica aquí. |
| Safetensors con `config.json` | vLLM upstream | Solo arquitecturas conocidas (Qwen, Llama, Mistral, Mixtral, Gemma, DeepSeek, Phi, GPT-OSS…). El resto se muestra incompatible, sin simular soporte. |
| Safetensors nativo Mistral (`params.json` + `tekken.json`) | Fork oficial de vLLM de Mistral | Referencia fijada; se instala solo en la VM de Colab y solo si se elige un modelo así. |

SGLang y Transformers están registrados como motores futuros, pero no se
ofrecen: a 2026-12-17 no soportan el checkpoint nativo de NemoChonk.
Nunca se activa `trust_remote_code` ni se ejecuta código de un repositorio;
del buscador de Hugging Face solo se descargan pesos y
configuración/tokenizador.

## Descarga y GPU

Los pesos se descargan directamente de Hugging Face a la VM (sin pasar por
el PC local), solo los archivos necesarios, con progreso, velocidad,
porcentaje, reanudación y comprobación de espacio. Una copia completa en
la VM o en la caché opcional de Drive se reutiliza.

Antes de descargar se comprueban GPU, compute capability, VRAM libre, RAM
y disco. La estimación incluye pesos (en MoE, los parámetros totales),
KV cache y runtime; el contexto se reduce si hace falta y una GPU
incompatible se rechaza sin descargar el modelo.

## Mistral NemoChonk Nano 95B-A7B Preview

- 95,2B parámetros totales / 6,7B activos, contexto 1M, texto+imagen.
- 58,94 GiB en 4 shards Safetensors; tronco MXFP8 + expertos MXFP4.
- Única vía documentada: fork oficial de vLLM de Mistral.
- Compatible: H100/H200 (SM90) y Blackwell SM100/103.
- Incompatible: A100 (SM80, aunque tenga 80 GB), L4 y T4.
  G4/RTX PRO 6000 (SM120): no validada, se trata como incompatible.
- En H100 de 80 GB el contexto automático baja a ~512k tokens para dejar
  memoria a la KV cache.
- Instalación pesada en la VM: Python >=3.11,<3.15, CUDA 13.x, wheel
  precompilada fijada. No se ha probado en una sesión real de Colab.

Para probarlo sin gastar unidades: pide solo H100 (no la tarjeta flexible
ni la instalación automática), comprueba que NemoChonk aparece compatible
en la pantalla de modelo y solo entonces pulsa «Instalar y conectar».
