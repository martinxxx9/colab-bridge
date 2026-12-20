# Decisiones

Registro breve de decisiones de ingeniería. Las decisiones de cada tarea se
documentan también en la descripción de su pull request y en el código.

- El registro de actividad del CLI está en español; con la interfaz en inglés
  se aplica el diccionario EN parcial heredado. La interfaz de escritorio
  traduce sus propios controles y mensajes (EN/ES/GL).
- La API compatible con OpenAI es solo de chat: no se sirve `/v1/embeddings`.
- El muestreo y el soporte de razonamiento se declaran por perfil de modelo
  en `models.py` y se aplican en el motor o en `body`/`capabilities.reasoning`
  del modelo OpenCode (esquema vigente `Config.ModelEncoded`).
- El límite de salida anunciado se aplica como valor por defecto en el motor
  (`-n` en `llama-server` y `max_new_tokens` en `--override-generation-config`
  de vLLM upstream), no como tope duro: un cliente puede pedir otro `max_tokens`.
  En el fork Mistral no se pasa `--override-generation-config` hasta validarlo
  en una VM real.
- La KV de Nemotron Labs Cascade 3 30B A3B en el catálogo (6 KiB/token) se
  deriva de la config pública de `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`:
  `hybrid_override_pattern` tiene 6 capas de atención (`*`) de 52, con
  `num_key_value_heads=2` y `head_dim=128` (KV F16): 6 × 2 × 128 × (K+V) ×
  2 B / 1024 = 6 KiB/token; las capas Mamba no pagan KV por token. El consumo
  real de la VM queda pendiente de medir.
