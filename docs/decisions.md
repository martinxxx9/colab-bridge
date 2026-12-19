# Decisiones

Registro breve de decisiones de ingeniería. Las decisiones de cada tarea se
documentan también en la descripción de su pull request y en el código.

- El registro de actividad del CLI se mantiene en español; la interfaz de
  escritorio traduce sus propios controles y mensajes (EN/ES/GL).
- La API compatible con OpenAI es solo de chat: no se sirve `/v1/embeddings`.
- El muestreo y el soporte de razonamiento se declaran por perfil de modelo
  en `models.py` y se aplican en el motor o en las `options` del proveedor.
- El límite de salida anunciado se impone en el motor (`-n` en `llama-server`
  y `max_new_tokens` en la configuración de generación de vLLM).
