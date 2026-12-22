# Changelog

## 1.6.4 — 2026-12-22

Correcciones de una auditoría completa de 1.6.3.

### Sesión y procesos

- En un Windows en español, un error de PowerShell al buscar túneles huérfanos ya no se interpreta como números de proceso que cerrar.
- Un trabajo huérfano se detecta también cuando la ruta de instalación lleva acentos, para no dejar la GPU reservada.
- El bloqueo de operaciones ya no se queda puesto en Windows si otro proceso lo estaba leyendo, y un subproceso que hereda la salida no cuelga la aplicación.
- Una VM nueva no hereda la antigüedad de la anterior.
- La recuperación de una sesión lenta, o un llavero que tarda en desbloquearse, ya no se descartan en silencio.
- Un `state.json` guardado con BOM se lee con normalidad.

### Modelos y servidor

- Instalar otro modelo ya no arrastra los archivos, el formato ni el motor del anterior.
- Los GGUF externos reciben el muestreo y el razonamiento de su arquitectura.
- Un Safetensors con shards ausentes se marca incompatible antes de reservar GPU, y un archivo truncado se descarta para volver a bajarlo.
- Antes de abrir un túnel de Cloudflare se cierran los huérfanos que apuntan al mismo puerto.
- Corregida una carrera en los bloqueos del agente remoto y la clave API se escribe sin seguir enlaces simbólicos.

### Aplicación

- Los resultados de chat y benchmark de un modelo anterior no se mezclan con la sesión actual, y salir del panel durante un benchmark no da error.
- Tras reconectar, el panel usa la URL nueva del túnel.
- `configure` no escribe una clave vacía si el llavero está bloqueado.
- Textos corregidos en español, inglés y gallego.

## 1.6.3 — 2026-12-21

- El actualizador vuelve a cambiar los accesos directos a la versión nueva cuando hay más de uno en el escritorio o el menú Inicio. Antes fallaba sin avisar y el acceso seguía abriendo la versión anterior.

## 1.6.2 — 2026-12-21

Correcciones tras auditar 1.6.1: reservas sin confirmar, liberación por inactividad, estimación de VRAM, reintentos y caché de modelos.

### Sesión y GPU

- Si una reserva o instalación falla y no se puede consultar Colab, la aplicación ya no da la GPU por liberada: conserva el aviso, repite la consulta cada minuto y la comprueba de nuevo al abrir. Tras una búsqueda fallida o cancelada consulta otra vez por si Colab asignó la VM tarde.
- **Liberar al estar inactivo** también actúa en las pantallas de GPU y modelo, y cuenta el reposo desde el final de la última operación.
- **Reintentar** con el servidor detenido conserva la clave en el llavero, el cliente, Drive, la cuantización de KV cache, el offload y la visión. En la CLI, `--kv-cache`, `--cpu-offload` y `--vision` se heredan del último `up` del mismo repositorio; `--no-cpu-offload` y `--no-vision` los desactivan.
- En Linux y macOS, cancelar cierra también los procesos hijos en lugar de dejar `colab new` pidiendo una GPU.

### VRAM, descargas y caché

- Una lectura de VRAM fallida se trata como desconocida y no como 0 MiB. KV cache FP8 solo se descuenta de la estimación si la GPU la admite, y el offload MoE vuelve a medir la VRAM libre tras parar el modelo anterior.
- La caché de Drive no se borra cuando Hugging Face no responde y no hay tamaño ni hash con los que comparar.
- La comprobación de disco descuenta los archivos ya completos y elimina los temporales abandonados. Un shard Safetensors corrupto se descarta para que el reintento lo vuelva a bajar.

### Aplicación

- El token de Hugging Face guardado en el llavero también se usa al buscar y consultar modelos.
- La prueba de velocidad no muestra resultados de otra sesión ni da por buena una respuesta cortada. El chat avisa si faltan los datos de conexión.
- Las instalaciones anteriores a 1.6.0 vuelven a servir como copia de rollback, y los accesos directos admiten rutas con comillas tipográficas.

## 1.6.1 — 2026-12-21

Correcciones en la reserva de GPUs de Colab (`G4`, `H100`, `A100`), fallback automático y backoff acotado.

### Reserva de GPU y diagnóstico

- Bloqueo de `--high-mem` (`shape=hm`) en GPUs de forma única (`G4`, `H100`, `L4`), evitando el falso `HTTP 400` (*"no disponible para esta cuenta"*) en `google-colab-cli 0.8.1`.
- Fallback automático de `--high-mem` a forma estándar en `A100`/`T4` ante rechazo (`HTTP 400`) o falta de capacidad (`HTTP 503`/`429`), desactivando `--high-mem` en rondas posteriores si devuelve `HTTP 400`.
- Nueva opción `--fallback` (activada por defecto en **Opciones → Respaldo GPU si no hay stock**) para probar automáticamente GPUs compatibles si la elegida no tiene cupo (`G4 → A100, H100`, `H100 → A100, G4`, `A100 → H100, G4`, `L4 → T4`).
- Backoff acotado en `portable_grab` (`MAX_GRAB_BACKOFF = 120` s en vez de 600 s) para no perder ventanas cortas de disponibilidad.
- Registro del motivo real del fallo (`HTTP 400`/`412`/`503`, `timeout`, `--high-mem`) en el log de reserva.

## 1.6.0 — 2026-12-21

Optimizaciones de rendimiento local/VM, cuantización de KV cache, offload automático MoE, mejoras de productividad en el dashboard y modularización.

### Rendimiento local y VM

- Inspección de procesos en Windows mediante Win32 API (`ctypes`: `OpenProcess`, `GetExitCodeProcess`, `GetProcessTimes`) en `win32_proc.py`, evitando lanzar `tasklist`/`powershell.exe` repetidamente.
- Verificación SHA-256 acelerada en `remote/agent.py` con `hashlib.file_digest`, hashing paralelo de shards Safetensors y sidecar `.colab-t3-verified.json` (`0o600`) para reutilizar cachés verificadas sin re-hashear decenas de GiB.
- Instalación de dependencias en la VM con `uv pip install` cuando está disponible (con fallback a `pip`) y entornos virtuales aislados por motor (`vllm` y `vllm-mistral-fork`).

### KV cache cuantizada y offload automático MoE

- Selector de cuantización de KV cache (`F16`/`Q8_0`/`Q4_0` en GGUF con `-ctk`/`-ctv`/`-fa on`; `auto`/`FP8` en vLLM para GPUs CC ≥ 8.9) con recálculo dinámico de VRAM y contexto.
- Offload automático CPU/RAM (`--cpu-offload` / `--n-cpu-moe`) para modelos MoE grandes (`requires_offload`) cuando la VM dispone de VRAM + RAM suficiente (`MemAvailable`).

### Dashboard y gestión de credenciales

- Botón **Copiar config** con snippets listos para pegar en **Cline** (JSON), **Continue** (YAML) y **Open WebUI** (JSON) usando los límites reales de la sesión.
- **Opciones → Token de Hugging Face…** para guardar `HF_TOKEN` en el llavero del sistema (con prioridad de variable de entorno si está definida).
- **Benchmark rápido** integrado en el dashboard (TTFT, velocidad de generación en tok/s y tiempo total vía streaming).
- **Cambio de modelo en caliente (hot-swap)** manteniendo la VM/GPU activa sin liberar la sesión.
- **Auto-liberación por inactividad** configurable en Opciones (`Off`, `30 min`, `60 min`, `120 min`).

### Refactor y empaquetado

- Extraídos `ui_theme.py`, `ui_widgets.py` y `win32_proc.py` desde `studio.py` y `colab_t3.py` manteniendo re-exports y actualizando `build_windows.py` y `bridge.REQUIRED_INSTALL_FILES`.

## 1.5.7 — 2026-12-21

Catálogo con Muse Glimmer 1.5 30B Cyber (`Q3_K_M`, 3 bits) y muestreo recomendado de Muse Glimmer.

### Catálogo

- Se añade «Muse Glimmer 1.5 30B Cyber» (`sergiogmn/Muse-Glimmer-1.5-30B-Cyber-GGUF`, archivo `Muse-Glimmer-1.5-30B-Cyber-Q3_K_M.gguf`, 16.26 GiB / 17.46 GB, `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` de 1.91 GiB, KV conservadora de 52 KiB/token, contexto de 1 048 576 tokens, licencia Apache-2.0, no gated) y el perfil de muestreo recomendado de Muse Glimmer (`temperature=1.0`, `top_p=0.95`, `top_k=64`).

## 1.5.6 — 2026-12-20

Correcciones de la auditoría 1.5.5 (PRs #37, #38, #39, #40 y #41). Pendiente de verificación en VM real para los casos señalados.

### Sesión, túnel y seguridad

- Adopción huérfana GGUF/vLLM estricta por `repo` y `--mmproj`, `stop` con validación de puertos (`1..65535`) y comprobación de `port_hint` antes de borrar estado o `.api-key`, reintentos en `reconnect` sin destruir el túnel por timeouts transitorios, comprobación de `starttime` en locks (CLI y agente), liberación segura de tareas con efectos en UI y chequeo de disco y `--max-wait`/ambigüedad antes de parar o pedir otra GPU (#41).
- `Studio.open_opencode` usa `colab_env()` (sin `HF_TOKEN`, límite documentado en macOS); `state.json` en migración parcial, log `.1` del túnel SSH y logs remotos quedan en `0600` sin seguir symlinks; el estado rechaza caracteres de control C0/DEL/C1 y se carga bajo `state.lock`; saneado de `.bak` antiguos con clave (#39).
- El CLI infiere modelos `gated` antes de reservar GPU, valida el token remoto con `0600` bajo `action_lock` y avisa si falla su limpieza tras un aborto; validación estricta de `repo`, tipos y `load_timeout` antes de descargar o arrancar (#38).

### Visión, estimaciones y rendimiento

- Los modelos con proyector `mmproj` (Glimmer) quedan ligados a llama.cpp `b13489` en cliente y agente, de modo que un tag anterior heredado no se usa con ellos (#38).
- El parser de tools y de razonamiento se decide por arquitectura/`model_type` exactos verificados (respetando `vllm-mistral-fork` y evitando `qwen3` en `Qwen3.5` y `Cascade 3`), con `model_type` propagado de punta a punta y validación previa del parser en vLLM; smoke de visión más robusto (#38).
- La detección de visión exige `vision_config`/`vision_tower` no vacíos y reconoce Mistral3 y Llama4 por arquitectura/`model_type`; un GGUF con `--vision` sin `mmproj` no lanza smoke de imagen (#40).
- El presupuesto de VRAM del 0.92 se aplica de forma coherente en estimaciones, compatibilidad y arranque de vLLM; `--kv-unknown` fuerza los 512 KiB/token conservadores frente a herencia de KV conocida; emparejamiento de `mmproj` genérico por familia normalizada (shards y variantes como `i1`); caché Drive verifica tamaño/SHA-256 (o hash solo si falta tamaño); limpieza de destino solo con marcador reconocible; cotas en HTTP (`_open_with_deadline`), `latest()` y salidas/logs sin bloquear el pipe (#37).
- El muestreo de descargas HF se limita al destino y al `.incomplete` activo más reciente del archivo esperado; `ensure_hf_hub` verifica versiones exactas instaladas; el posible falso stall si `hf_xet` escribe fuera de esas rutas queda pendiente de verificar en VM (#39).

### Catálogo e interfaz

- El catálogo valida coherencia (duplicados, shards completos, tamaños, `kv_kib`) y una fila mala se omite con aviso en vez de tumbar el sync o caer en silencio al catálogo empaquetado; la KV de Nemotron Cascade 3 queda documentada desde la config pública (6 KiB/token), pendiente de medir en VM (#40).
- `down` solo da una sesión por desaparecida con el marcador explícito de `colab sessions`; `reconnect` re-guarda OpenCode aunque la URL no cambie; la alerta de servidor detenido no salta con el endpoint online (#40).
- La pantalla de conexión muestra salida máxima y si la visión está activa usando `connection_details` (#40).

## 1.5.5 — 2026-12-20

Corrección de concurrencia al romper locks caducados.

### Estabilidad

- Corregida una carrera al romper un lock caducado que podía renombrar un lock recién creado y dejar bloqueada la siguiente operación hasta agotar el timeout. La restauración ya no pisa otro lock vigente y cada dueño retira su propio token aunque haya sido movido a un claim temporal. Aplicado a la CLI y al agente remoto.

## 1.5.4 — 2026-12-20

Catálogo con la variante mixta experimental de Nemotron Labs Cascade 3 30B A3B.

### Catálogo

- Se añade la variante mixta experimental `cascade-3-Q4_0-experts-Q8_0.gguf` (17.60 GiB, Q4_0 en los expertos enrutados, Q8_0 en 118 tensores y F32 en el resto, misma arquitectura híbrida Mamba/MoE de 30B totales / 3B activos, contexto de 1 048 576 tokens, licencia OpenMDW-1.1) de Nemotron Labs Cascade 3 30B A3B como segunda entrada GGUF del repositorio, con razonamiento activado y muestreo recomendado (temperatura 1.0, top_p 0.95, top_k 0). No sustituye a `cascade-3-Q4_K_M.gguf`.

## 1.5.3 — 2026-12-20

Catálogo de 2026 con Qwen3.5 9B/4B para T4 y Nemotron Labs Cascade 3.

### Catálogo

- El catálogo mantiene solo modelos de 2026 y añade Qwen3.5 9B y Qwen3.5 4B (GGUF Q4_K_M con visión, 262 144 tokens de contexto) como opciones modernas para una T4; Qwen3.5 9B es el modelo sugerido en T4.
- Qwen3.5 4B y Qwen3.5 9B salen de «Más modelos» al pasar al catálogo principal.
- Se añade Nemotron Labs Cascade 3 30B A3B (GGUF Q4_K_M comunitario de 22.83 GiB, 30B totales / 3B activos, contexto de 1 048 576 tokens, licencia OpenMDW-1.1) con razonamiento activado y muestreo recomendado (temperatura 1.0, top_p 0.95, top_k 0). No cabe en T4/L4; requiere A100 40 GB o superior.

## 1.5.2 — 2026-12-19

Visión de Muse Glimmer 1.5 (mmproj en el catálogo, pin de llama.cpp actualizado a b13489).

### Visión

- La entrada «Muse Glimmer 1.5 30B (Meta INT4)» del catálogo ahora incluye el proyector `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (1.55 GiB), habilitando visión de imágenes con llama.cpp b13489 (PR ggml-org/llama.cpp#35153); el puente no ofrece ruta de vídeo.
- El pin de llama.cpp se actualiza de b13335 a b13489, con SHA-256 verificados de los assets CUDA 12.8 x64.
- El smoke de visión funciona para Glimmer con el checkbox «Visión» marcado, degradando a texto con aviso si falla.

## 1.5.1 — 2026-12-19

Resumen de la auditoría 1.5.0 integrada en las PR #27 (parte 1), #28 (parte 2) y #26 (parte 3).

### Seguridad y sesión

- `check_endpoint` y la apertura o reutilización del túnel público cloudflared exigen 401/403 con clave ausente o falsa: si el motor no exige auth, se aborta sin exponer el túnel.
- Adopción de servidores remotos huérfanos endurecida: sin `rotate_key` ni `--restart`, exige PID, identidad de proceso y cmdline de motor/modelo, escribe `.api-key` 0600 también para vLLM, detiene el cloudflared huérfano del puerto y fija un `instance_id` estable.
- Parada honesta: `terminate_pid` distingue parado / no era mío / no se pudo parar, espera a que grupo y puerto queden libres, y `down` conserva credencial y estado si la parada no confirma; UI recuperable con servidor caído y VM viva, y `reconnect` actualiza OpenCode tras validar el endpoint público.
- El agente valida antes de descargar: whitelist de `reasoning_parser`, rangos finitos de sampling, límites de contexto/salida y rechazo de combinaciones backend/formato incoherentes.

### Token HF e instalación

- El token HF solo viaja para modelos gated y ya no en PARAMS: la UI marca `--needs-hf-token`, el CLI bloquea sin token antes de reservar y lo sube con `colab upload` a un archivo temporal 0600 que el agente valida, consume y borra.
- No se reenvían el token HF ni el catálogo en redirects no confiables (cabeceras no redirigidas y opener que solo admite https en hosts esperados); el HEAD del catálogo sigue redirects controlados y codifica rutas UTF-8.
- Las fichas muestran licencia y acceso gated; el token se redacta en salidas/logs y no se hereda en subprocesos (run_stream/run_capture, túnel SSH, taskkill, cloudflared).
- Limpiezas protegidas (staging propio marcado, solo se borra lo marcado o reconocible) y mutex en `install()`; locks locales y remotos que no rompen locks con dueño vivo, con heartbeat remoto y deadlines por kind y del HEAD del catálogo.
- Pins exactos solo de las dependencias directas (huggingface_hub/hf-xet, vLLM, fork Mistral y google-colab-cli); llama.cpp se re-extrae desde archivos verificados por SHA-256 y vLLM valida el árbol del paquete antes de reutilizarlo.

### API, visión y rendimiento

- La visión se respeta en Safetensors y degrada a texto con aviso honesto ante fallo, sin anunciar visión que no funciona.
- El parser de tools se elige por coincidencia de arquitectura, model_type y repositorio.
- Las descargas HF muestrean cada 2-5 s el destino y los archivos incompletos, con heartbeat durante hash/extracción; se verifica el hash tras la descarga y de nuevo en cada `up`.
- Login con timeouts generosos (900 s) e idle watchdog (600 s).
- Presupuesto de VRAM del 0.92 en las estimaciones de contexto y derivación de contexto/KV para GGUF y vLLM.

## 1.5.0 — 2026-12-19

Resumen de la revisión completa integrada en las PR #21, #22, #23, #24 y #25.

### Seguridad y credenciales

- La API key remota ya no se pasa por argumentos ni se imprime en logs: llama-server la lee de un archivo `0o600`, vLLM de `VLLM_API_KEY` y el estado local/remoto y la configuración de OpenCode usan permisos restringidos. Se añaden redacción de secretos, validación estricta de entradas y URLs, límites de tamaño/tiempo en HTTP y protección frente a resultados falsificados con nonce.
- Túneles y procesos se verifican por identidad real (PID, línea de comandos, inicio); los túneles públicos cloudflared son explícitos y rotan la clave, mientras SSH reintenta antes de matar. Dependencias críticas (llama.cpp, vLLM, fork Mistral, cloudflared) quedan fijadas por versión/commit y SHA-256.
- El llavero distingue credencial ausente de error/bloqueo, limpia referencias obsoletas y no guarda secretos provisionales; los locks de estado/configuración son exclusivos y reentrantes.

### Sesión, GPU y descargas

- Las descargas de Hugging Face a la VM tienen watchdog real que termina el subproceso ante stall o deadline, progreso fiable con línea base, reanudación y comprobación de tamaño/hash de los archivos.
- El polling de sesión y estado es monotónico, sin solapamientos, con deadlines, backoff y recuperación/adopción de servidores y túneles verificados; se comprueban puertos y espacio antes de parar o descargar, y se limpian procesos/túneles huérfanos.
- La UI calcula la edad real de la sesión, avisa cerca del límite de Colab y mantiene logs acotados/rotados sin bloquearse.

### Instalación, estado y catálogo

- La instalación/actualización de Windows verifica el manifiesto SHA-256 del paquete, instala en paralelo con rollback y valida versiones antes de reutilizar o limpiar instalaciones.
- El estado local se valida y normaliza, pone en cuarentena archivos corruptos y protege estados de versiones más nuevas sin sobrescribirlos.
- El catálogo se valida de forma estricta al cargar y sincronizar (con fallback al incluido), comprueba archivos por HEAD sin confundir 404 con errores de red y conserva licencias, modelos gated/offload, límites de contexto y manifiestos de shards.

### API, interfaz, i18n y pruebas

- La API añade perfiles de muestreo/razonamiento y tool parsers por modelo, límites de contexto (incluido el lector de cabecera GGUF para modelos externos), validación de rangos y esquema vigente de OpenCode (`body` y `capabilities.reasoning`).
- La interfaz se construye de forma diferida sin bloquear el primer pintado, no usa el llavero en el hilo UI, reutiliza un único diálogo de chat, anuncia errores con reintento/copia y mejora foco, contraste, accesibilidad, preferencias y reducción de movimiento.
- Se completa la traducción EN/ES/GL, el CLI localiza sus textos y la suite/CI cubre Ubuntu y Windows con herramientas fijadas, cobertura y build del paquete.
- En Windows, cancelar o cerrar una operación deja de esperar la gracia de 5 s cuando el `taskkill` suave falla y escala inmediatamente a `/F` (PR #25).
