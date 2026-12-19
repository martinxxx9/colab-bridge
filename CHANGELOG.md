# Changelog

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
