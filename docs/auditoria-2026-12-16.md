# Auditoría de Colab Bridge

Base `4e46f2f`. Descubrimiento de 04:05:33 a 04:20:33 (Madrid), 15 minutos. Las líneas corresponden a la base. S indica un cambio local, M afecta a varios estados o funciones y L requiere validación adicional. No se reprodujeron fallos críticos.

## Hallazgos corregidos

| Prioridad | Tipo | Esfuerzo | Ubicación | Evidencia, impacto y corrección |
|---|---|---|---|---|
| Alto | Bug | S | studio.py 899–911 | Enviar daba AttributeError antes de la petición. El historial usa QPlainTextEdit y trata la respuesta como texto plano. |
| Alto | Bug | M | studio.py 533–537, 817–832, 1382 | Una sesión válida quedaba esperando porque pending bloqueaba el resultado. Se acepta la recuperación vigente, se descartan resultados superados y se consulta Colab si falla. Una consulta vacía prevalece sobre el estado local. |
| Alto | Bug | M | studio.py 1120–1143 | Una búsqueda vacía permitía instalar el Qwen anterior. Se vacía la selección al iniciar y se mantiene desactivada hasta obtener resultados o volver al catálogo. |
| Alto | Bug | M | colab_t3.py 1895–1947 | Parar B cerraba el túnel de A. Un error de stop también lo cortaba mientras la VM podía seguir facturando. La limpieza exige confirmación y coincidencia de sesión. |
| Alto | Bug | S | examples/chat.py 16–18 | La solicitud de ejemplo reenviaba la clave tras una redirección. La cabecera solo se envía al destino inicial. |
| Alto | Bug | M | studio.py 752–759 | Una URL OAuth dividida entre lecturas aparecía en la actividad. Se enmascara la línea reconstruida y se omiten fragmentos excesivos. |
| Alto | Bug | M | remote/agent.py 379–410 | Tras interrumpir CUDA, el reintento ejecutaba cero descargas. Se marca cada extracción completa y se vuelve a intentar la pendiente. Una caché anterior sin marcas se actualiza una vez. |
| Medio | Bug | S | colab_t3.py 1794–1809 | configure no persistía configured y la limpieza podía dejar el proveedor instalado. Se guarda el estado después del éxito. |
| Medio | Bug | S | remote/agent.py 581–592 | restart devolvía reused con la misma configuración. Se respeta el reinicio explícito. |
| Medio | Bug | S | models.py 33–56 | Un perfil Q6 guardaba Q4 y podía reutilizar otro fichero. Se propaga la cuantización al construir los argumentos. |
| Medio | Bug | S | models.py 64–77 | Se ofrecían repositorios restringidos o archivos de 128 bytes que el agente rechaza. Se filtran por acceso y tamaño mínimo de 1 MiB. |
| Medio | Bug | S | studio.py 1676–1688 | Si la operación terminaba durante la confirmación, se leía pid de None. Se comprueba de nuevo la identidad y estado del proceso. |
| Medio | Bug | M | studio.py 1007–1032, 1211 | A 640 px sobraban 108 px horizontales sin pantalla y al 125 % en Windows sobraban 3 px verticales a 1120×900. Los controles se apilan y los márgenes se adaptan. |
| Medio | Bug | S | bridge.py 135–137, studio.py 837 | Dos actualizaciones simultáneas provocaron FileNotFoundError. Cada descarga tiene su temporal, se evita reescribir datos idénticos y la actualización manual refresca la lista local. |
| Medio | Bug | M | studio.py 1303–1324, 1373 | Un timeout de saldo marcaba el servidor desconectado sin probarlo. Dos pausas de 2,4 s omitieron dos sondeos. Se separan las consultas y se compara con el siguiente plazo monotónico. |
| Medio | Mejora | S | studio.py 1528–1571 | Tras 8.000 líneas de 253 caracteres, el búfer alcanzaba 2.024.000 caracteres. Se limita la ventana a 65.536 conservando indicadores. El último bloque de 2.000 pasó de 1,81 a 0,23 s en esta máquina. |
| Medio | Mejora | S | studio.py 1382, 1474 | El arranque leía el estado cuatro veces y podía consultar el llavero en cada lectura. Ahora lo carga una vez. |
| Medio | Mejora | S | catalog.json | El menor Q4 pesaba 4,36 GiB. Se añaden Qwen2.5 Coder 3B y Qwen3 4B Instruct 2507 en Q4 y Q6. Se verificaron nombres y tamaños públicos, sin inferencia real. |
| Bajo | Bug | S | models.py 33 | Un nombre sin caracteres latinos producía un alias iniciado por guion y argparse salía con código 2. Se usa model como alternativa. |
| Bajo | Mejora | S | build_windows.py 30, 60–87 y tests | Mypy daba cinco errores y Ruff F señalaba cinco variables o imports sin uso. Se separa la variable del ZIP de Python de la ruta de salida, se aclara la importación opcional y se eliminan variables sobrantes. |

## Reproducción

Con Python 3.12 y las dependencias del README, ejecutar `python -m unittest discover -s tests` y `python build_windows.py` en una copia limpia. Para la matriz usar `QT_QPA_PLATFORM=windows` y `offscreen` con `QT_SCALE_FACTOR` en 1, 1.25, 1.5 y 2. Se usaron datos simulados y directorios de estado temporales. En la base pasaron 58 pruebas en Windows al 100 %. Fallaba una con escalado y dos sin pantalla. La prueba de estabilidad de cinco minutos mantuvo 78 widgets en 300 ciclos y entre 123 y 127 MiB.

Análisis sobre los 12 archivos Python con Ruff 0.17.7 (`check --select E9,F`) y mypy 2.4.1 (`--ignore-missing-imports --explicit-package-bases`). Mypy no comprueba todo el código sin anotaciones ni las dependencias sin tipos disponibles.

La compilación final limpia pasó las comprobaciones del ZIP extraído, incluida la CLI. Los 21 archivos de aplicación y documentación del paquete coincidieron con el árbol de trabajo. Pasaron 75 pruebas en cada una de las ocho configuraciones, 600 ejecuciones en total. Ruff E9/F, mypy con las opciones indicadas y git diff --check terminaron sin errores.

## Propuestas pendientes

| Prioridad | Tipo | Esfuerzo | Evidencia y siguiente paso |
|---|---|---|---|
| Medio | Mejora | L | Ruff completo bajó de 82 a 65 diagnósticos. Revisar por separado los bloques de excepción, por ejemplo colab_t3.py 173 y 248, distinguiendo limpieza opcional de fallos que requieren aviso. Evitar exponer datos del usuario al registrar excepciones. |
| Bajo | Mejora | L | Jedi ocupa 5.620 de las 9.417 entradas del ZIP. La extracción tardó 4,36–4,38 s. Antes de excluir recursos, comparar un paquete experimental probando IPython, Jupyter y la CLI con una VM desechable. |
| Bajo | Mejora | M | build_windows.py 20–33 reutiliza dependencias si existe colab_cli. Mantener la compilación limpia indicada en el README. Para builds incrementales, validar un hash de requirements-win.txt y preparar un runtime nuevo cuando cambie. |

Queda probar en una VM autorizada el acceso de Google, la descarga CUDA interrumpida, el chat real y la liberación de la sesión. No se modificó la instalación del escritorio ni se publicó una versión.
