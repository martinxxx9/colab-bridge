# Colab Bridge

Ejecuta un modelo GGUF en una GPU de Google Colab y úsalo desde tu PC. El asistente para Windows permite conectar T3 Code mediante OpenCode o usar un cliente compatible con la API de OpenAI. Cada persona inicia sesión con su propia cuenta de Google.

![Selección de gráfica en tema oscuro](docs/bridge.png)

![Guía paso a paso de la aplicación](docs/guide.png)

> **Interfaz, idioma y tema:** la aplicación abre por defecto en **inglés** y en **tema oscuro**. Puedes cambiar a español en **Options → Language → Español** y alternar el tema en **Options → Dark theme**. En esta guía se usan los nombres en español; entre paréntesis aparece el texto en inglés cuando ayuda a localizarlos. Tema claro disponible en `docs/bridge-light.png`.

## Instalación en Windows x64

1. Abre **Releases** en este repositorio y descarga `Colab-Bridge-Windows-x64.zip` de la última versión. El archivo «Source code» contiene solo el código fuente.
2. Extrae el ZIP completo en una carpeta local. Mantén juntos el ejecutable, la carpeta `runtime` y los demás archivos.
3. Abre **Colab-Bridge.exe**. El ejecutable no está firmado. El paquete incluye Python, PySide6 y el [cliente oficial de Colab](https://github.com/googlecolab/google-colab-cli).
4. Pulsa **Diagnóstico**. Si falta OpenSSH, instala **Cliente OpenSSH** desde las características opcionales de Windows. Para el modo T3 Code, instala también [OpenCode](https://opencode.ai/) y [T3 Code](https://t3.codes/). En modo API puedes prescindir de ambos.

Necesitas Internet y una cuenta con acceso a la GPU solicitada y saldo de unidades de cómputo que permita SSH. Consulta las [restricciones de Colab](https://research.google.com/colaboratory/faq.html). Usa el programa para trabajo interactivo personal. Las máquinas son temporales y la disponibilidad de cada GPU varía.

## Linux y macOS · experimental

Descarga el código fuente, extrae el archivo y ejecuta `sh run-bridge.sh` desde esa carpeta. Necesitas Python 3.12, OpenSSH y un llavero del sistema desbloqueado. En Linux instala también el soporte de entorno virtual de Python y un servicio de secretos compatible con Secret Service. El lanzador crea un entorno local e instala Qt y keyring. Abre **Opciones → Preparar** antes del primer uso. Estas plataformas se distribuyen como código fuente y están pendientes de pruebas en equipos nativos.

## Guía paso a paso

Pulsa **Guía paso a paso** (**Step-by-step guide**) en cualquier pantalla y elige en el desplegable:

- **La aplicación · Colab Bridge**: explica cómo funciona la propia app, pantalla por pantalla (conectar Google, elegir gráfica, modelo, conexión, vigilar y liberar, opciones e idioma).
- **Conectar: T3 Code**, **OpenCode**, **Cline**, **Continue**, **Open WebUI**, **Python**, **curl** y **API compatible con OpenAI**: pasos de cada conexión, incluida la intervención manual que necesita cada una.

La tarjeta resaltada con «▶ Estás aquí» indica el paso en el que te encuentras. Puedes consultar otra guía sin cambiar el destino de tu sesión.

| Momento | Tu intervención | Qué hace Colab Bridge |
|---|---|---|
| Cuenta | Autoriza Google y pega el código cuando se solicite | Comprueba la cuenta y consulta el saldo |
| Reserva | Elige GPU, conexión y espera máxima | Solicita una VM y mide la memoria |
| Modelo | Selecciona un perfil o activa la selección automática | Descarga los pesos e inicia llama.cpp |
| Drive opcional | Revisa el permiso en Google y pulsa Enviar al terminar | Monta Drive y conserva los pesos en MyDrive/ColabBridge/models |
| Cliente | Sigue la guía del cliente elegido y envía un mensaje | Verifica el chat, prueba herramientas y abre el túnel SSH |
| Fin | Pulsa Liberar GPU o activa la liberación al cerrar | Solicita la parada y muestra cualquier fallo |

Drive concede acceso a la VM y usa espacio de tu cuenta. Actívalo solo si confías en el código y los archivos de esa máquina. Si falla, vuelve a Gráficas y desmarca Drive. Al usar la caché se reutilizan pesos del mismo nombre. Borra la copia de Drive si necesitas forzar otra descarga.

## Primera sesión

1. Pulsa **Conectar Google**, autoriza la cuenta en el navegador y pega el código en el campo del asistente si se solicita.
2. Elige gráfica y conexión. La primera tarjeta prueba A100, H100 y G4 en orden hasta obtener una máquina. Puedes pedir una GPU concreta. La RAM ampliada afecta a la memoria del sistema.
3. Pulsa **Buscar GPU** (**Find GPU**). La aplicación se abre en reposo. Si la sesión indicada ya existe, la reutiliza. **El consumo empieza en cuanto Colab asigna la máquina**, incluso mientras eliges el modelo. Mientras busca, el botón rojo **Cancelar búsqueda** detiene la espera.
4. El asistente consulta la VRAM real con `nvidia-smi`. Selecciona un modelo, cuantización y contexto. La memoria estimada incluye pesos, caché y margen. Si falta memoria, reduce el contexto o elige un modelo más pequeño. La casilla de instalación automática omite este paso.
5. Pulsa **Instalar y conectar**. La VM descarga llama.cpp con CUDA y los pesos de Hugging Face. El programa inicia el servidor, abre un túnel SSH local y prueba el chat y una llamada a una función ficticia. Puedes ver los detalles en **Ver actividad**.
6. Al terminar, pulsa **Liberar GPU** y confirma. Cancelar una operación o cerrar la ventana puede dejar la VM activa. Si la parada falla, revisa las sesiones en Colab. Liberar la GPU descarta los archivos temporales de la VM.

## Conectar una aplicación

### T3 Code

El asistente añade o sustituye el proveedor `colab` en la configuración local de OpenCode. Antes de reescribir un archivo existente crea una copia `.colab-t3.bak`. La reescritura elimina comentarios JSONC. Abre T3 Code, entra en **Settings → Providers → OpenCode → Refresh provider status** y selecciona el modelo de Colab. Si cambias de modelo, vuelve a actualizar la lista.

El chat y las llamadas a herramientas son pruebas distintas. Si aparece «Herramientas sin confirmar», comprueba el modelo con una tarea sencilla antes de confiarle cambios. En una T4, Qwen3 8B Q4_K_M completó una lectura de archivo desde OpenCode. Los demás perfiles son estimaciones, sin garantía de compatibilidad.

### OpenCode independiente

Selecciona **OpenCode**. Tras la instalación pulsa **Abrir OpenCode**, elige tu proyecto y selecciona el modelo con `/models`. En macOS ejecuta `opencode` en la terminal que se abre. También puedes copiar un comando de prueba para ejecutarlo en tu proyecto. No necesitas instalar T3 Code.

### Cline, Continue y Open WebUI

Estos perfiles muestran los pasos para configurar cada cliente manualmente. Cline usa OpenAI Compatible. En Continue usa el proveedor openai con apiBase, apiKey y model. En Open WebUI configura una conexión OpenAI local. Desde un contenedor, localhost puede apuntar al propio contenedor. Evita exponer el túnel a Internet.

### API compatible con OpenAI

Elige este modo antes de buscar la GPU para dejar intacta la configuración de OpenCode. En la pantalla de conexión copia la URL base, el identificador de modelo y la clave en tu cliente local. El endpoint habitual es `http://127.0.0.1:18080/v1`. Se usa una clave generada localmente, sin cuenta de OpenAI. Las peticiones viajan a la VM de Colab por SSH.

Desde la carpeta extraída puedes probar [Python](examples/chat.py) en PowerShell con el intérprete incluido.

```powershell
.\runtime\python.exe .\examples\chat.py
```

Para [curl](examples/chat.sh), abre Git Bash en esa carpeta y ejecuta el siguiente comando. El ejemplo utiliza el puerto local predeterminado.

```bash
bash examples/chat.sh
```

Ambos ejemplos solicitan el identificador y la clave de forma interactiva y envían una operación aritmética a `/v1/chat/completions`. La API implementa las funciones que admite llama.cpp. Cada cliente puede requerir opciones distintas.

## Sesión y opciones

El panel consulta VRAM, temperatura y uso cuando la GPU los expone. La velocidad corresponde a la última generación medida. **Probar chat** envía los mensajes al modelo y conserva en memoria hasta seis intercambios para el contexto. El saldo y la tasa son los de toda la cuenta. Las horas estimadas dependen del consumo actual y no garantizan la duración de la VM.

Al abrir, el asistente comprueba si puede recuperar el modelo anterior. Si el servidor sigue activo y cae SSH, intenta restablecerlo sin solicitar otra máquina. La sesión de Colab se llama `colab-bridge` por defecto. El botón **Liberar GPU** (**Release GPU**) solo está activo cuando hay una VM en uso: al arrancar se consulta `colab sessions` y, tras cancelar una búsqueda, se verifica si la VM llegó a crearse. El botón rojo **Cancelar búsqueda** (**Cancel search**) detiene la espera local y comprueba el estado real de la sesión.

**Opciones** (**Options**) permite desactivar los reintentos, cambiar entre **English** y **Español**, alternar el tema oscuro o claro, actualizar el catálogo y activar **Liberar GPU al cerrar**. Esta opción requiere un cierre normal con sesión detectada. Si hay una tarea en marcha, cancélala y confirma después la parada. Un bloqueo del equipo o el cierre forzoso pueden dejar la sesión activa.

**Ver actividad** (**View activity**) abre la consola **ACTIVIDAD DEL CLI**, con fondo oscuro, texto monoespaciado y colores por tipo de línea (pasos, confirmaciones y errores), además de botones **Copiar** y **Limpiar**. La consola se muestra u oculta sin perder el contenido y es la forma recomendada de revisar qué está haciendo el programa.

Al iniciar se consulta GitHub para actualizar el catálogo y detectar versiones nuevas. Se conserva el catálogo local si falla la conexión. En Windows, al aceptar una actualización se descarga, verifica y extrae el ZIP en una carpeta nueva. Cierra la versión anterior y abre el nuevo ejecutable. En Linux y macOS consulta la nueva versión en GitHub. Puedes desactivar ambas comprobaciones en **Opciones**.

## Privacidad y diagnóstico

- La interfaz genera una clave nueva al instalar el modelo y la guarda en el llavero del sistema. Los perfiles T3 Code y OpenCode también escriben una copia en su configuración local. Al liberar la GPU se retira la entrada si aún contiene esa clave. No compartas la configuración, sus copias de seguridad, el historial del portapapeles ni la carpeta `~/.colab-t3`. El cliente de terminal sin `--secure` y versiones anteriores pueden guardar claves en el estado local.
- La GUI usa SSH privado. El cliente de terminal conserva una opción Cloudflare que puede generar una URL pública. Especifica `--tunnel ssh` al usar la terminal para limitar la conexión al túnel local.
- Si no hay capacidad, cambia de GPU o inténtalo más tarde. Si falla la descarga, revisa **Registros** y el espacio en la VM. El buscador admite repositorios públicos con GGUF completos de un solo archivo. Comprueba la licencia del modelo antes de usarlo.

## Desarrollo

Desde una copia limpia del repositorio en Windows x64 con Python 3.12 y Git Bash, ejecuta en PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe studio.py
```

El botón **Preparar** instala el cliente en un entorno aislado y descarga [colab-grab](https://github.com/GodGMN/colab-grab) para ejecutar desde el código fuente. La versión portátil adapta el algoritmo a Python. Para generar el ZIP usa `.\.venv\Scripts\python.exe build_windows.py` con .NET Framework 4 y acceso a Internet. Compila en una carpeta limpia sin un directorio `dist` previo.

Consulta la [licencia MIT](LICENSE) y los [avisos de terceros](THIRD_PARTY.md). Proyecto independiente de Google.
