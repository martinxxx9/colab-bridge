# Colab Bridge

Ejecuta un modelo GGUF en una GPU de Google Colab y úsalo desde tu PC. El asistente para Windows permite conectar T3 Code mediante OpenCode o usar un cliente compatible con la API de OpenAI. Cada persona inicia sesión con su propia cuenta de Google.

![Selección de gráfica y tipo de conexión](docs/bridge.png)

## Instalación en Windows x64

1. Abre **Releases** en este repositorio y descarga `Colab-Bridge-Windows-x64.zip` de la última versión. El archivo «Source code» contiene solo el código fuente.
2. Extrae el ZIP completo en una carpeta local. Mantén juntos el ejecutable, la carpeta `runtime` y los demás archivos.
3. Abre **Colab-Bridge.exe**. El ejecutable no está firmado. El paquete incluye Python, PySide6 y el [cliente oficial de Colab](https://github.com/googlecolab/google-colab-cli).
4. Pulsa **Diagnóstico**. Si falta OpenSSH, instala **Cliente OpenSSH** desde las características opcionales de Windows. Para el modo T3 Code, instala también [OpenCode](https://opencode.ai/) y [T3 Code](https://t3.codes/). En modo API puedes prescindir de ambos.

Necesitas Internet y una cuenta con acceso a la GPU solicitada y saldo de unidades de cómputo que permita SSH. Consulta las [restricciones de Colab](https://research.google.com/colaboratory/faq.html). Usa el programa para trabajo interactivo personal. Las máquinas son temporales y la disponibilidad de cada GPU varía.

## Primera sesión

1. Pulsa **Conectar Google**, autoriza la cuenta en el navegador y pega el código en el campo del asistente si se solicita.
2. Elige gráfica y conexión. La primera tarjeta prueba A100, H100 y G4 en orden hasta obtener una máquina. Puedes pedir una GPU concreta. La RAM ampliada afecta a la memoria del sistema.
3. Pulsa **Buscar GPU**. La aplicación se abre en reposo. Si la sesión indicada ya existe, la reutiliza. **El consumo empieza en cuanto Colab asigna la máquina**, incluso mientras eliges el modelo.
4. El asistente consulta la VRAM real con `nvidia-smi`. Selecciona un modelo, cuantización y contexto. La memoria estimada incluye pesos, caché y margen. Si falta memoria, reduce el contexto o elige un modelo más pequeño. La casilla de instalación automática omite este paso.
5. Pulsa **Instalar y conectar**. La VM descarga llama.cpp con CUDA y los pesos de Hugging Face. El programa inicia el servidor, abre un túnel SSH local y prueba el chat y una llamada a una función ficticia. Puedes ver los detalles en **Ver actividad**.
6. Al terminar, pulsa **Liberar GPU** y confirma. Cancelar una operación o cerrar la ventana puede dejar la VM activa. Si la parada falla, revisa las sesiones en Colab. Liberar la GPU descarta los archivos temporales de la VM.

## Conectar una aplicación

### T3 Code y OpenCode

El asistente añade o sustituye el proveedor `colab` en la configuración local de OpenCode. Antes de reescribir un archivo existente crea una copia `.colab-t3.bak`. La reescritura elimina comentarios JSONC. Abre T3 Code, entra en **Settings → Providers → OpenCode → Refresh provider status** y selecciona el modelo de Colab. Si cambias de modelo, vuelve a actualizar la lista.

El chat y las llamadas a herramientas son pruebas distintas. Si aparece «Herramientas sin confirmar», comprueba el modelo con una tarea sencilla antes de confiarle cambios. En una T4, Qwen3 8B Q4_K_M completó una lectura de archivo desde OpenCode. Los demás perfiles son estimaciones, sin garantía de compatibilidad.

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

## Privacidad y diagnóstico

- Los datos de sesión se guardan en `~/.colab-t3` por compatibilidad con el cliente anterior. El estado y, si usas OpenCode, su configuración pueden contener la clave en texto claro. No los compartas. El historial del portapapeles puede conservar la clave copiada.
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
