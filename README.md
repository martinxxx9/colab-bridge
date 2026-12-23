# Colab Bridge

**English** · [Español](#español)

<a id="english"></a>
## English

Run a GGUF or Safetensors model on a Google Colab GPU and use it from your PC. The Windows assistant lets you connect T3 Code through OpenCode or use any client compatible with the OpenAI API. Everyone signs in with their own Google account.

![GPU selection in dark theme](docs/bridge.png)

![Model selection with engine and KV cache controls](docs/models.png)

![Active session dashboard with Copy config, Change model, and Benchmark](docs/dashboard.png)

![Step-by-step guide in the app](docs/guide.png)

> **Interface, language, and theme:** the app opens by default in **English** and **dark theme**. You can choose **Español** or **Galego** in **Options → Language** and toggle the theme in **Options → Dark theme**. Light theme screenshot available at [`docs/bridge-light.png`](docs/bridge-light.png).

### Windows x64 installation

1. Open **Releases** in this repository and download `Colab-Bridge-Windows-x64.zip` from the latest version. The "Source code" archive contains only the source code.
2. Extract the entire ZIP to a local folder. Keep the executable, the `runtime` folder, and the other files together.
3. Run **Colab-Bridge.exe**. The executable is not code-signed. The package includes Python, PySide6, and the [official Colab client](https://github.com/googlecolab/google-colab-cli).
4. Click **Diagnostics**. If OpenSSH is missing, install **OpenSSH Client** from the optional Windows features. For T3 Code mode, also install [OpenCode](https://opencode.ai/) and [T3 Code](https://t3.codes/). In API mode you can skip both.

You need Internet access and an account with access to the requested GPU and enough compute units to allow SSH. See the [Colab restrictions](https://research.google.com/colaboratory/faq.html). Use the program for personal interactive work. Machines are temporary and GPU availability varies.

### Linux and macOS · experimental

Download the source code, extract the archive, and run `sh run-bridge.sh` from that folder. You need Python 3.12, OpenSSH, and an unlocked system keyring. On Linux also install Python virtual environment support and a Secret Service-compatible secrets daemon. The launcher creates a local environment and installs Qt and keyring. Open **Options → Prepare** before first use. These platforms are distributed as source code and have not yet been tested on native machines.

### Step-by-step guide

The app guide opens automatically once per local profile, including the first launch after upgrading from an earlier version. To reopen it, click **Step-by-step guide** on any screen and choose from the dropdown:

- **The app · Colab Bridge**: opens at the current step with every section already expanded, so no extra clicks are needed to read the instructions (connect Google, choose GPU, model, connection, monitor and release, options and language).
- **Connect: T3 Code**, **OpenCode**, **Cline**, **Continue**, **Open WebUI**, **Python**, **curl**, and **OpenAI-compatible API**: steps for each connection, including any manual action each one requires.

The card highlighted with "▶ You are here" shows the step you are on. You can look at another guide without changing your session's target.

| Stage | What you do | What Colab Bridge does |
|---|---|---|
| Account | Authorize Google and paste the code when prompted | Checks the account and queries the balance |
| Reservation | Choose GPU, connection, and maximum wait | Requests a VM and measures memory |
| Model | Select a model or enable auto-install of the suggested model | Downloads the weights on the VM and starts llama.cpp (GGUF) or vLLM (Safetensors) |
| Optional Drive | Review the permission in Google and click Send when finished | Mounts Drive and keeps the weights in MyDrive/ColabBridge/models |
| Client | Follow the chosen client's guide and send a message | Verifies chat, tests tools, and opens the SSH tunnel |
| End | Click Release GPU or enable release on close | Requests shutdown and reports any failure |

Drive is disabled by default and is optional. Without it, models use the temporary Colab VM storage and disappear when the session ends. Enable it only when you want to keep and reuse downloaded models between sessions. Drive grants access to the VM and uses space in your account. If it fails, go back to GPUs and uncheck Drive. Using the cache reuses weights with the same name. Delete the Drive copy if you need to force another download.

### First session

1. Click **Connect Google**, authorize the account in your browser, and paste the code into the assistant's field if prompted.
2. Choose GPU and connection. The first card tries A100, H100, and G4 in order until it gets a machine. You can request a specific GPU. **Extended RAM** requests more system memory for the VM; Colab only offers it on some GPUs (T4 and A100, depending on the account), and the app falls back to the standard machine otherwise. If your GPU is out of stock, **Options → GPU fallback if unavailable** (on by default) also tries other compatible GPUs.
3. Click **Find GPU**. The app opens idle. If the named session already exists, it reuses it. **Billing starts as soon as Colab assigns the machine**, even while you choose the model. While searching, the red **Cancel search** button stops the wait.
4. The assistant queries the actual VRAM, system RAM, and compute capability. Choose a model, engine (Automatic by default), quantization (GGUF only), KV cache quantization (`Auto / F16`, `Q8_0` / `FP8`, or `Q4_0`), and context. Enable **Fits in VRAM** to hide models that exceed the selected context limit or available memory. The estimated memory includes weights, KV cache (scaled by the chosen KV quantization), and margin. Large MoE models marked for CPU/RAM offload can run automatically when the VM has enough combined VRAM + RAM (`--cpu-offload` / `--n-cpu-moe`). If memory is short, reduce the context, quantize the KV cache, or choose a smaller model. Checking **Auto-install the suggested model** skips the model screen and installs the first compatible model directly.
5. Click **Install and connect**. The VM downloads the engine (llama.cpp with CUDA, or vLLM in an isolated virtual environment using `uv` when available) and the weights directly from Hugging Face; your PC never transfers the weights. Cached models on the VM or in Drive use a verified SHA-256 sidecar (`.colab-t3-verified.json`) to avoid re-hashing unchanged multi-GB files on reuse. The program starts the server, opens a local SSH tunnel, and tests the chat and a dummy function call. You can see details in **View activity**.
6. When finished, click **Release GPU** and confirm. Canceling an operation or closing the window can leave the VM running. If shutdown fails, check your sessions in Colab. Releasing the GPU discards the VM's temporary files.

### Multi-engine: GGUF and Safetensors

Colab Bridge is multi-engine. The engine selector defaults to **Automatic**:

| Format | Engine | Notes |
|---|---|---|
| GGUF | llama.cpp | Existing flow, unchanged. Q4_K_M/Q6_K quantization applies only here. |
| Safetensors (standard `config.json`) | vLLM upstream | Only for architectures on the conservative known list (Qwen, Llama, Mistral, Mixtral, Gemma, DeepSeek, Phi, GPT-OSS...). Anything else is shown as incompatible instead of pretending it will run. |
| Safetensors (native Mistral `params.json` + `tekken.json`) | Official Mistral vLLM fork | Pinned reference build, installed only on the Colab VM and only when such a model is chosen. |

SGLang and Transformers are registered as future engines but are **not** offered: as of 2026-12-17 neither supports the native Mistral NemoChonk checkpoint, and Colab Bridge does not simulate support. See [`docs/multimotor.md`](docs/multimotor.md) for extended notes (in Spanish).

Weights are downloaded directly from Hugging Face to the Colab VM (only the files needed for inference: shards, index, config and tokenizer), with progress, speed, percentage and a free-disk check (a retry does not repeat files that were already complete). A complete cached copy on the VM or in the optional Drive cache is reused instead of downloading duplicates. Before any large download, the app checks the GPU model, compute capability, free VRAM, RAM and disk, estimates weights + KV cache + runtime (MoE models must hold **all** parameters, not just the active ones), reduces the context when needed, and refuses incompatible GPUs without downloading.

The OpenAI-compatible API, streaming, chat completions, `/v1/models`, tool calling and the T3 Code/OpenCode integration work the same for every engine. Switching models or releasing the GPU stops the previous server process and frees its memory.

#### Mistral NemoChonk Nano 95B-A7B Preview

The catalog includes `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano Preview): 95.2B total / 6.7B active parameters, 1M-token context, text+image input, 58.94 GiB of weights in four Safetensors shards, and mixed quantization (MXFP8 trunk + MXFP4 routed experts — not generic MXFP4). It has no `config.json`; it uses native Mistral `params.json` + `tekken.json`.

Real limitations, verified against Mistral/Hugging Face documentation on 2026-12-17:

- The only documented way to run it is Mistral's official vLLM fork. vLLM upstream, SGLang and Transformers do not support this architecture yet.
- The fork declares Hopper SM90 (**H100/H200**, one GPU) and Blackwell SM100/103. **A100 is incompatible** even with 80 GB, as are L4 and T4. The Colab G4 / RTX PRO 6000 (SM120) is **not validated** and is treated as incompatible. The app marks these GPUs before downloading the ~63 GB.
- On an 80 GB H100 the context is reduced automatically (about 512k tokens by default) to leave memory for the KV cache; the full 1M needs more VRAM.
- The fork is a reference implementation and its installation is heavy: Python >=3.11,<3.15, CUDA 13.x and a pinned precompiled wheel, installed only on the VM. Installation plus the 63 GB download can consume a noticeable part of a session.
- Reasoning effort (`low`/`high`/`max`) should be sent explicitly by clients; the official docs disagree about the default. Recommended sampling is temperature 1.0, top_p 1.0, min_p 0.005.

To try it without wasting units: first request **only an H100** (turn off **Options → GPU fallback if unavailable**, do not use the flexible A100/H100/G4 card, and do not enable auto-install). When the model screen shows the H100, select **Mistral NemoChonk Nano 95B-A7B Preview** — it must show as compatible with an estimated VRAM figure — and only then click **Install and connect**. If Colab assigns anything else, release it without installing; the app will not download the model on an incompatible GPU.

### Connecting an application

#### T3 Code

The assistant adds or replaces the `colab` provider in the local OpenCode configuration. Before rewriting an existing file it creates a `.colab-t3.bak` backup. Rewriting strips JSONC comments. Open T3 Code, go to **Settings → Providers → OpenCode → Refresh provider status**, and select the Colab model. If you change models, refresh the list again.

Chat and tool calling are separate tests. If "Unconfirmed tools" appears, test the model with a simple task before trusting it with changes. On a T4, Qwen3.5 9B Q4_K_M is the suggested profile; verify a simple file read from OpenCode before relying on it. The other profiles are estimates, with no compatibility guarantee.

#### Standalone OpenCode

Select **OpenCode**. After installation, click **Open OpenCode**, choose your project, and select the model with `/models`. On macOS run `opencode` in the terminal that opens. You can also copy a test command to run in your project. You do not need to install T3 Code.

#### Cline, Continue, and Open WebUI

These profiles show the steps to configure each client manually and include a **Copy config** button on the connection screen that copies a ready-to-paste snippet (Cline JSON, Continue YAML, or Open WebUI JSON) with the real URL, API key, model ID, context window, max output, and vision/tools capabilities. From a container, localhost may point to the container itself. Avoid exposing the tunnel to the Internet. The endpoint is chat-only: `/v1/embeddings` is not served, so Open WebUI RAG embeddings will not work.

#### OpenAI-compatible API

Choose this mode before finding a GPU to leave the OpenCode configuration untouched. On the connection screen, copy the base URL, model ID, and key into your local client. The usual endpoint is `http://127.0.0.1:18080/v1`. A locally generated key is used, with no OpenAI account. Requests travel to the Colab VM over SSH.

From the extracted folder you can try [Python](examples/chat.py) in PowerShell with the bundled interpreter.

```powershell
.\runtime\python.exe .\examples\chat.py
```

For [curl](examples/chat.sh), open Git Bash in that folder and run the following command. The example uses the default local port.

```bash
bash examples/chat.sh
```

Both examples prompt for the model ID and key interactively and send an arithmetic request to `/v1/chat/completions`. The API exposes the features supported by the active engine (llama.cpp or vLLM). Each client may require different options.

When Colab assigns the GPU, the assistant plays the system notification sound, flashes its taskbar button, and shows a **GPU found** message. You can disable the sound and alert in **Options → Notify when GPU is found**.

#### Terminal client (advanced)

The source also includes the `colab-t3` command-line client in `colab_t3.py` for scripted or headless use. From a source checkout run `python colab_t3.py --help` (on Windows with the development environment, `.\.venv\Scripts\python.exe colab_t3.py --help`). Common commands are `login`, `up`, `reserve`, `status`, `logs`, `reconnect`, and `down`. Use `--tunnel ssh` (the default `auto` stays on SSH) to restrict the connection to the private local tunnel; `--tunnel cloudflared` must be requested explicitly and rotates the API key on each `up`; `--secure` keeps the API key in the system keyring. A plain `up` on the same session keeps its `--secure`, `--drive`, `--client`, and `--no-configure` choices; use `--no-secure`, `--no-drive`, or `--configure` to undo them. The graphical assistant is the recommended option for most users.

### Session and options

The dashboard queries VRAM, temperature, and usage when the GPU exposes them. The speed reflects the last measured generation, and **Benchmark** runs a quick streaming test measuring TTFT (time to first token), decode speed (tok/s), and total time. **Test chat** sends messages to the model and keeps up to six exchanges in memory for context. **Change model** lets you hot-swap to another model on the same active VM without releasing the GPU. The balance and rate belong to the entire account. Estimated hours depend on current usage and do not guarantee the VM's duration.

On startup, the assistant checks whether it can recover the previous model. If the server is still running and SSH drops, it tries to reconnect without requesting another machine. The Colab session is named `colab-bridge` by default. The **Release GPU** button is enabled only when a VM is actually in use: `colab sessions` is queried at startup and, after canceling a search, it checks whether the VM was actually created. The red **Cancel search** button stops the local wait and checks the real session status. While a search is running, the selected GPU card stays highlighted and the card currently being requested shows a **SEARCHING…** marker.

GPU capacity requests repeat in rounds starting at 60–90 seconds (60 s base plus up to 50 % random jitter); that is only the first wait, and every later one is 120–180 seconds (120 s base plus the same jitter). If you set `--every` above 120, every wait is between that value and 1.5 times it. Requests within a round are spaced 15 seconds apart. 60 s is the courtesy floor set by `colab-grab` and the app never goes below it. A definitive account/quota error (HTTP 400) removes that GPU from the current search and tries the next candidate; an authentication error (HTTP 401/403) stops immediately and asks you to sign in again with `colab-t3 login`. Temporary capacity, timeout, session-limit, and connection errors (HTTP 412, 502, 503, 504) keep the round search. If Colab rate-limits the requests (HTTP 429), the round ends at once and the next wait is longer: 4–6 minutes, growing to at most 12–18 minutes if it keeps happening (proportionally more with `--every` above 120). When a high-memory request fails for lack of capacity, the standard shape is tried once per GPU and search. If Colab assigns a different GPU than requested, the app accepts it and updates the GPU selection to the one actually received. During the search **Options** remains available for theme, language, catalog, and update checks; direct CLI actions (Status, Logs, etc.) are disabled until the job ends.

**Model details** shows the repository, filename, license, access (public or gated), format, engine, quantization, parameters when available, context limit, estimated VRAM, compatibility, and download size, even for models that do not fit. Tiles also show the license and a **Gated** badge. **More models** lists 11 additional repositories. Available GGUF variants are fetched from Hugging Face when selected. Check the license and compatibility before installation. Gated repositories require a Hugging Face token: either save it in **Options → Hugging Face token…** (stored in the system keyring) or set `HF_TOKEN` (read-only access is enough for public gated repos) in the environment before launching Colab Bridge (the environment variable takes precedence). The app refuses to start a gated install without a token and uploads it to the VM only for the download step as a short-lived temporary file through the Colab CLI; the token never goes in PARAMS/executed source, argv, state files or logs, the remote agent consumes and deletes the temporary file before downloading, and the inference engine runs without it. The CLI stops before reserving a GPU when `--needs-hf-token` is used without a token; the GUI adds that flag automatically for gated models.

**Options** gives access to **Status**, **Logs**, **Configure OpenCode**, **Diagnostics**, **Prepare**, and **Hugging Face token…**; direct CLI actions are disabled while a job is running, and **Configure OpenCode** is disabled in API mode. It also lets you toggle **Dark theme**, **Release GPU on close**, **Auto-release when idle** (`Off`, `30 min`, `60 min`, `120 min`), **Notify when GPU is found**, **GPU fallback if unavailable**, **Reconnect SSH**, **Check for updates on launch**, and **Refresh catalog on launch**; choose **English**, **Español**, or **Galego** under **Language**; and run **Refresh catalog now** or **Check for updates now**. **Release GPU on close** requires a normal close with a detected session. If a task is running, cancel it and then confirm shutdown. A computer lock or forced close can leave the session active.

**View activity** opens the **CLI ACTIVITY** console with a dark background, monospaced text, line-type colors (steps, confirmations, and errors), and **Copy** and **Clear** buttons. The console can be shown or hidden without losing its contents and is the recommended way to review what the program is doing. The CLI activity log is in Spanish; when the interface is in English a legacy partial English dictionary is applied, and in Galician the log remains in Spanish. Interface controls and status messages are translated.

On startup, GitHub is queried to update the catalog and check for new versions. The local catalog is kept if the connection fails. On Windows, accepting an update downloads and verifies the ZIP, installs it side-by-side in the versioned Programs folder, updates Colab Bridge shortcuts, and restarts the app. Temporary files are removed automatically. On Linux and macOS it checks the new version on GitHub. You can disable both launch checks in **Options**.

### Privacy and diagnostics

- The interface generates a new key when installing the model and stores it in the system keyring. The T3 Code and OpenCode profiles also write a copy to their local configuration: OpenCode keeps that API key in plain text in its config file (created with restricted permissions), so the keyring does not protect that copy while the session is active. Releasing the GPU with `--secure` removes the provider entry and its `.colab-t3.bak` backup when they still contain that key, and local state files are written with owner-only permissions. OpenCode also supports `{env:NAME}` or `{file:path}` references if you prefer to keep the key elsewhere. Do not share the configuration, its backups, the clipboard history, or the `~/.colab-t3` folder. The terminal client without `--secure` stores keys in the local state file (mode 0600); older versions may have used broader permissions.
- The GUI uses private SSH. The terminal client retains an explicit `--tunnel cloudflared` option that generates a public URL; `--tunnel auto` no longer falls back to it silently. Pass `--tunnel ssh` (or rely on `auto`) to keep the connection local; each `up` with a public tunnel rotates the API key.
- There is no public Colab API to check per-GPU or per-account quota in advance: `colab usage` only reports `ccu-info`. The app derives availability from reservation responses: HTTP 400 (`Backend rejected accelerator`) discards that GPU for the current search, HTTP 412 reports a temporary limit or capacity shortage, HTTP 429 (too many requests) ends the round and lengthens the wait, HTTP 502/503/504 and network timeouts keep retrying, and HTTP 401/403 stops and asks you to sign in again.
- If there is no capacity, switch GPUs or try again later. If a download fails, check **Logs** and the space on the VM. The browser supports public GGUF repositories and public or gated Safetensors repositories (with a known vLLM architecture or native Mistral `params.json`/`tekken.json`) when `HF_TOKEN` is available as described above. Unknown architectures are shown as incompatible; repository code is never executed and `trust_remote_code` is never enabled. Check the model's license before using it.

### Development

From a clean copy of the repository on Windows x64 with Python 3.12, run in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe studio.py
```

For offline tests, set `BRIDGE_OFFLINE=1` and a temporary `COLAB_T3_HOME`; on headless systems also set `QT_QPA_PLATFORM=offscreen`. Do not use real Google accounts, sessions, or GPUs for the test suite.

The **Prepare** button installs the client in an isolated environment and downloads [colab-grab](https://github.com/GodGMN/colab-grab) to run from source. The portable version adapts the algorithm to Python. To build the ZIP, run `.\.venv\Scripts\python.exe build_windows.py` with .NET Framework 4 and Internet access. The Windows ZIP includes only the Qt components needed for the Widgets interface. The build extracts the ZIP and checks that the interface renders and the Colab CLI starts. Build in a clean folder with no previous `dist` directory.

### Credits

- GPU reservation logic adapted from [GodGMN/colab-grab](https://github.com/GodGMN/colab-grab) by Sergio, used under the MIT License. See [licenses/colab-grab.txt](licenses/colab-grab.txt).

See the [MIT license](LICENSE) and [third-party notices](THIRD_PARTY.md). Independent project, not affiliated with Google.

---

<a id="español"></a>
## Español

Ejecuta un modelo GGUF o Safetensors en una GPU de Google Colab y úsalo desde tu PC. El asistente para Windows te permite conectar T3 Code mediante OpenCode o usar cualquier cliente compatible con la API de OpenAI. Cada persona inicia sesión con su propia cuenta de Google.

![Selección de GPU en tema oscuro](docs/bridge.png)

![Selección de modelo con controles de motor y caché KV](docs/models.png)

![Panel de sesión activa con Copiar config, Cambiar modelo y Probar velocidad](docs/dashboard.png)

![Guía paso a paso en la aplicación](docs/guide.png)

> **Interfaz, idioma y tema:** la aplicación se abre por defecto en **inglés** y **tema oscuro**. Puedes elegir **Español** o **Galego** en **Opciones → Idioma** y cambiar el tema en **Opciones → Tema oscuro**. Captura del tema claro disponible en [`docs/bridge-light.png`](docs/bridge-light.png).

### Instalación en Windows x64

1. Abre **Releases** en este repositorio y descarga `Colab-Bridge-Windows-x64.zip` de la última versión. El archivo "Source code" contiene solo el código fuente.
2. Extrae el ZIP completo en una carpeta local. Mantén juntos el ejecutable, la carpeta `runtime` y el resto de archivos.
3. Ejecuta **Colab-Bridge.exe**. El ejecutable no está firmado digitalmente. El paquete incluye Python, PySide6 y el [cliente oficial de Colab](https://github.com/googlecolab/google-colab-cli).
4. Pulsa **Diagnóstico**. Si falta OpenSSH, instala **Cliente OpenSSH** en las características opcionales de Windows. Para el modo T3 Code, instala también [OpenCode](https://opencode.ai/) y [T3 Code](https://t3.codes/). En el modo API puedes prescindir de ambos.

Necesitas conexión a Internet y una cuenta con acceso a la GPU solicitada y suficientes unidades de cómputo para permitir SSH. Consulta las [restricciones de Colab](https://research.google.com/colaboratory/faq.html). Usa el programa para trabajo interactivo personal. Las máquinas son temporales y la disponibilidad de GPUs varía.

### Linux y macOS · experimental

Descarga el código fuente, extrae el archivo y ejecuta `sh run-bridge.sh` desde esa carpeta. Necesitas Python 3.12, OpenSSH y un llavero del sistema desbloqueado. En Linux instala también el soporte de entornos virtuales de Python y un demonio de secretos compatible con Secret Service. El lanzador crea un entorno local e instala Qt y keyring. Abre **Opciones → Preparar** antes del primer uso. Estas plataformas se distribuyen como código fuente y aún no se han probado en máquinas nativas.

### Guía paso a paso

La guía de la aplicación se abre automáticamente una vez por perfil local, también en el primer inicio tras actualizar desde una versión anterior. Para volver a abrirla, pulsa **Guía paso a paso** en cualquier pantalla y elige en el desplegable:

- **La app · Colab Bridge**: se abre en el paso actual con todas las secciones ya desplegadas, sin clics adicionales para leer las instrucciones (conectar Google, elegir GPU, modelo, conexión, monitorizar y liberar, opciones e idioma).
- **Conectar: T3 Code**, **OpenCode**, **Cline**, **Continue**, **Open WebUI**, **Python**, **curl** y **API compatible con OpenAI**: pasos para cada conexión, incluidas las acciones manuales que requiera cada una.

La tarjeta resaltada con "▶ Estás aquí" muestra el paso en el que te encuentras. Puedes consultar otra guía sin cambiar el destino de la sesión.

| Etapa | Qué haces | Qué hace Colab Bridge |
|---|---|---|
| Cuenta | Autorizas Google y pegas el código cuando se solicita | Comprueba la cuenta y consulta el saldo |
| Reserva | Eliges GPU, conexión y espera máxima | Solicita una VM y mide la memoria |
| Modelo | Eliges un modelo o activas la instalación automática del sugerido | Descarga los pesos en la VM e inicia llama.cpp (GGUF) o vLLM (Safetensors) |
| Drive opcional | Revisas el permiso en Google y pulsas Enviar al terminar | Monta Drive y conserva los pesos en MyDrive/ColabBridge/models |
| Cliente | Sigues la guía del cliente elegido y envías un mensaje | Verifica el chat, prueba las herramientas y abre el túnel SSH |
| Fin | Pulsas Liberar GPU o activas la liberación al cerrar | Solicita la parada e informa de cualquier fallo |

Drive está desactivado por defecto y es opcional. Sin él, los modelos usan el almacenamiento temporal de la VM de Colab y desaparecen al terminar la sesión. Actívalo solo si quieres conservar y reutilizar modelos descargados entre sesiones. Drive concede acceso a la VM y consume espacio de tu cuenta. Si falla, vuelve a GPU y desmarca Drive. La caché reutiliza pesos con el mismo nombre. Borra la copia en Drive si necesitas forzar otra descarga.

### Primera sesión

1. Pulsa **Conectar Google**, autoriza la cuenta en el navegador y pega el código en el campo del asistente si se solicita.
2. Elige GPU y conexión. La primera tarjeta prueba A100, H100 y G4 en orden hasta obtener una máquina. Puedes solicitar una GPU concreta. **RAM ampliada** solicita más memoria del sistema para la VM; Colab solo la ofrece en algunas GPUs (T4 y A100, según la cuenta) y, si no, la aplicación usa la máquina estándar. Si tu GPU no tiene cupo, **Opciones → Respaldo GPU si no hay stock** (activado por defecto) prueba también otras GPUs compatibles.
3. Pulsa **Buscar GPU**. La aplicación se abre en reposo. Si ya existe la sesión con ese nombre, la reutiliza. **El consumo empieza en cuanto Colab asigna la máquina**, incluso mientras eliges el modelo. Durante la búsqueda, el botón rojo **Cancelar búsqueda** detiene la espera.
4. El asistente consulta la VRAM real, la RAM del sistema y la compute capability. Elige modelo, motor (Automático por defecto), cuantización (solo GGUF), cuantización de caché KV (`Auto / F16`, `Q8_0` / `FP8` o `Q4_0`) y contexto. Activa **Cabe en VRAM** para ocultar los modelos que superan el contexto seleccionado o la memoria disponible. La memoria estimada incluye pesos, caché KV (escalada según la cuantización KV elegida) y margen. Los modelos MoE grandes marcados para offload a CPU/RAM pueden ejecutarse automáticamente cuando la VM dispone de suficiente VRAM + RAM combinadas (`--cpu-offload` / `--n-cpu-moe`). Si falta memoria, reduce el contexto, cuantiza la caché KV o elige un modelo más pequeño. Marcar **Instalar solo el modelo sugerido** omite la pantalla de modelo e instala directamente el primer modelo compatible.
5. Pulsa **Instalar y conectar**. La VM descarga el motor (llama.cpp con CUDA o vLLM en un entorno virtual aislado usando `uv` cuando está disponible) y los pesos directamente desde Hugging Face; tu PC nunca transfiere los pesos. Los modelos en caché de la VM o de Drive usan un archivo auxiliar verificado SHA-256 (`.colab-t3-verified.json`) para evitar re-hashear archivos de decenas de GB que no han cambiado. El programa inicia el servidor, abre un túnel SSH local y prueba el chat y una llamada de función de prueba. Puedes ver los detalles en **Ver actividad**.
6. Al terminar, pulsa **Liberar GPU** y confirma. Cancelar una operación o cerrar la ventana puede dejar la VM en marcha. Si la parada falla, revisa tus sesiones en Colab. Liberar la GPU descarta los archivos temporales de la VM.

### Multimotor: GGUF y Safetensors

Colab Bridge es multimotor. El selector de motor usa **Automático** por defecto:

| Formato | Motor | Notas |
|---|---|---|
| GGUF | llama.cpp | Flujo existente, sin cambios. La cuantización Q4_K_M/Q6_K solo aplica aquí. |
| Safetensors (`config.json` estándar) | vLLM upstream | Solo para arquitecturas de la lista conservadora de conocidas (Qwen, Llama, Mistral, Mixtral, Gemma, DeepSeek, Phi, GPT-OSS...). Cualquier otra se muestra como incompatible en lugar de simular que funcionará. |
| Safetensors (Mistral nativo `params.json` + `tekken.json`) | Fork oficial de vLLM de Mistral | Compilación de referencia fijada, instalada solo en la VM de Colab y solo cuando se elige un modelo de este tipo. |

SGLang y Transformers están registrados como motores futuros, pero **no** se ofrecen: a fecha de 2026-12-17 ninguno admite el checkpoint nativo de Mistral NemoChonk, y Colab Bridge no simula compatibilidad. Consulta [`docs/multimotor.md`](docs/multimotor.md) para notas ampliadas.

Los pesos se descargan directamente de Hugging Face a la VM de Colab (solo los archivos necesarios para inferencia: shards, índice, configuración y tokenizador), con progreso, velocidad, porcentaje y comprobación de espacio libre (un reintento no repite los archivos ya completos). Una copia completa en caché de la VM o de la caché opcional de Drive se reutiliza en lugar de descargar duplicados. Antes de cualquier descarga grande, la aplicación comprueba el modelo de GPU, la compute capability, la VRAM libre, la RAM y el disco, estima pesos + KV cache + runtime (los modelos MoE deben alojar **todos** los parámetros, no solo los activos), reduce el contexto cuando es necesario y rechaza GPUs incompatibles sin descargar.

La API compatible con OpenAI, el streaming, las finalizaciones de chat, `/v1/models`, la llamada a herramientas y la integración con T3 Code/OpenCode funcionan igual en todos los motores. Cambiar de modelo o liberar la GPU detiene el proceso servidor anterior y libera su memoria.

#### Mistral NemoChonk Nano 95B-A7B Preview

El catálogo incluye `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano Preview): 95,2B parámetros totales / 6,7B activos, contexto de 1M de tokens, entrada de texto+imagen, 58,94 GiB de pesos en cuatro shards Safetensors y cuantización mixta (tronco MXFP8 + expertos enrutados MXFP4, no MXFP4 genérico). No tiene `config.json`; usa `params.json` + `tekken.json` nativos de Mistral.

Limitaciones reales, verificadas con la documentación de Mistral/Hugging Face el 2026-12-17:

- La única forma documentada de ejecutarlo es el fork oficial de vLLM de Mistral. vLLM upstream, SGLang y Transformers aún no admiten esta arquitectura.
- El fork declara Hopper SM90 (**H100/H200**, una GPU) y Blackwell SM100/103. **A100 es incompatible** incluso con 80 GB, igual que L4 y T4. La G4 / RTX PRO 6000 de Colab (SM120) **no está validada** y se trata como incompatible. La aplicación marca estas GPUs antes de descargar los ~63 GB.
- En una H100 de 80 GB el contexto se reduce automáticamente (unos 512k tokens por defecto) para dejar memoria a la KV cache; el 1M completo necesita más VRAM.
- El fork es una implementación de referencia y su instalación es pesada: Python >=3.11,<3.15, CUDA 13.x y una rueda precompilada fijada, instalada solo en la VM. La instalación más la descarga de 63 GB pueden consumir una parte notable de una sesión.
- El esfuerzo de razonamiento (`low`/`high`/`max`) deben enviarlo explícitamente los clientes; la documentación oficial no coincide sobre el valor por defecto. El muestreo recomendado es temperatura 1.0, top_p 1.0, min_p 0.005.

Para probarlo sin gastar unidades: solicita primero **solo una H100** (desactiva **Opciones → Respaldo GPU si no hay stock**, no uses la tarjeta flexible A100/H100/G4 ni actives la instalación automática). Cuando la pantalla de modelo muestre la H100, elige **Mistral NemoChonk Nano 95B-A7B Preview** —debe aparecer como compatible con una estimación de VRAM— y solo entonces pulsa **Instalar y conectar**. Si Colab asigna otra cosa, libérala sin instalar; la aplicación no descargará el modelo en una GPU incompatible.

### Conectar una aplicación

#### T3 Code

El asistente añade o reemplaza el proveedor `colab` en la configuración local de OpenCode. Antes de reescribir un archivo existente crea una copia `.colab-t3.bak`. La reescritura elimina los comentarios JSONC. Abre T3 Code, ve a **Settings → Providers → OpenCode → Refresh provider status** y elige el modelo de Colab. Si cambias de modelo, actualiza la lista de nuevo.

El chat y la llamada a herramientas son pruebas independientes. Si aparece "Unconfirmed tools", prueba el modelo con una tarea sencilla antes de confiarle cambios. En una T4, Qwen3.5 9B Q4_K_M es el perfil sugerido; comprueba una lectura de archivo sencilla desde OpenCode antes de fiarte de él. El resto de perfiles son estimaciones, sin garantía de compatibilidad.

#### OpenCode independiente

Selecciona **OpenCode**. Tras la instalación, pulsa **Abrir OpenCode**, elige tu proyecto y selecciona el modelo con `/models`. En macOS ejecuta `opencode` en la terminal que se abre. También puedes copiar un comando de prueba para ejecutarlo en tu proyecto. No necesitas instalar T3 Code.

#### Cline, Continue y Open WebUI

Estos perfiles muestran los pasos para configurar cada cliente manualmente e incluyen un botón **Copiar config** en la pantalla de conexión que copia un snippet listo para pegar (JSON de Cline, YAML de Continue o JSON de Open WebUI) con la URL real, la clave de API, el ID de modelo, el contexto, la salida máxima y las capacidades de visión/herramientas. Desde un contenedor, localhost puede apuntar al propio contenedor. Evita exponer el túnel a Internet. El endpoint es solo de chat: no se sirve `/v1/embeddings`, así que el RAG con embeddings de Open WebUI no funcionará.

#### API compatible con OpenAI

Elige este modo antes de buscar una GPU para no tocar la configuración de OpenCode. En la pantalla de conexión, copia la URL base, el ID de modelo y la clave en tu cliente local. El endpoint habitual es `http://127.0.0.1:18080/v1`. Se usa una clave generada localmente, sin cuenta de OpenAI. Las peticiones viajan a la VM de Colab por SSH.

Desde la carpeta extraída puedes probar [Python](examples/chat.py) en PowerShell con el intérprete incluido.

```powershell
.\runtime\python.exe .\examples\chat.py
```

Para [curl](examples/chat.sh), abre Git Bash en esa carpeta y ejecuta el siguiente comando. El ejemplo usa el puerto local por defecto.

```bash
bash examples/chat.sh
```

Ambos ejemplos piden el ID de modelo y la clave de forma interactiva y envían una petición aritmética a `/v1/chat/completions`. La API expone las funciones que admite el motor activo (llama.cpp o vLLM). Cada cliente puede requerir opciones distintas.

Cuando Colab asigna la GPU, el asistente reproduce el sonido de notificación del sistema, hace parpadear su botón en la barra de tareas y muestra un mensaje **GPU encontrada**. Puedes desactivar el sonido y el aviso en **Opciones → Avisar al encontrar GPU**.

#### Cliente de terminal (avanzado)

El código fuente también incluye el cliente de línea de comandos `colab-t3` en `colab_t3.py` para uso con scripts o sin interfaz gráfica. Desde una copia del código ejecuta `python colab_t3.py --help` (en Windows con el entorno de desarrollo, `.\.venv\Scripts\python.exe colab_t3.py --help`). Los comandos habituales son `login`, `up`, `reserve`, `status`, `logs`, `reconnect` y `down`. Usa `--tunnel ssh` (el valor por defecto `auto` se queda en SSH) para limitar la conexión al túnel local privado; `--tunnel cloudflared` debe pedirse explícitamente y rota la clave de API en cada `up`; `--secure` guarda la clave de API en el llavero del sistema. Un `up` sin opciones sobre la misma sesión conserva lo elegido con `--secure`, `--drive`, `--client` y `--no-configure`; usa `--no-secure`, `--no-drive` o `--configure` para deshacerlo. El asistente gráfico es la opción recomendada para la mayoría de usuarios.

### Sesión y opciones

El panel consulta VRAM, temperatura y uso cuando la GPU los expone. La velocidad refleja la última generación medida, y **Probar velocidad** ejecuta un benchmark rápido por streaming que mide TTFT (tiempo al primer token), velocidad de generación (tok/s) y tiempo total. **Probar chat** envía mensajes al modelo y conserva hasta seis intercambios en memoria como contexto. **Cambiar modelo** permite cambiar de modelo en caliente sobre la misma VM activa sin liberar la GPU. El saldo y la tarifa pertenecen a toda la cuenta. Las horas estimadas dependen del uso actual y no garantizan la duración de la VM.

Al iniciar, el asistente comprueba si puede recuperar el modelo anterior. Si el servidor sigue en marcha y se cae SSH, intenta reconectarse sin solicitar otra máquina. La sesión de Colab se llama `colab-bridge` por defecto. El botón **Liberar GPU** solo se habilita cuando hay una VM realmente en uso: se consulta `colab sessions` al iniciar y, tras cancelar una búsqueda, se comprueba si la VM llegó a crearse. El botón rojo **Cancelar búsqueda** detiene la espera local y comprueba el estado real de la sesión. Mientras hay una búsqueda en curso, la tarjeta de GPU seleccionada permanece resaltada y la tarjeta que se está solicitando en ese momento muestra el indicador **BUSCANDO…**.

Las peticiones de capacidad de GPU se repiten en rondas que empiezan en 60–90 segundos (base de 60 s más hasta un 50 % de jitter aleatorio); eso vale solo para la primera espera, y las siguientes son de 120–180 segundos (base de 120 s más el mismo jitter). Si fijas `--every` por encima de 120, todas las esperas van de ese valor a 1,5 veces ese valor. Las peticiones de una misma ronda se separan 15 segundos. 60 s es el suelo de cortesía de `colab-grab` y la aplicación nunca baja de ahí. Un error definitivo de cuenta/cuota (HTTP 400) elimina esa GPU de la búsqueda actual y prueba el siguiente candidato; un error de autenticación (HTTP 401/403) se detiene de inmediato y pide iniciar sesión de nuevo con `colab-t3 login`. Los errores temporales de capacidad, tiempo de espera, límite de sesiones y conexión (HTTP 412, 502, 503, 504) mantienen la búsqueda por rondas. Si Colab limita el ritmo de peticiones (HTTP 429), la ronda se corta al momento y la siguiente espera es más larga: 4–6 minutos, y hasta 12–18 minutos como máximo si se repite (más, en proporción, con `--every` por encima de 120). Cuando una petición con memoria alta falla por falta de capacidad, la forma estándar se prueba una sola vez por GPU y búsqueda. Si Colab asigna una GPU distinta de la solicitada, la aplicación la acepta y actualiza la selección de GPU a la recibida realmente. Durante la búsqueda **Opciones** sigue disponible para tema, idioma, catálogo y comprobaciones de actualizaciones; las acciones directas de la CLI (Estado, Registros, etc.) permanecen desactivadas hasta que termina la tarea.

**Ficha del modelo** muestra el repositorio, el nombre de archivo, la licencia, el acceso (público o gated), el formato, el motor, la cuantización, los parámetros cuando están disponibles, el límite de contexto, la VRAM estimada, la compatibilidad y el tamaño de descarga, incluso en modelos que no caben. Las tarjetas también muestran la licencia y la marca **Gated**. **Más modelos** muestra 11 repositorios adicionales. Las variantes GGUF disponibles se consultan en Hugging Face al seleccionarlas. Revisa la licencia y la compatibilidad antes de instalar. Los repositorios gated requieren un token de Hugging Face: guárdalo en **Opciones → Token de Hugging Face…** (en el llavero del sistema) o define `HF_TOKEN` (basta acceso de lectura para repos gated públicos) en el entorno antes de abrir Colab Bridge (la variable de entorno tiene prioridad). La aplicación bloquea la instalación de un modelo gated sin token y lo sube a la VM solo para la descarga como archivo temporal de vida corta mediante el CLI de Colab; el token nunca va en PARAMS/fuente ejecutado, argv, estado ni logs, el agente remoto consume y borra el archivo temporal antes de descargar, y el motor de inferencia se ejecuta sin él. El CLI se detiene antes de reservar GPU si se usa `--needs-hf-token` sin token; la interfaz añade esa opción automáticamente para modelos gated.

**Opciones** da acceso a **Estado**, **Registros**, **Configurar OpenCode**, **Diagnóstico**, **Preparar** y **Token de Hugging Face…**; las acciones directas de la CLI se desactivan mientras hay una tarea en curso y **Configurar OpenCode** se desactiva en modo API. También permite activar o desactivar **Tema oscuro**, **Liberar GPU al cerrar**, **Liberar al estar inactivo** (`Desactivado`, `30 min`, `60 min`, `120 min`), **Avisar al encontrar GPU**, **Respaldo GPU si no hay stock**, **Reconectar SSH**, **Buscar versiones al abrir** y **Actualizar catálogo al abrir**; elegir **English**, **Español** o **Galego** en **Idioma**; y ejecutar **Actualizar catálogo ahora** o **Buscar actualizaciones ahora**. **Liberar GPU al cerrar** requiere un cierre normal con una sesión detectada. Si hay una tarea en curso, cancélala y confirma la parada. Bloquear el equipo o forzar el cierre puede dejar la sesión activa.

**Ver actividad** abre la consola **CLI ACTIVITY** con fondo oscuro, texto monoespaciado, colores por tipo de línea (pasos, confirmaciones y errores) y botones **Copiar** y **Limpiar**. La consola se puede mostrar u ocultar sin perder su contenido y es la forma recomendada de revisar lo que hace el programa. El registro de actividad del CLI está en español; con la interfaz en inglés se aplica el diccionario parcial heredado y en gallego el registro sigue en español. Los controles y mensajes de estado de la interfaz sí se traducen.

Al iniciar se consulta GitHub para actualizar el catálogo y buscar versiones nuevas. Si falla la conexión se conserva el catálogo local. En Windows, al aceptar una actualización se descarga y verifica el ZIP, se instala en paralelo en la carpeta versionada de Programs, se actualizan los accesos directos de Colab Bridge y se reinicia la aplicación. Los archivos temporales se eliminan automáticamente. En Linux y macOS se comprueba la nueva versión en GitHub. Puedes desactivar ambas comprobaciones al iniciar en **Opciones**.

### Privacidad y diagnóstico

- La interfaz genera una clave nueva al instalar el modelo y la guarda en el llavero del sistema. Los perfiles de T3 Code y OpenCode escriben también una copia en su configuración local: OpenCode mantiene esa clave de API en claro en su archivo de configuración (creado con permisos restringidos), así que el llavero no protege esa copia mientras la sesión está activa. Liberar la GPU con `--secure` elimina la entrada del proveedor y su copia `.colab-t3.bak` si todavía contienen esa clave, y el estado local se escribe con permisos solo para el propietario. OpenCode también admite referencias `{env:NAME}` o `{file:path}` si prefieres guardar la clave en otro sitio. No compartas la configuración, sus copias de seguridad, el historial del portapapeles ni la carpeta `~/.colab-t3`. El cliente de terminal sin `--secure` guarda las claves en el estado local (modo 0600); versiones anteriores podían usar permisos más amplios.
- La interfaz gráfica usa SSH privado. El cliente de terminal conserva la opción explícita `--tunnel cloudflared`, que puede generar una URL pública; `--tunnel auto` ya no cae a ella en silencio. Pasa `--tunnel ssh` (o confía en `auto`) para limitar la conexión al túnel local; cada `up` con túnel público rota la clave de API.
- No existe una API pública de Colab para consultar por adelantado la cuota por GPU o por cuenta: `colab usage` solo informa de `ccu-info`. La aplicación deduce la disponibilidad de las respuestas de reserva: HTTP 400 (`Backend rejected accelerator`) descarta esa GPU en la búsqueda actual, HTTP 412 indica un límite temporal o falta de capacidad, HTTP 429 (demasiadas peticiones) corta la ronda y alarga la espera, HTTP 502/503/504 y los tiempos de espera de red siguen reintentando, y HTTP 401/403 se detiene y pide iniciar sesión de nuevo.
- Si no hay capacidad, cambia de GPU o inténtalo más tarde. Si falla una descarga, revisa **Registros** y el espacio de la VM. El buscador admite repositorios GGUF públicos y repositorios Safetensors públicos o gated (con una arquitectura vLLM conocida o `params.json`/`tekken.json` nativos de Mistral) cuando `HF_TOKEN` está disponible como se indica arriba. Las arquitecturas desconocidas se muestran como incompatibles; nunca se ejecuta código del repositorio ni se activa `trust_remote_code`. Comprueba la licencia del modelo antes de usarlo.

### Desarrollo

Desde una copia limpia del repositorio en Windows x64 con Python 3.12, ejecuta en PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe studio.py
```

Para pruebas sin conexión, define `BRIDGE_OFFLINE=1` y un `COLAB_T3_HOME` temporal; en sistemas sin interfaz gráfica define también `QT_QPA_PLATFORM=offscreen`. No uses cuentas, sesiones ni GPUs reales de Google en la suite de pruebas.

El botón **Preparar** instala el cliente en un entorno aislado y descarga [colab-grab](https://github.com/GodGMN/colab-grab) para ejecutarlo desde el código fuente. La versión portable adapta el algoritmo a Python. Para construir el ZIP, ejecuta `.\.venv\Scripts\python.exe build_windows.py` con .NET Framework 4 y conexión a Internet. El ZIP de Windows incluye solo los componentes de Qt necesarios para la interfaz Widgets. La compilación extrae el ZIP y comprueba que la interfaz se renderiza y que la CLI de Colab arranca. Compila en una carpeta limpia sin un directorio `dist` anterior.

### Créditos

- Lógica de reserva de GPU adaptada de [GodGMN/colab-grab](https://github.com/GodGMN/colab-grab) de Sergio, usada bajo la licencia MIT. Consulta [licenses/colab-grab.txt](licenses/colab-grab.txt).

Consulta la [licencia MIT](LICENSE) y los [avisos de terceros](THIRD_PARTY.md). Proyecto independiente, no afiliado a Google.
