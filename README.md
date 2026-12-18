# Colab Bridge

Run a GGUF or Safetensors model on a Google Colab GPU and use it from your PC. The Windows assistant lets you connect T3 Code through OpenCode or use any client compatible with the OpenAI API. Everyone signs in with their own Google account.

![GPU selection in dark theme](docs/bridge.png)

![Step-by-step guide in the app](docs/guide.png)

> **Interface, language, and theme:** the app opens by default in **English** and **dark theme**. You can choose **Español** or **Galego** in **Options → Language** and toggle the theme in **Options → Dark theme**. Light theme screenshot available at `docs/bridge-light.png`.

## Windows x64 installation

1. Open **Releases** in this repository and download `Colab-Bridge-Windows-x64.zip` from the latest version. The "Source code" archive contains only the source code.
2. Extract the entire ZIP to a local folder. Keep the executable, the `runtime` folder, and the other files together.
3. Run **Colab-Bridge.exe**. The executable is not code-signed. The package includes Python, PySide6, and the [official Colab client](https://github.com/googlecolab/google-colab-cli).
4. Click **Diagnostics**. If OpenSSH is missing, install **OpenSSH Client** from the optional Windows features. For T3 Code mode, also install [OpenCode](https://opencode.ai/) and [T3 Code](https://t3.codes/). In API mode you can skip both.

You need Internet access and an account with access to the requested GPU and enough compute units to allow SSH. See the [Colab restrictions](https://research.google.com/colaboratory/faq.html). Use the program for personal interactive work. Machines are temporary and GPU availability varies.

## Linux and macOS · experimental

Download the source code, extract the archive, and run `sh run-bridge.sh` from that folder. You need Python 3.12, OpenSSH, and an unlocked system keyring. On Linux also install Python virtual environment support and a Secret Service-compatible secrets daemon. The launcher creates a local environment and installs Qt and keyring. Open **Options → Prepare** before first use. These platforms are distributed as source code and have not yet been tested on native machines.

## Step-by-step guide

The app guide opens automatically once per local profile, including the first launch after upgrading from an earlier version. To reopen it, click **Step-by-step guide** on any screen and choose from the dropdown:

- **The app · Colab Bridge**: opens at the current step with every section already expanded, so no extra clicks are needed to read the instructions (connect Google, choose GPU, model, connection, monitor and release, options and language).
- **Connect: T3 Code**, **OpenCode**, **Cline**, **Continue**, **Open WebUI**, **Python**, **curl**, and **OpenAI-compatible API**: steps for each connection, including any manual action each one requires.

The card highlighted with "▶ You are here" shows the step you are on. You can look at another guide without changing your session's target.

| Stage | What you do | What Colab Bridge does |
|---|---|---|
| Account | Authorize Google and paste the code when prompted | Checks the account and queries the balance |
| Reservation | Choose GPU, connection, and maximum wait | Requests a VM and measures memory |
| Model | Select a profile or enable automatic selection | Downloads the weights on the VM and starts llama.cpp (GGUF) or vLLM (Safetensors) |
| Optional Drive | Review the permission in Google and click Send when finished | Mounts Drive and keeps the weights in MyDrive/ColabBridge/models |
| Client | Follow the chosen client's guide and send a message | Verifies chat, tests tools, and opens the SSH tunnel |
| End | Click Release GPU or enable release on close | Requests shutdown and reports any failure |

Drive is disabled by default and is optional. Without it, models use the temporary Colab VM storage and disappear when the session ends. Enable it only when you want to keep and reuse downloaded models between sessions. Drive grants access to the VM and uses space in your account. If it fails, go back to GPUs and uncheck Drive. Using the cache reuses weights with the same name. Delete the Drive copy if you need to force another download.

## First session

1. Click **Connect Google**, authorize the account in your browser, and paste the code into the assistant's field if prompted.
2. Choose GPU and connection. The first card tries A100, H100, and G4 in order until it gets a machine. You can request a specific GPU. Extended RAM affects system memory.
3. Click **Find GPU**. The app opens idle. If the named session already exists, it reuses it. **Billing starts as soon as Colab assigns the machine**, even while you choose the model. While searching, the red **Cancel search** button stops the wait.
4. The assistant queries the actual VRAM and compute capability with `nvidia-smi`. Choose a model, engine (Automatic by default), quantization (GGUF only), and context. Enable **Fits in VRAM** to hide models that exceed the selected context limit or available memory. The estimated memory includes weights, cache, and margin. If memory is short, reduce the context or choose a smaller model. The automatic installation checkbox skips this step.
5. Click **Install and connect**. The VM downloads the engine (llama.cpp with CUDA, or vLLM) and the weights directly from Hugging Face; your PC never transfers the weights. The program starts the server, opens a local SSH tunnel, and tests the chat and a dummy function call. You can see details in **View activity**.
6. When finished, click **Release GPU** and confirm. Canceling an operation or closing the window can leave the VM running. If shutdown fails, check your sessions in Colab. Releasing the GPU discards the VM's temporary files.

## Multi-engine: GGUF and Safetensors

Colab Bridge is multi-engine. The engine selector defaults to **Automatic**:

| Format | Engine | Notes |
|---|---|---|
| GGUF | llama.cpp | Existing flow, unchanged. Q4_K_M/Q6_K quantization applies only here. |
| Safetensors (standard `config.json`) | vLLM upstream | Only for architectures on the conservative known list (Qwen, Llama, Mistral, Mixtral, Gemma, DeepSeek, Phi, GPT-OSS...). Anything else is shown as incompatible instead of pretending it will run. |
| Safetensors (native Mistral `params.json` + `tekken.json`) | Official Mistral vLLM fork | Pinned reference build, installed only on the Colab VM and only when such a model is chosen. |

SGLang and Transformers are registered as future engines but are **not** offered: as of 2026-12-17 neither supports the native Mistral NemoChonk checkpoint, and Colab Bridge does not simulate support.

Weights are downloaded directly from Hugging Face to the Colab VM (only the files needed for inference: shards, index, config and tokenizer), with progress, speed, percentage, resume and a free-disk check. A complete cached copy on the VM or in the optional Drive cache is reused instead of downloading duplicates. Before any large download, the app checks the GPU model, compute capability, free VRAM, RAM and disk, estimates weights + KV cache + runtime (MoE models must hold **all** parameters, not just the active ones), reduces the context when needed, and refuses incompatible GPUs without downloading.

The OpenAI-compatible API, streaming, chat completions, `/v1/models`, tool calling and the T3 Code/OpenCode integration work the same for every engine. Switching models or releasing the GPU stops the previous server process and frees its memory.

### Mistral NemoChonk Nano 95B-A7B Preview

The catalog includes `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano Preview): 95.2B total / 6.7B active parameters, 1M-token context, text+image input, 58.94 GiB of weights in four Safetensors shards, and mixed quantization (MXFP8 trunk + MXFP4 routed experts — not generic MXFP4). It has no `config.json`; it uses native Mistral `params.json` + `tekken.json`.

Real limitations, verified against Mistral/Hugging Face documentation on 2026-12-17:

- The only documented way to run it is Mistral's official vLLM fork. vLLM upstream, SGLang and Transformers do not support this architecture yet.
- The fork declares Hopper SM90 (**H100/H200**, one GPU) and Blackwell SM100/103. **A100 is incompatible** even with 80 GB, as are L4 and T4. The Colab G4 / RTX PRO 6000 (SM120) is **not validated** and is treated as incompatible. The app marks these GPUs before downloading the ~63 GB.
- On an 80 GB H100 the context is reduced automatically (about 512k tokens by default) to leave memory for the KV cache; the full 1M needs more VRAM.
- The fork is a reference implementation and its installation is heavy: Python >=3.11,<3.15, CUDA 13.x and a pinned precompiled wheel, installed only on the VM. Installation plus the 63 GB download can consume a noticeable part of a session.
- Reasoning effort (`low`/`high`/`max`) should be sent explicitly by clients; the official docs disagree about the default. Recommended sampling is temperature 1.0, top_p 1.0, min_p 0.005.

To try it without wasting units: first request **only an H100** (do not use the flexible A100/H100/G4 card, and do not enable auto-install). When the model screen shows the H100, select **Mistral NemoChonk Nano 95B-A7B Preview** — it must show as compatible with an estimated VRAM figure — and only then click **Install and connect**. If Colab assigns anything else, release it without installing; the app will not download the model on an incompatible GPU.


## Connecting an application

### T3 Code

The assistant adds or replaces the `colab` provider in the local OpenCode configuration. Before rewriting an existing file it creates a `.colab-t3.bak` backup. Rewriting strips JSONC comments. Open T3 Code, go to **Settings → Providers → OpenCode → Refresh provider status**, and select the Colab model. If you change models, refresh the list again.

Chat and tool calling are separate tests. If "Unconfirmed tools" appears, test the model with a simple task before trusting it with changes. On a T4, Qwen3 8B Q4_K_M completed a file read from OpenCode. The other profiles are estimates, with no compatibility guarantee.

### Standalone OpenCode

Select **OpenCode**. After installation, click **Open OpenCode**, choose your project, and select the model with `/models`. On macOS run `opencode` in the terminal that opens. You can also copy a test command to run in your project. You do not need to install T3 Code.

### Cline, Continue, and Open WebUI

These profiles show the steps to configure each client manually. Cline uses OpenAI Compatible. In Continue use the `openai` provider with `apiBase`, `apiKey`, and `model`. In Open WebUI configure a local OpenAI connection. From a container, localhost may point to the container itself. Avoid exposing the tunnel to the Internet.

### OpenAI-compatible API

Choose this mode before finding a GPU to leave the OpenCode configuration untouched. On the connection screen, copy the base URL, model ID, and key into your local client. The usual endpoint is `http://127.0.0.1:18080/v1`. A locally generated key is used, with no OpenAI account. Requests travel to the Colab VM over SSH.

From the extracted folder you can try [Python](examples/chat.py) in PowerShell with the bundled interpreter.

```powershell
.\runtime\python.exe .\examples\chat.py
```

For [curl](examples/chat.sh), open Git Bash in that folder and run the following command. The example uses the default local port.

```bash
bash examples/chat.sh
```

Both examples prompt for the model ID and key interactively and send an arithmetic request to `/v1/chat/completions`. The API implements the features supported by llama.cpp. Each client may require different options.

## Session and options

The dashboard queries VRAM, temperature, and usage when the GPU exposes them. The speed reflects the last measured generation. **Test chat** sends messages to the model and keeps up to six exchanges in memory for context. The balance and rate belong to the entire account. Estimated hours depend on current usage and do not guarantee the VM's duration.

On startup, the assistant checks whether it can recover the previous model. If the server is still running and SSH drops, it tries to reconnect without requesting another machine. The Colab session is named `colab-bridge` by default. The **Release GPU** button is enabled only when a VM is actually in use: `colab sessions` is queried at startup and, after canceling a search, it checks whether the VM was actually created. The red **Cancel search** button stops the local wait and checks the real session status. While a search is running, the selected GPU card stays highlighted and the card currently being requested shows a **SEARCHING…** marker. GPU capacity requests repeat in rounds starting at 60–90 seconds (60 s base plus up to 50 % random jitter); after consecutive failed rounds the wait backs off up to 10 minutes. 60 s is the courtesy floor set by `colab-grab` and the app never goes below it. A definitive account/quota error (HTTP 400/401/403) drops that GPU or stops immediately instead of retrying; temporary capacity, timeout, and session-limit errors (HTTP 412/502/503/504) keep the round search. If Colab assigns a different GPU than requested, the app accepts it and updates the GPU selection to the one actually received. During the search **Options** remains available for theme, language, catalog, and update checks; direct CLI actions (Status, Logs, etc.) are disabled until the job ends.

**Model details** shows the full filename, repository, context limit and estimated VRAM, even for models that do not fit. **More models** lists 11 additional repositories. Available GGUF variants are fetched from Hugging Face when selected. Check the license and compatibility before installation.

**Options** lets you disable retries, choose **English**, **Español** or **Galego**, toggle dark or light theme, update the catalog, and enable **Release GPU on close**. This option requires a normal close with a detected session. If a task is running, cancel it and then confirm shutdown. A computer lock or forced close can leave the session active.

**View activity** opens the **CLI ACTIVITY** console with a dark background, monospaced text, line-type colors (steps, confirmations, and errors), and **Copy** and **Clear** buttons. The console can be shown or hidden without losing its contents and is the recommended way to review what the program is doing.

On startup, GitHub is queried to update the catalog and check for new versions. The local catalog is kept if the connection fails. On Windows, accepting an update downloads, verifies, and extracts the ZIP into a new folder. The temporary ZIP is removed automatically. Close the previous version and open the new executable. On Linux and macOS it checks the new version on GitHub. You can disable both checks in **Options**.

## Privacy and diagnostics

- The interface generates a new key when installing the model and stores it in the system keyring. The T3 Code and OpenCode profiles also write a copy to their local configuration. Releasing the GPU removes the entry if it still contains that key. Do not share the configuration, its backups, the clipboard history, or the `~/.colab-t3` folder. The terminal client without `--secure` and older versions may store keys in the local state.
- The GUI uses private SSH. The terminal client retains a Cloudflare option that can generate a public URL. Pass `--tunnel ssh` when using the terminal to restrict the connection to the local tunnel.
- If there is no capacity, switch GPUs or try again later. If a download fails, check **Logs** and the space on the VM. The browser supports public GGUF repositories and public Safetensors repositories with a known vLLM architecture or native Mistral `params.json`/`tekken.json`. Unknown architectures are shown as incompatible; repository code is never executed and `trust_remote_code` is never enabled. Check the model's license before using it.

## Development

From a clean copy of the repository on Windows x64 with Python 3.12, run in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe studio.py
```

The **Prepare** button installs the client in an isolated environment and downloads [colab-grab](https://github.com/GodGMN/colab-grab) to run from source. The portable version adapts the algorithm to Python. To build the ZIP, run `.\.venv\Scripts\python.exe build_windows.py` with .NET Framework 4 and Internet access. The Windows ZIP includes only the Qt components needed for the Widgets interface. The build extracts the ZIP and checks that the interface renders and the Colab CLI starts. Build in a clean folder with no previous `dist` directory.

## Credits

- GPU reservation logic adapted from [GodGMN/colab-grab](https://github.com/GodGMN/colab-grab) by Sergio, used under the MIT License. See [licenses/colab-grab.txt](licenses/colab-grab.txt).

See the [MIT license](LICENSE) and [third-party notices](THIRD_PARTY.md). Independent project, not affiliated with Google.
