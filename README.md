<p align="center">
  <img src="docs/mascot/llamaforge-mascot.png" alt="The LlamaForge mascot: Meet LlamaSmith with a hammer, and Ember, a little living flame, sitting on its head" width="190">
</p>

<h1 align="center">LlamaForge</h1>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center"><b>The real llama.cpp server, run from a browser tab.</b><br>
Pick a model, see if it fits your GPU, load it, chat. Every llama-server flag is still there when you want it.</p>

<p align="center"><a href="docs/content/autoforge.md"><b>Auto-Forge</b></a> measures flags on your own GPUs and keeps the fastest: a Qwen3.8-27B went from <b>26.8 to 126 tokens/s</b> on code here.<br>
<b>Already on Ollama?</b> Your downloaded models run on upstream llama.cpp in place, nothing re-downloaded.</p>

<p align="center">
  <a href="https://github.com/dadwritestech/LlamaForge/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/dadwritestech/LlamaForge/ci.yml?branch=master&style=flat-square&labelColor=0f1315&color=39d98a&label=CI"></a>
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-MIT-c8d2d4?style=flat-square&labelColor=0f1315"></a>
  <img alt="status" src="https://img.shields.io/badge/status-early%20preview-ff5c57?style=flat-square&labelColor=0f1315">
  <a href="https://github.com/dadwritestech/LlamaForge/stargazers"><img alt="stars" src="https://img.shields.io/github/stars/dadwritestech/LlamaForge?style=flat-square&labelColor=0f1315&color=ffb000&cacheSeconds=1800"></a>
  <a href="docs/mascot/llamaforge-mascot.png"><img alt="forged by a llama and its ember" src="https://img.shields.io/badge/forged%20by-%F0%9F%A6%99%20a%20llama%20%2B%20%F0%9F%94%A5%20ember-e8661c?style=flat-square&labelColor=0f1315"></a>
</p>

<p align="center"><sub>🎉 100 stars. Thank you! <a href="#star-history">Who got it here</a> · <a href="ROADMAP.md">what's next</a></sub></p>

```powershell
irm https://raw.githubusercontent.com/dadwritestech/LlamaForge/master/install.ps1 | iex   # Windows, no admin
```
```bash
curl -fsSL https://raw.githubusercontent.com/dadwritestech/LlamaForge/master/install.sh | sh   # Linux / macOS
```
Then **Install llama.cpp** (the official build for your GPU, no compiler) → **Discover** → **Chat**.
Early preview: Windows + NVIDIA is the most-tested path. Linux and macOS pass CI but have had little real-hardware use.

<p align="center"><a href="https://dadwritestech.github.io/LlamaForge/demo/"><b>▶ Try the live demo in your browser</b></a>: the real panel, recorded from a two-GPU box. No install, nothing runs.</p>

<p align="center">
  <a href="docs/content/autoforge.md"><img src="docs/autoforge.webp" alt="Auto-Forge on one machine: Qwen3.8-27B IQ4_XS on an RTX 5080 plus 5060 Ti went from 26.8 to 126 tokens per second on code. 53 setups tried, the drafter finalists checked to give the same tokens as plain decoding, applied in one click and undone in one click" width="100%"></a>
  <br><sub>Auto-Forge, one real run on my two-GPU box. Your numbers will differ.</sub>
</p>

LlamaForge runs no models itself. It installs and drives llama.cpp's own `llama-server` router and
edits its `models.ini` for you. Not affiliated with ggml-org. If you'd rather have polish than
control, use [LM Studio](https://lmstudio.ai), [Ollama](https://ollama.com) or [Jan](https://jan.ai).

<p align="center">
  <img src="docs/demo.gif" alt="Fetch the official llama.cpp build, see every model drawn into your GPUs at its real size, know a model will not fit before loading it, see what is new in llama.cpp, watch live speed per model" width="100%">
</p>

## Why LlamaForge

New model architectures land in llama.cpp first. Desktop apps pass them on when they next
update their bundled engine. LlamaForge runs the **official llama.cpp release itself** (or
your own build or fork), so a new model is one **Update** click away, and it puts a UI over
every server flag instead of a curated subset.

<p align="center">
  <img src="docs/screenshot-new-this-week.png" alt="Discover opens on New this week: model architectures llama.cpp just merged, each marked IN YOUR ENGINE or UPDATE ENGINE against your build, above Hugging Face GGUFs trending in the last 14 days" width="100%">
  <br><sub>Discover opens on what llama.cpp just learned to run, checked against the engine you have.</sub>
</p>

| | **LlamaForge** | LM Studio | Ollama |
|---|---|---|---|
| Open source | ✅ MIT | ❌ proprietary app | ✅ MIT |
| Engine | official upstream llama.cpp builds, any version, or your own fork | LM Studio's bundled llama.cpp / MLX runtimes | Ollama's own engine on ggml |
| Per-model settings | every flag your `llama-server --help` lists (200+ on current builds) | many, curated | Modelfile parameters |
| Any GGUF from Hugging Face, rated for your VRAM before download | ✅ (a rough estimate) | ✅ | pulls GGUFs, no fit rating |
| OpenAI + Anthropic-compatible API | ✅, plus one-click Claude Code / Codex / pi.dev config | ✅ | ✅ |
| Backend dependencies | none (Python stdlib) | – | – |
| Native desktop app | optional preview (Windows, Linux); otherwise your browser | ✅ | ✅ |
| Maturity | **early preview** | mature | mature |

<sub>As of October 2026, to the best of our knowledge. Spot something wrong? A PR to fix this table is very welcome.</sub>

## What's in it

- **Models**: every model on your machine in one list, with live VRAM/util/temp per GPU. Load, unload, or open Chat from the row. **Already have Ollama?** The scan finds the models it downloaded and runs those same files on llama.cpp: nothing is copied.
  - Expand a model to edit every llama-server flag, grouped and searchable, next to a GGUF metadata card (architecture, quant, trained context, layers).
  - Save reloads the model in place. A failed load shows the last error from the router log with a best-guess hint.
  - A loading model shows real progress (weights, draft, vision), straight from llama.cpp's load callback. One-click switches for **Thinking** (Auto / On / Off plus a token budget, with a note on whether the model's chat template can really turn it off) and **Vision** (off frees the projector's VRAM; the file stays on disk).
  - Presets, launch profiles (model + preset + pinned llama.cpp build in one click), side-by-side compare, and copy-paste client snippets.
  - **Game mode** unloads your models when a game starts and loads them again when it closes; pick any to keep loaded.
  - **Elastic VRAM** (off by default; NVIDIA): when another app needs the GPU, a loaded model moves layers to the CPU instead of unloading, keeps its conversation, and moves back once the memory is free. Slower while it's shrunk.
  - **Auto-Forge** (new in v0.17.0; NVIDIA): finds the fastest way to run a model on your GPUs by measuring it. It tries placements, KV cache types and speculative drafters in a sandbox, checks that a drafter gives the same answers, and applies the winner to `models.ini` with one-click Undo. Here it took a Qwen3.8-27B from 26.8 tokens/s on code (mostly on the slower GPU) to 126.0, and to 2.4x the best plain setup. **Share** turns a result into an image card and a markdown table to post, with no paths, keys or hosts. [How it works](docs/content/autoforge.md).

    ![Auto-Forge: from 27 to 126 tokens a second](docs/content/img/forge-speed.png)

  - Turn on **Multi-model** in Setup to keep a main model and workers loaded at once. A planner places each one on the GPUs that fit it, using footprints measured on your machine. A model can also be pinned to its own llama.cpp (or ik_llama.cpp) build.
- **Chat**: llama.cpp's own chat UI (markdown, reasoning, images) inside the dashboard, on its own port, with the API key added for you.
- **Phone**: scan a QR code and chat with your models from your phone, on your Wi-Fi or over Tailscale. Off until you turn it on; the link can chat and nothing else. See [Phone Remote](docs/content/phone.md).
- **Arena**: two of your models answer one prompt with their names hidden; you vote, and an Elo board on your PC ranks them on your prompts and your GPUs. Copy the board as a markdown table. See [Blind Arena](docs/content/arena.md).
- **Voice**: text to speech on your GPU through llama.cpp's own `llama-tts`: Qwen3-TTS in 10 languages, or the tiny English Pocket TTS that runs faster than real time even on a CPU, optionally in a voice you record or upload (only clone voices you may use).
- **Embers**: small local agents that keep watch on a topic, keep their own wiki and write you a brief on a schedule. A wiki item only counts if it quotes its source verbatim. **Forge** builds one by interviewing you; **Model Scout** needs no setup. Embers have no browser or tools, and nothing leaves the machine unless you turn on push notifications.
- **Discover**: Hugging Face GGUF search that opens on what's new this week. Every quant gets a rough fit rating for your VRAM before you download (FITS / TIGHT / CPU OFFLOAD). Downloads resume after interruption, register themselves, and end in **Load & Chat**. A link like `http://127.0.0.1:8090/#discover?repo=owner/name&file=x.gguf` opens it on one quant.
- **Will it run?**: pick a repo and quant, get the fit and a rough speed estimate.
- **Can I run it?** without installing: [a table of popular models vs graphics cards](https://dadwritestech.github.io/LlamaForge/can-i-run.html), worked out from the real GGUF headers with the same footprint math.
- **Build / Update**: one-click official llama.cpp builds with rollback, or build from source with flags detected for your GPU. Also drives [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and, on Windows, [vLLM](https://github.com/vllm-project/vllm) in WSL2.
- **CPU and NPU engines** (new, experimental): run a model beside your GPU ones, on hardware that would otherwise sit idle.
  - **Run on CPU** on any llama.cpp model adds a `cpu:` copy that runs in its own `llama-server` on the CPU only, so it uses no VRAM. By default it gets a quarter of your threads, pinned to the upper half of your cores at low priority, and an 8k context; every knob can be changed. A small model can answer quick jobs while the GPUs hold the big one. A 3B model at Q4 ran at about 22 tokens/s on the desktop CPU it was built on. It shares RAM bandwidth with any MoE layers offloaded to the CPU.
  - **AMD Ryzen AI NPU** (Windows and Linux): drives [FastFlowLM](https://github.com/ROCm/FastFlowLM) (`flm`) on XDNA2 NPUs. Setup shows the NPU, its driver and `flm`; models are added by tag through `POST /api/npu/add` for now. **Not yet tested on a real NPU:** it was built against a CPU stand-in that speaks the same API (`tools/fake_flm`). Reports from Ryzen AI owners are welcome.
- **Stats**: per-model tokens, speed and run counts from the router's own metrics, plus live GPU memory and system RAM. **Share my rig** turns it into a postable card. Per-client stats aren't possible, because clients talk to the router directly.
- **Context**: Markdown context docs composed into profiles, injected into requests or written into `CLAUDE.md` / `AGENTS.md`.
- **Recipes**: share a profile as readable JSON; others import it in one paste and LlamaForge downloads the model if missing. There's a [community gallery](recipes/).

A first-run wizard and a **Lite / Advanced** toggle keep the deep knobs out of the way until you want them. The default look, **Stowage**, draws each GPU as a bay plan ruled in 1 GiB cells; **Hearth** and **Classic** are one click away, and each comes in light, dark and colorblind-safe.

## Use it from other apps

Anything that speaks the OpenAI API (Open WebUI, SillyTavern, Continue, Cline, Aider, the OpenAI SDKs) works against
`http://127.0.0.1:8080/v1`. The router always runs with an API key, and **Client Config** on any model gives you the
base URL, key and model id ready to paste, plus filled-in settings for Open WebUI (Docker address included),
Continue's `config.yaml`, Cline and an `aider` command.

Embedding and reranker GGUFs are recognized from their header, so they're tagged **embed** or **rerank** and
started with `--embeddings` or `--reranking`. Their Client Config shows the `/v1/embeddings` or `/v1/rerank` call and
the Open WebUI **Documents** settings for RAG.

- **Anthropic-compatible** `POST /v1/messages` on the panel, with streaming and tool use.
- **CPU and NPU models** (`cpu:…`, `npu:…`) are served by the panel's own endpoints, `http://127.0.0.1:8090/v1/chat/completions`
  and `/v1/messages`, not by the router on 8080. Their tokens and speed still show up in Stats.
- **OpenAI speech-compatible** `POST /v1/audio/speech` on the panel (WAV or PCM), backed by `llama-tts`.
- **Connect an agent** writes the config for **Claude Code**, **Codex** and **pi.dev** (any file it touches is backed up first).
- Load/unload endpoints let an agent swap models on demand.
- **MCP server** (stdio, `backend/mcp_server.py`): Claude Code, Codex or any MCP client can see what's loaded,
  load and unload models, check what fits, pull GGUFs from Hugging Face, and hand a whole task to
  [pi](https://github.com/earendil-works/pi) running on a loaded local model (`pi_run`), or to [parmanu](https://github.com/dadwritestech/parmanu),
  a harness built for small models (`parmanu_run`). One-line setup under
  **Setup -> MCP server**, e.g. `claude mcp add --scope user llamaforge -- python <LlamaForge>/backend/mcp_server.py`.
- **Agent skill**: `npx skills add dadwritestech/LlamaForge` (or the Claude Code plugin) teaches your coding agent the
  rest: what fits your GPUs, downloading, Auto-Forge, handing it grunt work. Your coding agent, on your own GPU.
  See [Agent Skill](https://dadwritestech.github.io/LlamaForge/skill.html).

## Screenshots

| Models: each GPU drawn to scale, with the open model booked in | Stats: memory and live speed per model |
|---|---|
| ![Models](docs/content/img/models.png) | ![Stats](docs/content/img/overview.png) |

| Discover: new in llama.cpp, then trending GGUFs | Build / Update |
|---|---|
| ![Discover](docs/content/img/discover.png) | ![Build / Update](docs/content/img/build.png) |

## Install

The one-liners above need no git, admin or compiler. Re-run them any time to update.

The installer finds Python 3.10+ (on Windows it drops a private, SHA-256-pinned copy of
python.org's embeddable Python if you have none), downloads the latest release, adds a
Start menu / app-menu entry (`~/Applications/LlamaForge.app` on macOS, plus a `llamaforge`
command on Linux/macOS) and opens the dashboard. Updating keeps your settings, models and
engines. Uninstall from **Apps & Features** on Windows, or `llamaforge uninstall`; it asks
before touching your settings or models.

<details><summary>From source (git clone)</summary>

```powershell
git clone https://github.com/dadwritestech/LlamaForge
cd LlamaForge
powershell -ExecutionPolicy Bypass -File bootstrap.ps1   # Windows
./bootstrap.sh                                           # Linux / macOS
```

The bootstrap script checks for Python and Git (asking before installing anything),
writes `config.json` and opens the dashboard.
</details>

<details><summary>Optional: desktop app (preview)</summary>

Prefer a window and a tray icon over a browser tab? The optional **LlamaForge Desktop**
app wraps the same dashboard and bundles its own Python. Grab the installer from the
[desktop releases](https://github.com/dadwritestech/LlamaForge/releases?q=desktop-v&expanded=true)
(Windows `.exe`, Linux `.deb` / `.AppImage`; macOS is experimental). It keeps its own
settings and models, separate from a script install. Windows builds are unsigned, so
SmartScreen asks once (**More info** > **Run anyway**). The one-liners above stay the
main way to install, and nothing about them changes.
</details>

**Daily use:** open **LlamaForge** from the Start menu / app menu, or run `llamaforge`.
It starts the router and the dashboard and opens your browser.

- Dashboard: http://127.0.0.1:8090
- Chat: http://127.0.0.1:8091 (also the dashboard's **Chat** tab)
- API for your other apps: http://127.0.0.1:8080/v1

`llamaforge stop` (or `stop.ps1` / `stop.sh`) shuts down the dashboard, the router and
the models it spawned. It stops only processes LlamaForge started; any other
llama-server you run is left alone.

Want it running whenever you log in (say, an always-on box behind Open WebUI)?
`llamaforge service on` on Linux (a systemd user unit) or macOS (a launch agent), or
**Setup > Startup** on any OS (Windows: a script in your Startup folder);
`llamaforge service off` removes it. It's off unless you turn it on.

**Requirements:** Windows 10/11, Linux, or macOS on Apple Silicon. Python 3.10+ (stdlib only;
the Windows installer brings its own). NVIDIA (CUDA), AMD/Intel (Vulkan) or Apple (Metal) GPUs
run models when present; CPU-only works. The VRAM preview, fit ratings and GPU stats read
NVIDIA and Apple memory; AMD/Intel cards show their total and used memory as llama.cpp's own
device list reports them (a Vulkan, ROCm or SYCL build; on Linux, AMD sysfs before one is
installed), without utilization or temperature. Not yet tested on real AMD/Intel hardware. Building from source also needs Git, CMake, Ninja and
a C++ compiler, which the Setup tab can install where a package manager allows.

## How it works

LlamaForge contains no llama.cpp code. A pure-stdlib Python backend drives llama.cpp's own
router API, edits `models.ini`, and fetches official builds (or shells out to `git` / `cmake`).
The knob list is parsed live from `llama-server --help`, so it tracks whatever build you run.

LlamaForge doesn't pin context size, GPU layers or the multi-GPU split. llama.cpp's `--fit`
(on by default) sizes all three to your free VRAM at load, and moves MoE experts to CPU when
needed. Pinning any of them turns fit off, so they stay unset unless you set them yourself.

**Security:** the dashboard only listens on `127.0.0.1`. The router is keyed even when
local, so a web page you visit can't drive it. LAN access is opt-in from Setup and always
needs a key. Details and how to report a vulnerability privately: [SECURITY.md](SECURITY.md).

**A GPU box with no screen:** start it with `./run.sh` over SSH and it prints the tunnel to
run from your own computer (`ssh -N -L 8090:127.0.0.1:8090 you@box`), then open
`http://127.0.0.1:8090` there. The dashboard never has to listen on the network.

## Docs

Everything is in the in-app **Help** tab and at **[dadwritestech.github.io/LlamaForge](https://dadwritestech.github.io/LlamaForge/)**:
[configuration](docs/content/config.md), [keyboard shortcuts](docs/content/keymap.md),
[themes & colorblind-safe mode](docs/content/theming.md), [Auto-Forge](docs/content/autoforge.md), [vLLM](docs/content/vllm.md),
[troubleshooting](docs/content/troubleshooting.md), and [what's new](docs/content/whats-new.md).
[ROADMAP.md](ROADMAP.md) has what's shipped and planned; it's an early preview, so priorities follow feedback.

## Star history

100 stars in about three months, for a solo, heavily AI-assisted side project. Thank you.

Bug reports, ideas and code from [@Vergillll](https://github.com/Vergillll),
[@Alihkhawaher](https://github.com/Alihkhawaher), [@BenjaminBilbro](https://github.com/BenjaminBilbro),
[@BrethofAI](https://github.com/BrethofAI), [@CaspervanWetten](https://github.com/CaspervanWetten),
[@FLOATING-POINT](https://github.com/FLOATING-POINT), [@Katchyuser](https://github.com/Katchyuser),
[@jay23606](https://github.com/jay23606), [@mikinko](https://github.com/mikinko) and
[@tmill328](https://github.com/tmill328) shaped what's here. If you've filed an issue, you're part of this.

<a href="https://star-history.com/#dadwritestech/LlamaForge&Date">
  <img src="https://api.star-history.com/svg?repos=dadwritestech/LlamaForge&type=Date&theme=dark" alt="LlamaForge star history" width="600">
</a>

## Credits & license

LlamaForge is MIT-licensed ([LICENSE](LICENSE)). It builds and drives
**[llama.cpp](https://github.com/ggml-org/llama.cpp)** - MIT, (c) The ggml authors -
see [NOTICE](NOTICE) and [LICENSE.llama.cpp.txt](LICENSE.llama.cpp.txt).
The hard part is theirs; please star and support the upstream project.

`pi_run` drives **[pi](https://github.com/earendil-works/pi)**, Mario Zechner's open-source coding agent (MIT).
LlamaForge doesn't ship it: **Setup → Install pi** fetches the published npm package into
LlamaForge's own `agents/` folder using your Node.js (or install it yourself with
`npm install -g @earendil-works/pi-coding-agent`).
