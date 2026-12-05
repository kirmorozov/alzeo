# Alzeo: one command turns a DGX Spark into a private AI server

<p align="center">
  <img src="docs/img/tour.webp" width="270" alt="The cockpit in ten seconds: a laptop and a phone driving the box, the live memory, a coding agent whose test passes, an image and a video made on the box, the rack of lanes">
</p>
<p align="center"><a href="#see-it-in-49-seconds">Watch the 49-second tour, with sound</a></p>
<p align="center"><a href="https://alzeo.ai/">The website: every model measured, guides, every GB10 machine</a></p>

<p align="center"><img src="docs/img/qwen4-35b-dgx-spark.webp" width="800" alt="Qwen4-35B-A3B on one DGX Spark: 118 tok/s on one stream for code and reasoning, 136.7 on math, 50.5 on free prose, a window of 1M tokens, 41 requests at once, a prompt of 100K tokens read in 24.3 s"></p>

**New, 2026-12-04: [Qwen4-35B-A3B](docs/qwen4-35b-lane.md) in one click, the day Qwen released it.** On one DGX Spark, the
GPU clock free: 118 tok/s on one stream for code and reasoning (medians of 106.5 and 127.2), 136.7 on math, 50.5 on free
prose, the whole window of 1,048,576 tokens and 41 requests at a time. On Artificial Analysis's agent benchmarks it is
level with Claude Opus 4.8 on Terminal-Bench 4.1 (21.2% against 21.7%) and ahead of it on AA-Briefcase (Elo 1485 against
1320) and AutomationBench-AA (57.9% against 45.6%); Opus 4.8 leads on GDP.pdf (22.8% against 15.6%). One command installs
Alzeo, then **Load** on its card in the cockpit fetches it and starts it.

**Qwen4-35B-A3B and Qwen3.8-27B with a 1M context, Qwen3.8 Flash-Next (176B) on a single box, images,
video, Kolibri-1, Nemotron 3.5 Bolt, Nemotron 3.5 Super VL and Ornith 1.5 122B: installed and pinned by one command**, the lane that serves proved before it ends and every other built at its first Load, on a DGX Spark or another
GB10 box such as the ASUS Ascent GX10. The models run on the box: no prompt, image or video leaves it, unless you pick
one of opencode's hosted models yourself in the Agent tab ([what an agent sends](docs/agents-and-network.md)).

```bash
curl -fsSL https://get.alzeo.ai | bash
```

Prefer to read it before it runs? Clone the repo into `~/dgx-spark-qwen38`, the folder the one-liner
uses, and run `./install.sh` there: the one-liner does that, on the latest published release (a fresh
clone is on main, which can be ahead of it: [Quickstart](#quickstart)).
get.alzeo.ai is only a redirect to get.sh on GitHub: to trust GitHub alone, run the same file from
there with `curl -fsSL https://raw.githubusercontent.com/hasso5703/alzeo/main/get.sh | bash`.

The same command installs and updates, on the **stable channel**: the latest published release,
nothing newer. To follow main instead, say so once and the box keeps the choice:
`curl -fsSL https://get.alzeo.ai | bash -s -- --edge` (back with `--stable`).

Alzeo was named dgx-spark-qwen38 until 2026-11-01. A box installed before updates as it always did,
its folder and services keep their names, and every old address of the repository leads here.

| Model | Measured on the reference box, an ASUS Ascent GX10 |
|---|---|
| Qwen4 35B-A3B · RadixArk NVFP4, with its DFlash2 draft | **118 tok/s** on one stream for code and reasoning, 220.1 in all at 16 requests, the whole 1M window, the GPU clock free (2026-12-04) |
| Qwen3.8 27B NVFP4 · RadixArk, with its DFlash2 draft | **74.1 and 77.4 tok/s** greedy median (two runs, the GPU clock capped at 2,000 MHz), 120.2 in all at 4 requests and 155.6 at 8 on 1,024-token prompts, on SGLang 1.0.0 (2026-12-02); 1M context |
| Qwen3.8 Flash-Next (176B), on **one** box | **47.9 tok/s** on code (`FLASH_TIER=context`), 262K context |
| Qwen-Image 2.1, 1024×1024 | **7.5 s** with its Turbo, 34 s without |

A second ASUS Ascent GX10, set up from scratch with that one command: [what it measured](docs/asus-gx10.md).

**Why this rather than a recipe.** A recipe starts one model. On a Spark the hard part comes
after: sixteen lanes take turns in one 128 GB pool, SGLang's memory accounting misses 25-40 GB of
transient allocations in it, and a pool pushed to zero freezes the box until a power cycle
([the unified-memory trap](docs/gb10-memory.md)). This repo is what lets them live on one box:

- **Pinned and proved.** Images by digest, checkpoints by revision; the lane that serves
  proves it serves before the install ends (`--all-weights` proves every lane it builds), and an
  update is the same command.
- **One pool, lanes that take turns.** The cockpit shows what holds the memory and loads a lane
  with one button, from a laptop or a phone.
- **Clients that work out of the box.** OpenAI- and Anthropic-compatible APIs, opencode wired to
  the local model, Claude Code, VS Code Copilot, Open WebUI and Cursor in [docs/clients.md](docs/clients.md).
- **Measured, not claimed.** GSM8K 99.2% on the 27B and 97.41% on the flash, tool calling
  91/100, every number with its method in [BENCHMARKS.md](BENCHMARKS.md).

Also on the box: Aleph Alpha's **Kolibri-1** for German and English (48 tok/s, 166 at 8
streams), NVIDIA's **Nemotron 3.5 Bolt**, which reads images and video (140 tok/s alone on code,
about 200 at 16 streams), its big sibling **Nemotron 3.5 Super VL** with a 1M-token window (70 tok/s
alone on code, 82 at 4 streams), NVIDIA's **FP4-Local** build of the Flash-Next on vLLM (the
flash lane's quality in about half its disk, with twice its KV cache), Ornith AI's **Ornith 1.5 122B**,
a mixture of experts with vision and a 1M-token window (42 tok/s alone, 90 in all at 8 streams),
**MiniMax-H3** video with sound, Liquid AI's **LFM2.5 24B-A2B** with its own draft and its small **LFM3 1.7B**
(87.7 tok/s alone and 3,912 in all at 128 requests, measured before its memory share was set), Thinking
Machines' **Inkling 2 Mini** (a looped mixture of experts, its KV cache holding its whole 1M-token window, images in), Qwen's
**Qwen4 35B-A3B** (a mixture of experts with 3B active and a DFlash2 draft, its KV cache holding its whole 1M-token window, images in), **speech** on
the CPU (Qwen3-ASR hears 30 languages, Kokoro speaks seven), and a **System One** endpoint that answers with calibrated
probabilities instead of text.

Used and cited by others: [Kevin Welter's write-up](https://kevinwelter.com/en/blog/qwen-3-8-lokal)
of running Qwen3.8 on a DGX Spark follows this recipe,
[MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark)
builds on its published config,
[heterogeneous-gpu-pd-lab](https://github.com/Soulmate-Halo/heterogeneous-gpu-pd-lab/blob/main/results/dgx-spark-community-control.md)
takes its measurements as its DGX Spark reference, and it is listed in
[awesome-dgx-spark](https://github.com/bidual/awesome-dgx-spark).

![The cockpit's Now view: one pool of unified memory and what holds it, then the lanes in their rack with their makers' marks, the serving one edged in green, and Qwen4 27B to come](docs/img/cockpit-now.png)

*The cockpit, installed by default: one pool of unified memory, lanes that take turns in it, and the whole box run from a browser, on a laptop or a phone.*

## See it in 49 seconds

https://github.com/user-attachments/assets/dce6294e-4fbd-4337-a0e6-360d552eaf29

Everything in it ran on one DGX Spark and was filmed from its own cockpit: the agent wrote its service and ran
its test on the 27B, Qwen-Image 2.1 made the image in 40 steps and MiniMax-H3 the video with its sound in
25 min 51 s, sped up where the pill says so.

## In detail

One command installs a boot-persistent, hardened serving stack on a single DGX Spark,
and it is not one model: **large language models** (the Qwen3.8 family, nine
switchable targets, 27B at 65 to 68 tok/s and Qwen3.8 Flash-Next (176B) on one box), **typed decisions**
(a System One endpoint speaking TypeSafe's Jev contract: calibrated probabilities
instead of generated text), **image generation** (Qwen-Image 2.1) and **video generation**
(MiniMax-H3), and on vLLM **Aleph Alpha's Kolibri-1** since v1.29, **NVIDIA's Nemotron 3.5
Bolt** since v1.34, **Nemotron 3.5 Super VL** since v1.35, **NVIDIA's FP4-Local build of the
Flash-Next** since v1.37, **Ornith AI's Ornith 1.5 122B** since v1.38 and **Liquid AI's LFM3 1.7B** since
v1.51, with, on SGLang, **Liquid AI's LFM2.5 24B-A2B** since v1.51 too and **Thinking Machines' Inkling 2 Mini**
since v1.59 and **Qwen's Qwen4 35B-A3B** since v1.62. The one command installs
all of it: the lane that serves, proved before the run ends, and every other lane on demand,
built at its first Load from the cockpit (`--all-weights` builds and proves them all at install). One cockpit drives the sixteen lanes, one Load button moves
between them, and text answers on the same OpenAI-compatible API.

The two Qwen text lanes come with **nine switchable targets**, and speculation costs **no quality** on any of them (NVFP4 is the quantization floor, Qwen's own FP8 is available above it; every speculative path is lossless by construction). Since v1.8 the flash lane serves an **official SGLang image** for this hardware with nothing added, serves **8 concurrent requests** by default where it used to serve one (since v1.19; opencode keeps a 205,000-token window on it since v1.20.3, and eight sessions that outgrow the pool queue rather than fail; `FLASH_TIER=context` keeps 4, so fewer sessions share the pool), and got **14 to 25% of its decode back from one flag** (`--speculative-token-map`, see below):

| target | model | engine | headline (measured here) |
|---|---|---|---|
| `stock` (default) | Qwen3.8 27B NVFP4 · RadixArk | SGLang 1.0.0 + DFlash2 | **74.1 and 77.4 tok/s** greedy median under a 2,000 MHz clock cap, where v0.5.22 made 64.4 and 67.7; 120.2 and 155.6 tok/s at 4 and 8 requests on 1,024-token prompts, 31 % and 23 % more than v0.5.22 (2026-12-02), 1M context by default |
| `uncensored` | Qwen3.8 27B abliterated NVFP4 · edp1096 | SGLang 1.0.0 + DFlash2 | same speed and serving path as `stock` |
| `fp8` | Qwen3.8 27B FP8 · Qwen, Qwen's own release | SGLang 1.0.0 + DFlash2 | the quantization reference: 108 tok/s aggregate at 8 streams, ~92K less KV pool |
| `uncensored-fp8` | Qwen3.8 27B abliterated FP8 · edp1096 | SGLang 1.0.0 + DFlash2 | same serving path and same cost as `fp8` |
| `arete` | Arete 27B NVFP4 · atakans, Nous Research's fine-tune of the 27B | SGLang 1.0.0 + DFlash2 | the serving path of `stock`: 69 to 72 tok/s alone, GSM8K 99.2% (2026-11-14) |
| `daisyrose` | DaisyRose 27B NVFP4 · RadixArk, RadixArk's RL-only fine-tune of the 27B | SGLang 1.0.0 + DFlash2 | the serving path of `stock`: 55.5 tok/s decode median against 60.6 for `stock` under the same 2,000 MHz clock cap, the 8 clients and the prefix cache proven (2026-11-20) |
| `flash` (default of its lane) | **Qwen3.8 Flash-Next NVFP4 · RadixArk**, a 176B hybrid MoE | SGLang nightly 53295c6 + NEXTN | **47.9 tok/s on code, 47.1 on math, 29-31 on prose, 27.0 ms/tok on an agent loop (all at the `context` tier), prefix caching, vision**, 262K on ONE box |
| `flash-uncensored` | Qwen3.8 Flash-Next abliterated NVFP4 · dealignai, the **abliterated** build of that same tree | SGLang nightly 53295c6 + NEXTN | 205 of 206 shards identical in size to `flash`, so the same flags: 45-46 on code, **0 refusals of 5** |
| `flash-nvda` | Qwen3.8 Flash-Next NVFP4 · NVIDIA, the same 176B from NVIDIA's mixed-precision export | SGLang nightly 53295c6 + NEXTN | same N-gram table byte for byte, its own expert calibration: ties `flash` on every quality probe, with a KV pool about 9% smaller |

The 27B path is the fastest configuration measured so far on GB10 (**SGLang + NVFP4 + DFlash2 speculative decoding with deterministic kernels, drafting from a calibrated NVFP4 head 16 deep**): **74.1 and 77.4 tok/s greedy median on `./bench.sh`** on 2026-12-02, two runs on SGLang 1.0.0, the lane v1.61.0 serves, the GPU clock capped at 2,000 MHz (v0.5.22 made 64.4 and 67.7 that day under the same cap); before it, **65.2 and 68.5** on 2026-11-05, two runs on SGLang v0.5.22 without torch.compile, the lane v1.44.0 served (44.0 tok/s alone and 80.6 in all at 4 requests on SGLang's official benchmark, 8,192 tokens in and 1,024 out, GSM8K 99.2% on 250 questions; with torch.compile the same day, 71.0 and 67.4 on `./bench.sh`, 42.9 and 77.0 on the official benchmark, see the CHANGELOG). Before: 71.4 measured 2026-09-17 on SGLang v0.5.19, when this lane moved to the official release image (on v0.5.21 since v1.23: the same 105 to 108 ms per drafter step; on v0.5.22 since v1.39, faster at 1 and 4 streams in the same night's A/B), against 69.8 on the image it replaced and 65.3 on the v1.9 campaign before it (per probe then: code 64.2-65.3, reasoning 65.3-66.2, math 56.6-71.3, prose 23.0-24.7). Free prose is the slow case on any drafter. **135-148 tok/s aggregate at 8 concurrent streams, 258 at 32** (carried over from the v1.2 battery; the draft only helps concurrency, re-measure on your box with `./bench-matrix.sh`). Reproducible to the decimal across boots in the August study, once the kernels were made deterministic (BENCHMARKS.md, "The boot lottery"); on 2026-11-05, two runs on one boot of the lane v1.44.0 serves gave 65.2 and 68.5.

The flash path serves a model that does not otherwise fit: the 176B checkpoint's 47.7 GiB FP8 N-gram table is **served from a sparse file on NVMe**, read row by row by the gather kernel through GB10's host page tables, leaving the unified pool to the compute weights and a real KV cache. Until v1.7 that was a vendored patch of this repo's own; since v1.8 it is upstream (`--ple-offload-backend file`, [sglang#37068](https://github.com/sgl-project/sglang/pull/37068)) and the overlay is retired, along with the vendored sm_121 QSA kernel and the workaround for the GB10 MTP collapse. **Prefix caching works** (27k tokens re-served in 2.5 s against 12.0 s cold), decode is **47.9 tok/s on code and 47.1 on math** single stream at the `context` tier (29-31 on prose), prefill ~2,250 tok/s cold, and image input stays available. Since v1.8 it also takes **`--speculative-token-map`**, which hands the speculative draft the target's `lm_head` sliced to 65,536 rows instead of all 248,320: that removes 2.6 GiB from every engine step on a lane that is memory-bandwidth bound, and it is worth 14 to 25% of decode without changing what the model can say, because the target still verifies every drafted token over the whole vocabulary.

Whatever the target, you get the same surface: an **OpenAI-compatible API** and the Anthropic protocol on port 30001 for every text lane, through a keepalive proxy built for agent CLIs (the engine itself answers on `127.0.0.1:30000`, on the box only), and **[opencode](https://opencode.ai) works out of the box** (the installer writes a ready-to-use provider config; the chat template ships pre-patched for agentic clients; OpenCode 2 is the default since v1.56.0 (2.4.3 since v1.60.0), `./install.sh --opencode 1` stays on or goes back to 1.19.6, [docs/opencode.md](docs/opencode.md)). The stack is built to grow: more targets, engines and drafters will slot into the same switch surface.

## Where everything is

The README is the entry point. Everything longer lives next to it, one subject per file.

| If you want | Read |
|---|---|
| Every number this repo publishes, how it was measured, and the failed experiments | [BENCHMARKS.md](BENCHMARKS.md) |
| Which model to run, one page per model with its command and its measured numbers | [docs/models/](docs/models/README.md) |
| The license of every model, drafter, adapter, engine and package this repo installs, read at the source | [docs/licenses.md](docs/licenses.md) |
| The 1M context mode: what it serves, what it costs, how limits are fitted to your boot | [docs/context-1m.md](docs/context-1m.md) |
| The flash lane in full: how a 176B fits, the three tiers, what each one measured | [docs/flash-lane.md](docs/flash-lane.md) |
| The image lane: every number, every refusal and how the runtime is pinned | [docs/image-lane.md](docs/image-lane.md) |
| The video lane: every number, every refusal and how the runtime is pinned | [docs/video-lane.md](docs/video-lane.md) |
| The Kolibri lane: every number, the builds tried and why this one | [docs/kolibri-lane.md](docs/kolibri-lane.md) |
| The Nemotron 3.5 Bolt lane: every number, the settings tried and why these | [docs/nemotron-lane.md](docs/nemotron-lane.md) |
| The Nemotron 3.5 Super VL lane: every number, the builds tried and why this one | [docs/nemotron-super-lane.md](docs/nemotron-super-lane.md) |
| The Qwen3.8 Flash-Next FP4-Local lane, NVIDIA's FP4 build of the flash model: every number and the recipe | [docs/flash-local-lane.md](docs/flash-local-lane.md) |
| The Ornith 1.5 122B lane: every number, the engines tried and why this one | [docs/ornith-lane.md](docs/ornith-lane.md) |
| The Qwen3.8 Flash-Next Unsloth GGUF lane, Unsloth's GGUF of the flash model on llama.cpp: every number, the draft and the settings measured | [docs/flash-unsloth-lane.md](docs/flash-unsloth-lane.md) |
| Models on an external disk: what can live there, what stays on the internal one | [docs/external-disk.md](docs/external-disk.md) |
| The cockpit, view by view, including the Agent view and how it behaves on a phone | [docs/cockpit.md](docs/cockpit.md) |
| Day-to-day commands, the opt-in extras, upgrading from an earlier version | [docs/operations.md](docs/operations.md) |
| When an engine stops: the timeline of a crash, the start guard, requests held through a restart | [docs/engine-restarts.md](docs/engine-restarts.md) |
| Two boxes behind one endpoint: each request to the box that serves its model | [docs/pair.md](docs/pair.md) |
| What the installer writes for opencode, and how to opt out | [docs/opencode.md](docs/opencode.md) |
| pi and omp: the same configs in their own formats, generated from the same artifact | [docs/pi.md](docs/pi.md) |
| Clients: Claude Code, VS Code Copilot, Open WebUI, Cursor, TLS, per-client identity | [docs/clients.md](docs/clients.md) |
| Why `--mem-fraction-static` decides whether this box stays alive | [docs/gb10-memory.md](docs/gb10-memory.md) |
| Where the two Qwen text lanes stand against upstream SGLang, re-checked in the images | [docs/upstream.md](docs/upstream.md) |
| Typed decisions in full: the contract, the four levers, the refusals, the load | [docs/systemone.md](docs/systemone.md) |
| The speech lane: install, use, the languages, the long recordings, what it was measured with | [docs/speech-lane.md](docs/speech-lane.md) |
| The NVIDIA Nemotron Transcribe lane: speech to text on the GPU, its port, its memory, its measures | [docs/transcribe-lane.md](docs/transcribe-lane.md) |
| The embeddings lane: pplx-embed v1 0.6B on the CPU, its port, its cgroup cap, why no key reaches its engine | [docs/embed-lane.md](docs/embed-lane.md) |
| The Mistral Multimodal Embed 1B lane (Clipstral): texts and images in one space, on the CPU, its requests, its server, how its vectors are proved | [docs/clipstral-lane.md](docs/clipstral-lane.md) |
| The OvisOCR3 lane: PDFs, scans and photos read on the GPU beside the lane that serves, the OCR view, Mistral's `/v1/ocr`, how a document's pages are drawn apart | [docs/ocr-lane.md](docs/ocr-lane.md) |
| The `lean` reasoning level: method, numbers, negative results | [LEAN.md](LEAN.md) |
| What changed in every release, with the measurement behind each change | [CHANGELOG.md](CHANGELOG.md) |
| The layout, the state files, the invariants CI holds | [ARCHITECTURE.md](ARCHITECTURE.md) |
| How this repo is tested, and what the tests found in code already in production | [TESTING.md](TESTING.md) |
| Where this is going | [ROADMAP.md](ROADMAP.md) |
| Trust model and private reporting | [SECURITY.md](SECURITY.md) |
| What an agent runs without asking, and what this box denies it (Cohere's report on Qwen3.8-Flash-Next) | [docs/agents-and-network.md](docs/agents-and-network.md) |
| To contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |
| A plan for mirroring the pins, against a revision deleted upstream (no installer reads a mirror yet) | [MIRROR.md](MIRROR.md) |
| Every capability mapped to a panel or an action, audited at v1.5 | [dashboard/CAPABILITIES.md](dashboard/CAPABILITIES.md) |
| The cockpit's design foundations | [dashboard/DESIGN.md](dashboard/DESIGN.md) |
| The cockpit as it stood at its v1.6 review, kept as history | [dashboard/REVIEW.md](dashboard/REVIEW.md) |
| Provenance and licenses of the retired flash overlay | [flash-sglang/ATTRIBUTION.md](flash-sglang/ATTRIBUTION.md) |
| Reproducing the MMLU and HumanEval numbers, and the two image quirks in the way | [evals/README.md](evals/README.md) |
| Running a GGUF model on this box instead | [extras/gguf/README.md](extras/gguf/README.md) |
| Chromium / gstack browse dies with "No usable sandbox!" on Ubuntu 24.04 | [extras/chromium-sandbox/README.md](extras/chromium-sandbox/README.md) |

## The whole stack at a glance

```
                         +-----------------------------+
  agent CLIs / SDKs ---> | keepalive proxy :30001      |  keepalives, aborts, guards
  (opencode, Claude)     +-------------+---------------+
                                       | forwards
                         +-------------v---------------+
                         | text engine :30000          |  27B, flash, FP4-Local, Kolibri, Bolt,
                         | (one lane at a time)        |  Super VL or Ornith, OpenAI + Anthropic
                         +-----------------------------+
  you, from a browser -->| Alzeo cockpit :30090        |  health that is real, actions,
  (desk or phone)        | + Agent view (opencode web) |  jobs, registry, recipes, logs
                         +-----------------------------+
```

The engine answers `/health` even when it is wedged, so the cockpit runs a real generation canary and reports `ready`, `loading`, `wedged` or `stopped` from that. Everything privileged the cockpit can do (unit start/stop/restart, lane switch, GPU clock cap) goes through an exact-argv sudoers allowlist, flush and abort are calls with the box's key, and every action is audited. The Agent view frames opencode's own web interface behind the cockpit login, so sessions on the box run from a laptop or a phone with no terminal. Full tour: [docs/cockpit.md](docs/cockpit.md). Since v1.12 it is **installed by the one-liner like everything else**: when the installer finishes it prints the URL, and that page is where this box is meant to be driven from. `--no-cockpit` opts out, and the choice sticks.

## Quickstart

Requirements: DGX Spark or other GB10 machine (128 GB unified, or a 64 GB DGX Spark with the lanes that fit it, [below](#on-a-64-gb-dgx-spark)), stock DGX OS (its Docker CE and NVIDIA Container Toolkit: Docker from the Snap package cannot start a GPU container beside that toolkit, and the installer stops on it before it pulls any image). What a new box lacks, the installer puts in itself: DGX OS's first-boot setup leaves the account it creates out of the `docker` group, and leaves out Python's headers and ffmpeg, which the image and video lanes build and run with. The installer adds the account to the group, saying so and why before it runs `sudo`, and goes on in the same terminal, with no need to log out. It installs `python3-dev` and `ffmpeg` (and `python3-venv` where it is missing), naming them as it does. Free disk for the whole box: about **1424 GB** (1457 with the cache on another disk; GB of 10^9 bytes, rounded up), as `./install.sh --help` counts it; each lane on its own, as measured on the reference box: the 27B lane 63 GB (22 checkpoint, 2 draft, 39 image), the flash lane 223 (136 checkpoint, 35 image, 52 for the PLE table it rewrites at every boot), the image lane 46 (34 checkpoint, 12 runtime and its build), the video lane 174 (145 checkpoint and its Turbo adapter, 12 runtime and its build, 17 for the runtime's own caches), the Kolibri lane 102 (79 checkpoint, 23 image), the Nemotron lane 51 (26 checkpoint and drafter, 25 image), the Nemotron Super lane 77 (its checkpoint and drafter; it runs the Nemotron lane's image, 102 without it), the Qwen3.8 Flash-Next FP4-Local lane 121 (102.3 checkpoint, 18.2 image, and 33 more for the copy of its n-gram table when the cache is on another disk than the home directory's, [docs/external-disk.md](docs/external-disk.md)) the Ornith 122B lane 78 (its checkpoint; it runs the Qwen3.8 Flash-Next FP4-Local lane's image, 96 without it), the Qwen3.8 Flash-Next Unsloth GGUF lane 90 (85 for its GGUF files and their draft, 4.5 image, 83 more for UD-Q4_K_XL's, [docs/flash-unsloth-lane.md](docs/flash-unsloth-lane.md)) the MiniMax-H3-Image lane 84 (69 checkpoint, 15 runtime and its build; its text encoder is the video lane's, 67 more without it, [docs/image-h3-lane.md](docs/image-h3-lane.md)), the NVIDIA Nemotron Transcribe lane 45 (37 for its GGUF files, 8 image, [docs/transcribe-lane.md](docs/transcribe-lane.md)), the Liquid AI LFM2.5 24B-A2B lane 26 (its checkpoint and its draft, in the 27B lane's image, 80 without it, [docs/lfm25-lane.md](docs/lfm25-lane.md)) the Liquid AI LFM3 lane 41 (2 checkpoint, 39 for its image while it is pulled, [docs/lfm3-lane.md](docs/lfm3-lane.md)), the Inkling 2 Mini lane 75 (21 checkpoint, 54 for its image while it is pulled, [docs/inkling-lane.md](docs/inkling-lane.md)), the Qwen4 35B-A3B lane 101 (48 checkpoint and draft, 53 for its image while it is pulled, [docs/qwen4-35b-lane.md](docs/qwen4-35b-lane.md)), the embeddings lane 3 (its model; it runs on the 27B lane's image, 57 without it, [docs/embed-lane.md](docs/embed-lane.md)) and the Mistral Multimodal Embed 1B lane 3 (its model; it runs on the 27B lane's image, 57 without it, [docs/clipstral-lane.md](docs/clipstral-lane.md)) the OvisOCR3 lane 2 (its model and its PDF reader in the Hugging Face cache; it runs on the 27B lane's image, 56 without it, [docs/ocr-lane.md](docs/ocr-lane.md)). Each lane checks its own room before it downloads anything (a lane on demand, at its first Load), and a lane installed whole that does not fit is left out and named at the end, with the command that adds it later, while the rest installs. What the text lanes check, in detail: for a 27B target, **49 GB** on the disk of `HF_CACHE` (`~/.cache/huggingface` by default) for the checkpoints and caches, and **58 GB** on the disk of Docker's images (`/var/lib/docker` on a stock box) for its 39 GB image (a pull's peak: Docker's containerd image store keeps the download beside the image); for a flash target, **248 GB** on the disk of `HF_CACHE` (194 for the checkpoint and its caches, 54 for the 52 GB PLE table the lane rewrites at every boot, counted on the disk of `PLE_DIR` instead when that is another one) and **53 GB** there for its 35 GB image. When both are one disk, as on a stock box, the installer asks for the sum there: **107 GB** for a 27B target, **301 GB** for a flash one. What the cache already holds of a checkpoint comes off its share (a checkpoint that is all there needs 11 GB of working room instead), and an image already pulled needs 6 GB instead of its own size. Caching the other 27B targets adds ~22 GB per NVFP4 target and ~31 GB per FP8 one.

One command, first install and updates alike. It clones or updates `~/dgx-spark-qwen38`, then runs the pinned installer, which installs the 27B, which serves, the keepalive proxy with its typed-decision endpoint, the opencode wiring, the cockpit and its Agent view, and every other lane but the speech lane (below) **on demand**: their units now, and each one prepared at its first Load from the cockpit, as you, with no sudo, then its weights (Flash-Next 176B beside the 27B: 223 GB; images 46, video 174, Kolibri 102, Nemotron 51, Nemotron Super 77 beside it, 102 alone, Qwen3.8 Flash-Next FP4-Local 121, Ornith 122B 78 beside it, 96 alone, Qwen3.8 Flash-Next Unsloth GGUF 90, MiniMax-H3-Image 84 beside the video lane, 151 alone, the NVIDIA Nemotron Transcribe lane 45, Liquid AI LFM2.5 24B-A2B 26 beside the 27B, 74 alone, Liquid AI LFM3 41, Inkling 2 Mini 75, Qwen4 35B-A3B 101, pplx-embed v1 0.6B 3 beside the 27B, 51 alone, Mistral Multimodal Embed 1B 3 beside the 27B, 51 alone, OvisOCR3 2 beside the 27B, 56 alone). The 27B proves it serves before the run ends; each other lane is built and started by its first Load. A new box downloads about 41 GB for the 27B (about 7 minutes at 100 MB/s). `--all-weights` installs the whole box now instead, as every run did before: about an hour and a half of work (92 minutes measured at v1.29.0, before the two Nemotron lanes, the weights cached), plus about 961 GB of downloads (about 160 minutes at 100 MB/s). It ends by printing the cockpit URL, and there is nothing left to run by hand.

**Updating a box adds the lanes it does not have yet, on demand.** A lane a box never had (the flash beside the 27B, images, video, Kolibri, the two Nemotron lanes, Qwen3.8 Flash-Next FP4-Local, Ornith 122B, Qwen3.8 Flash-Next Unsloth GGUF, MiniMax-H3-Image, the NVIDIA Nemotron Transcribe lane, the two Liquid AI lanes, the Inkling 2 Mini lane, the Qwen4 35B-A3B lane, pplx-embed v1 0.6B, Mistral Multimodal Embed 1B, OvisOCR3) gets its units, and its first Load from the cockpit prepares it; a lane already on the box (installed whole, from any version, or begun by a first Load) is updated, and **an update downloads nothing large** (v1.52.0): when a lane's new release needs an image, a checkpoint, a draft or a runtime the box does not have, its new unit waits beside the one in place, the lane keeps serving the release it served (at its next boot too), its card in the cockpit says what its Load downloads, and that Load downloads it, puts the new unit in place and restarts the lane. A new box downloads its default lane, so that it serves at the end of the install. **A box with no lane at boot keeps none** (v1.59.1): its update starts nothing, gives the boot to no lane and fetches no weights, and so does an update where a lane serves that is not the box's boot lane, which goes on serving; `MODEL_CHOICE=<target>` makes that lane the boot lane and starts it. **A boot lane stopped by hand stays stopped** (v1.60.0): its update starts nothing, the lane still starts with the box, and its Load starts it meanwhile. `--all-weights` downloads and builds everything now and proves the new lanes, and `--with-<lane>` does it for one lane. To leave a lane out, pass its flag on each run that should leave it out (a `--no-<lane>` counts for the run that passes it only): `--no-kolibri`, `--no-nemotron`, `--no-nemotron-super`, `--no-flash-local`, `--no-ornith-122b`, `--no-flash-unsloth`, `--no-lfm25`, `--no-lfm3`, `--no-inkling`, `--no-image-h3`, `--no-transcribe`, `--no-embeddings`, `--no-clipstral`, `--no-ocr`, `--no-flash` (or `--no-27b` on a flash box), `--no-image`, `--no-video`, `--no-speech`, after `bash -s --` on the one-liner. The speech lane is the one lane a run installs whole, since v1.58.0: it runs on the CPU, has no Load to build it at, and is small (llama.cpp built for the CPU, a venv, 1.4 GB of models, about 3 minutes), so the first update of a box without it brings it, stopped; a box that has it downloads nothing.

```bash
curl -fsSL https://get.alzeo.ai | bash
```

Run it in a terminal on the box, or over SSH. It asks for your password once, at its start, for its `sudo` steps, and its last lines give the cockpit's address. To check that the box answers: `printf 'Authorization: Bearer %s\n' "$(cat ~/.config/qwen38/api-key)" | curl -s -H @- http://127.0.0.1:30001/v1/models` on the box names the model that serves. On a 64 GB DGX Spark the same command installs [the lanes that fit it](#on-a-64-gb-dgx-spark).

**No `sudo` in front of it, ever.** The installer calls `sudo` itself, for the privileged steps and for nothing else. Under `sudo`, `$HOME` is `/root`: the clone, the API key, the chat template and the compile cache all land in `/root`, the units are rendered pointing there, and the engine then installs, starts and serves perfectly well with a key nobody has, so every client reading `~/.config/qwen38/api-key` gets 401. Both entry points refuse root before writing anything (`tests/test_install_root_refusal.py`).

Options ride on the **bash side** of the pipe (an env prefix on `curl` would not reach the installer):

```bash
curl -fsSL https://get.alzeo.ai | MODEL_CHOICE=flash bash
curl -fsSL https://get.alzeo.ai | CONTEXT_MODE=native bash
curl -fsSL https://get.alzeo.ai | MODEL_CHOICE=uncensored bash
```

Or the explicit way:

```bash
git clone https://github.com/hasso5703/alzeo.git ~/dgx-spark-qwen38   # the box's folder keeps this name
cd ~/dgx-spark-qwen38
./install.sh            # image + checkpoints + systemd service, starts at every boot
./bench.sh              # verify your tok/s
```

First boot takes **~7-9 minutes** for a 27B target (CUDA graph capture and kernel compilation; later boots 3.5 to 6.5 minutes on the reference box for the default NVFP4 · RadixArk, a median of 3 min 43 s over its last twelve, and about 7 to 8 minutes for its abliterated and FP8 versions, as the cockpit's Lanes view counts them) and **~12-15 minutes** for a flash target, every boot: the server writes the whole 47.7 GiB N-gram table into its file each time (measured here: 12 min 21 s to `/health` on a fresh table). The Qwen3.8 Flash-Next FP4-Local lane writes no table: 17 minutes at its first boot, while b12x tunes its kernels for this GPU, then about 5 and a half. With `--all-weights` the install then proves each other lane it built, one after the other while the served one waits, and brings it back; a plain install leaves each to its first Load. Then:

- **opencode**: ready config at `~/.config/qwen38/opencode.json`, see [opencode integration](docs/opencode.md)
- **The address to copy**: the cockpit's Now view gives it, with the model that serves and where the key is ("Connect a client")
- **Any OpenAI client**: `http://<host>:30001/v1/chat/completions`, model `qwen3.8-27b` (flash: `qwen3.8-flash-next`, Qwen3.8 Flash-Next FP4-Local: `qwen3.8-flash-next-fp4`, Qwen3.8 Flash-Next Unsloth GGUF: `qwen3.8-flash-next-unsloth`, Kolibri: `kolibri-1`, Bolt: `nemotron-3.5-bolt`, Super VL: `nemotron-3.5-super-vl`, Ornith: `ornith-1.5-122b`, Liquid AI LFM2.5 24B-A2B: `lfm2.5-24b-a2b`, Liquid AI LFM3: `lfm3-1.7b`, Inkling 2 Mini: `inkling-2-mini`, Qwen4 35B-A3B: `qwen4-35b-a3b`), Bearer key from `~/.config/qwen38/api-key`
- **Anthropic protocol**: `http://<host>:30001/v1/messages` (the key as `Authorization: Bearer` or `x-api-key`)
- **Claude Code**: `claude-local` (installed beside `oc`) runs it on the lane that serves, with that lane's context and answer budget: [docs/clients.md](docs/clients.md)
- Both are the **keepalive proxy**, not the engine: it relays every route the engine serves and adds the guards for the requests SGLang dies on rather than refuses. Since v1.17 the engine itself binds `127.0.0.1` and `:30000` answers on the box only ([docs/clients.md](docs/clients.md), [SECURITY.md](SECURITY.md))
- **Don't want a systemd service?** `./install.sh --no-service && ./run.sh`: the native unit's pins and flags, foreground, no sudo, Ctrl+C and it's gone (27B targets; flash is service-only in this release; a 128 GB DGX Spark: a 64 GB one refuses both, as `./run.sh` runs a 128 GB box's memory settings). That path has no proxy: clients talk to the engine on `:30000`, without the guards, and `run.sh` serves it on `127.0.0.1` like the units (`ENGINE_BIND=0.0.0.0 ./run.sh` puts it on every interface).
- Everything is **pinned twice** (base image digest + checkpoint revisions at download, and the same `--revision` passed to the server itself, so an upstream push to a checkpoint repo can never change what you serve; the files of the retired flash overlay keep their sha256 manifest, checked in CI, as the record of what upstream replaced, `flash-sglang/ATTRIBUTION.md`). It still works months from now; the installer is idempotent and every failure path says how to fix itself. `MODEL_REV=main ./install.sh` overrides the pins; `git checkout v1.1 && ./install.sh` returns to the DSpark config.
- Since 2026-08-21 this same combination (DFLASH2, draft depth 16 since v1.9) is the **official recipe in the
  [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B)**, and since v1.14 both Qwen text lanes
  serve an image this repo did not build. Where these two lanes stand against upstream, re-checked inside the images
  rather than against dates, and re-measured before every conclusion: **[docs/upstream.md](docs/upstream.md)**.

### On a 64 GB DGX Spark

The installer reads the box's class from its MemTotal (`boxmem.py`): a 128 GB box from 110 GiB, a
64 GB DGX Spark from 48 GiB, and below that it stops at step 1 and says how many GiB the box has. On
a 64 GB box it installs what fits it, nothing else, and ends its first install on Bolt:

| Lane | On a 64 GB DGX Spark |
|---|---|
| Nemotron 3.5 Bolt | the lane it serves, with a memory share of its own: 667,874 tokens of KV (2.55 times its 262,144-token window), 110.8 tok/s greedy median on `bench.sh` |
| Qwen3.8-27B in NVFP4 | a Load away, its native window in a unit sized for 64 GB: two requests at a time, 59,625 tokens of KV, 67.2 tok/s greedy median |
| Speech | as on any box, on the CPU |
| the flash lane, `CONTEXT_MODE=1m`, the FP8 targets, images, video, Kolibri-1, Nemotron 3.5 Super VL, Qwen3.8 Flash-Next FP4-Local, Ornith 1.5 122B, the Qwen3.8 Flash-Next Unsloth GGUF lane, the NVIDIA Nemotron Transcribe lane, the two Liquid AI lanes, the Inkling 2 Mini lane, the Qwen4 35B-A3B lane, the embeddings lane, the Mistral Multimodal Embed 1B lane | refused, as they need a 128 GB DGX Spark (no run of the Liquid AI lanes, of the Inkling 2 Mini lane, of the Qwen4 35B-A3B lane or of the embeddings lane was measured on a 64 GB one) |

Each refusal comes before a byte is fetched or pulled: in `install.sh`, in each lane's installer, in
`switch-model.sh`, and so in the cockpit's Load, where a lane a 64 GB box cannot hold says it needs
a 128 GB DGX Spark. `--no-service` is refused there too, as `./run.sh` serves a 128 GB box's
settings: the service's unit is the one sized for 64 GB. opencode's limits are fitted to the pool
the 27B boots to, by the installer and at each Load, as on the 1M window. That pool holds an agent's turns, not
its largest step: one as large as the largest measured here (43,863 tokens, over 2,156 opencode steps) can reach
past what the proxy takes from a pool under 87,000 tokens, which refuses it as too long, and opencode and Claude
Code compact on that refusal and carry on. Bolt's pool holds such a step many times over. The cockpit names the box over its pool,
from its DMI ("ASUS Ascent GX10, 64 GB"). Measured on the reference box at the memory a 64 GB box gives
each engine (2026-10-24), how and every setting tried in the [CHANGELOG](CHANGELOG.md) (v1.40.0).

### Your choices, and how they combine

Everything below is optional and combinable. Variables ride on the `bash` side of the one-liner, flags go after `bash -s --`; with a clone, they go straight on `./install.sh`.

| Choice | How | Default | Notes |
|---|---|---|---|
| Model | `MODEL_CHOICE=stock`, `uncensored`, `fp8`, `uncensored-fp8`, `arete`, `daisyrose`, `flash`, `flash-uncensored`, `flash-nvda` | `stock` | Qwen3.8 27B in NVFP4 (RadixArk's build, or edp1096's abliterated one), the same pair in FP8 (Qwen's own, or edp1096's abliterated one), Nous Research's fine-tune Arete 27B in atakans's NVFP4, RadixArk's RL-only fine-tune DaisyRose 27B in RadixArk's own NVFP4, or Qwen3.8 Flash-Next in one of three NVFP4 builds (RadixArk, dealignai's abliterated one, NVIDIA) (see the nine targets) |
| Reduced draft vocabulary | `SPEC_TOKEN_MAP_SIZE=65536`, or `0` to serve without it | `65536` | flash only: hands the speculative draft the target's `lm_head` sliced to that many rows, which is 14 to 25% of decode and cannot change what the model may say |
| Flash serving tier | `FLASH_TIER=context`, `concurrency`, `throughput` | **`concurrency`** since 2026-09-30 | flash only: 8 concurrent requests with 2 states per path (default; pool measured 477,056 tokens, so a full 262K prompt fits at 8 too, and opencode gets 205,000 tokens of context and 32,000 of output on it as on `context`), 4 requests so that long sessions queue less, or 24 without speculation |
| Reasoning effort | `lean` (default), `xhigh`, `medium`, `low` | **`lean`** | the level this repo adds and defaults to: 74 words in the chat template that cost 0.71x the thinking tokens of `medium` on 364 public problems and 0.436x on 58 underspecified requests, with no measured quality cost. Qwen's three levels are left byte-identical. `LEAN_DEFAULT=0 ./install.sh` installs it without taking the default (the 27B and flash lanes; the Qwen3.8 Flash-Next FP4-Local lane's is its own installer's, `FLASH_LOCAL_EFFORT=xhigh ./install-flash-local.sh --units-only`, [docs/flash-local-lane.md](docs/flash-local-lane.md)). Numbers, method and negative results in [LEAN.md](LEAN.md) |
| Context mode (27B) | `CONTEXT_MODE=native` or `1m` | **`1m`** since v1.12.1 | 1,010,000 window via YaRN, mem-fraction 0.76, proxy required, limits fitted to the real pool at the end of the install (see the 1M section). The flash lane and `--no-service` are native either way, with no refusal, except `--no-service` on a box whose installed unit serves 1m: that is refused with both ways out, since it would leave the unit on configs it cannot start from (and a 64 GB DGX Spark refuses `--no-service` whatever the mode). A re-run keeps whatever is already installed, both directions |
| systemd service | default, or `--no-service` | service | `--no-service`: foreground with `./run.sh`, no sudo, 27B native only; refused on a 64 GB DGX Spark, as `./run.sh` is |
| Start now | default, or `--no-start` | starts | install and enable the engine and the proxy without starting them (`sudo systemctl start` later, as the installer prints); that path installs the other text lane too, and skips the smoke test, the fit of the 1M limits, the cockpit with its Agent view, and the image, video, Kolibri, both Nemotron, Qwen3.8 Flash-Next FP4-Local, Ornith, the Qwen3.8 Flash-Next Unsloth GGUF, MiniMax-H3-Image, the NVIDIA Nemotron Transcribe, Liquid AI and speech lanes |
| The other text lane | default, or `--no-flash` (on a 27B box), `--no-27b` (on a flash box) | beside the serving one, on demand: its units, built at its first Load | since v1.20: the same installer, started again for that lane, with its own target kept across updates; since v1.33 its image, checkpoint and draft (or vocabulary) come with its first Load. `--with-flash` / `--with-27b` install it whole now and prove it |
| Image lane | default, or `--no-image` | on demand: its units, built at its first Load | Qwen-Image 2.1, 46 GB; `--with-image` installs it whole now and proves it |
| Video lane | default, or `--no-video` | on demand: its units, built at its first Load | MiniMax-H3, about 174 GB of headroom; `--with-video` installs it whole now and proves it (about 23 min) |
| Kolibri lane | default, or `--no-kolibri` | on demand: its units, built at its first Load | Aleph Alpha's Kolibri-1 on vLLM, 102 GB (79 checkpoint, 23 image); `--with-kolibri` installs it whole now and proves it (about 10 min) |
| Nemotron lane | default, or `--no-nemotron` | on demand: its units, built at its first Load | NVIDIA's Nemotron 3.5 Bolt on vLLM, 51 GB (26 checkpoint and drafter, 25 image); `--with-nemotron` installs it whole now and proves it |
| Nemotron Super lane | default, or `--no-nemotron-super` | on demand: its units, built at its first Load | NVIDIA's Nemotron 3.5 Super VL on vLLM, in the Nemotron lane's image: 77 GB of checkpoint and drafter, 102 with the image when the Nemotron lane is not there; `--with-nemotron-super` installs it whole now and proves it |
| Qwen3.8 Flash-Next FP4-Local lane | default, or `--no-flash-local` | on demand: its units, built at its first Load | NVIDIA's FP4-Local build of Qwen3.8-Flash-Next on vLLM, 121 GB (102.3 checkpoint, 18.2 image, rounded up), 33 more for the copy of its n-gram table when the cache is on another disk. `--with-flash-local` installs it whole now and proves it |
| Ornith 122B lane | default, or `--no-ornith-122b` | on demand: its units, built at its first Load | Ornith AI's Ornith 1.5 122B on vLLM, in the Qwen3.8 Flash-Next FP4-Local lane's image: 78 GB of checkpoint, 96 with the image when the Qwen3.8 Flash-Next FP4-Local lane is not there; `--with-ornith-122b` installs it whole now and proves it |
| Qwen3.8 Flash-Next Unsloth GGUF lane | default, or `--no-flash-unsloth` | on demand: its units, built at its first Load | Unsloth's UD-IQ3_XXS GGUF of Qwen3.8-Flash-Next on llama.cpp, with an n-gram lookup and ggml-org's DFlash2 draft: 90 GB (85 GGUF files and draft, 4.5 image, rounded up), and 83 more for its UD-Q4_K_XL when it is loaded; `--with-flash-unsloth` installs it whole now and proves it |
| MiniMax-H3-Image lane | default, or `--no-image-h3` | on demand: its units, built at its first Load | MiniMax's image model on SGLang Diffusion (SGLang's main), up to 16.9 megapixels: 84 GB beside the video lane, whose text encoder it shares, 151 without it; `--with-image-h3` installs it whole now and proves it. Its licence, the MiniMax-H3-Image Community License, is not granted in the European Union, the United Kingdom, South Korea or the United States (its Excluded Territories: definition 5 and clause V.4 of its LICENSE). [docs/image-h3-lane.md](docs/image-h3-lane.md) |
| Liquid AI LFM2.5 24B-A2B lane | default, or `--no-lfm25` | on demand: its units, built at its first Load | Liquid AI's mixture of experts (24B, about 2B active) in its FP8 with its DSpark draft, on SGLang in the 27B lane's image: 26 GB beside the 27B lane, 80 without its image. `--with-lfm25` installs it whole now and proves it. [docs/lfm25-lane.md](docs/lfm25-lane.md) |
| Liquid AI LFM3 lane | default, or `--no-lfm3` | on demand: its units, built at its first Load | Liquid AI's LFM3 1.7B in its NVFP4, on vLLM's own nightly image: 41 GB (2 checkpoint, 39 for the image while it is pulled). `--with-lfm3` installs it whole now and proves it. [docs/lfm3-lane.md](docs/lfm3-lane.md) |
| Inkling 2 Mini lane | default, or `--no-inkling` | on demand: its units, built at its first Load | Thinking Machines' Inkling 2 Mini (26.4B, 3.4B active, its middle layers run three times) with the DSpark draft head of its checkpoint, on SGLang in the image its cookbook gives it: 75 GB (21 checkpoint, 54 for the image while it is pulled). `--with-inkling` installs it whole now and proves it. [docs/inkling-lane.md](docs/inkling-lane.md) |
| Qwen4 35B-A3B lane | default, or `--no-qwen4-35b` | on demand: its units, built at its first Load | Qwen's Qwen4 35B-A3B (35B, 3B active, a window of 1,048,576 tokens) in RadixArk's NVFP4 with RadixArk's DFlash2 draft, on SGLang in the image its cookbook gives it: 101 GB (48 checkpoint and draft, 53 for the image while it is pulled). `--with-qwen4-35b` installs it whole now and proves it. [docs/qwen4-35b-lane.md](docs/qwen4-35b-lane.md) |
| Embeddings lane | default, or `--no-embeddings` | on demand: its units, its model fetched at its first Load | Perplexity's pplx-embed-v1-0.6b on the CPU, beside whichever lane serves, in the 27B lane's image: 2.4 GB beside the 27B lane, 57 without its image. `--with-embeddings` installs it whole now and proves it. [docs/embed-lane.md](docs/embed-lane.md) |
| Mistral Multimodal Embed 1B lane (Clipstral) | default, or `--no-clipstral` | on demand: its units, its model fetched at its first Load | Mistral's embeddings of texts and images in one space, on the CPU, beside most lanes, in the 27B lane's image: 2.5 GB beside the 27B lane, 57 without its image. `--with-clipstral` installs it whole now and proves it. [docs/clipstral-lane.md](docs/clipstral-lane.md) |
| OvisOCR3 lane | default, or `--no-ocr` | on demand: its units, its model and its PDF reader fetched at its first Load | ATH-MaaS's OvisOCR3 reading PDFs, scans and photos as text, tables and formulas, on the GPU beside the lane that serves when the box holds both, in its turn otherwise, with a share of the memory of its own, in SGLang's image: 2 GB beside the 27B lane, 56 without its image. `--with-ocr` installs it whole now and proves it. [docs/ocr-lane.md](docs/ocr-lane.md) |
| Speech lane | default, or `--no-speech` | installed whole, stopped | Qwen3-ASR and Kokoro on the CPU, behind OpenAI-style audio routes on `127.0.0.1:30024`: 2 GB, no GPU memory, beside whichever lane serves. Start it from the cockpit's Speech card or with `systemctl`; `--with-speech` proves it again. [docs/speech-lane.md](docs/speech-lane.md) |
| opencode integration | default, or `--no-opencode` | on | on = ready config + `oc` launcher + default model following every switch; off = none of that, your own opencode config is never touched. `--with-opencode` turns it back on. OpenCode 2 since v1.56.0 (2.4.3 since v1.60.0), `--opencode 1` for the 1.x pin (remembered) |
| Ports | `PORT=`, `PROXY_PORT=` | 30000, 30001 | agent clients use the proxy port |
| Storage | `HF_CACHE=`, `PLE_DIR=`, `FLASH_LOCAL_PLE_DIR=` | `~/.cache/huggingface`, `~/flashnext-ple`, `~/flash-local-ple` when the cache is on another disk | checkpoints, the 52 GB flash PLE backing file, and the copies of the Qwen3.8 Flash-Next FP4-Local lane's n-gram table (32 GB, none with `none`, which reads it where the cache is), and each choice holds for the runs after |
| Clone location | `DIR=` (one-liner only) | `~/dgx-spark-qwen38` | must be a clone of this repo, on `stable` or `main` |
| Cockpit dashboard | default, or `--no-cockpit` | installed and enabled; on the tailnet address when the box has one, and on the box's own loopback | installed by `install.sh` since v1.12, and its URL is the last thing the installer prints. `DASH_PORT=`/`DASH_BIND=` on `dashboard/install-dashboard.sh` change port and bind; a re-run keeps them. Installs a sudoers allowlist, see [the cockpit tour](docs/cockpit.md) |
| Agent view (opencode in the cockpit) | default (the installer puts the pinned opencode in place when there is none, 2.4.3 since v1.60.0, see [docs/opencode.md](docs/opencode.md)), or `--no-cockpit` | installed with the cockpit; relay on the tailnet address and the box's own loopback | skipped with a note when opencode is missing, which costs one view and never the install; `dashboard/install-agent.sh` with `AGENT_PORT=`, `AGENT_BIND=`, `OPENCODE_PORT=` to retune. opencode itself stays on loopback, see [the Agent view](docs/cockpit.md) |

Combinations that make sense:

```bash
# one-liner forms (variables on the bash side, flags after "bash -s --")
curl -fsSL https://get.alzeo.ai | bash                                  # Qwen3.8 27B NVFP4 serving (1M), opencode, cockpit; every other lane prepared at its first Load
curl -fsSL https://get.alzeo.ai | bash -s -- --all-weights              # the whole box now, every lane built and proved (about 1424 GB of disk, as ./install.sh --help counts it)
curl -fsSL https://get.alzeo.ai | bash -s -- --no-flash --no-video --no-kolibri --no-nemotron --no-nemotron-super --no-flash-local --no-ornith-122b --no-flash-unsloth --no-image-h3 --no-transcribe --no-lfm25 --no-lfm3 --no-inkling --no-qwen4-35b --no-embeddings --no-clipstral --no-ocr   # a smaller disk: the 27B, images and the 2 GB speech lane, on each run that passes them
curl -fsSL https://get.alzeo.ai | CONTEXT_MODE=native bash              # the 262144 window instead
curl -fsSL https://get.alzeo.ai | MODEL_CHOICE=flash bash               # Qwen3.8 Flash-Next lane (service only)
curl -fsSL https://get.alzeo.ai | bash -s -- --no-opencode              # API only, no opencode files
curl -fsSL https://get.alzeo.ai | bash -s -- --no-cockpit               # engine and proxy only, no web UI
curl -fsSL https://get.alzeo.ai | MODEL_CHOICE=uncensored bash           # Qwen3.8 27B abliterated NVFP4, 1M context
# clone forms
./install.sh --no-service && ./run.sh                    # no systemd, foreground, Ctrl+C stops it (128 GB box)
CONTEXT_MODE=native ./install.sh                         # the 262144 window on a 1M box
./install.sh --with-opencode                             # turn the opencode integration back on
./switch-model.sh stock | uncensored | flash             # change model later, no reinstall (then stop/start the units it prints; a lane installed on demand is built once first: ./prepare-lane.sh <lane>)
```

Re-running the installer (upgrades included) remembers what you chose: the installed model, the context mode, the port, the HF cache, and the opencode and cockpit on/off choices, which every run says. Pass the variable or flag again only to change something. A lane left out with `--no-<lane>` is left out of that run only: pass the flag on every run to keep it out, since a lane left out and forgotten was left behind by every update after it. Since v1.36.0 a value that only an older release's default put on the box, and that nothing records as your choice (the engine on every interface before v1.17.0, the native window before v1.12.1, the flash lane's context tier before v1.19.0, the BF16 drafter before v1.9.0, OpenCode 1.x before v1.56.0), moves to today's default instead. Every run lists both, what moves and what stays, before its first step, `./install.sh --plan` prints that list and changes nothing, and the cockpit says in orange what the next update moves (your own choices are listed in Settings, with no alert). `./install.sh --recommended` gives the box what a new one gets instead, your choices included, its port, HF cache and PLE folder kept (`--plan --recommended` lists what it moves). It restarts the engine only when something the engine reads changed since it started (its unit, image, chat template, checkpoint config, API key): an update that touches only the cockpit, the proxy or opencode keeps it serving, and `RESTART_ENGINE=1 ./install.sh` forces a restart. The same holds for the services around it since v1.18.7: the proxy, the cockpit and opencode-web restart only when what they run or read changed (the proxy also follows an engine restart), so a run that changes nothing cuts no request in flight and no turn of the Agent view. `./uninstall.sh --list` shows everything the repo put on the box before removing anything.

## What speed and quality to expect

Speculative decoding accepts *predictable* tokens, so speed depends on **what the model generates**, not on one magic number.

Two instruments, both in the box, both reproducible. The headline, **65.2 and 68.5 tok/s greedy median** on 2026-11-05, is `./bench.sh` (streaming decode rate net of TTFT, the repo's historical headline instrument: v1.0-v1.1 measured ~36-40 on it, v1.2 measured 41-57 per probe, v1.9 measured 64-71 per probe with the calibrated draft, the v1.14 move to the official release image measured 71.4 against 69.8 on the image it replaced, and the lane v1.44.0 serves, without torch.compile, 65.2 and 68.5 against 71.0 and 67.4 with it the same day, spreads that overlap). The table below is the harsher one: the frozen battery `./bench-matrix.sh` (two-call wall-clock delta, comparable across engines and boxes):
| What you generate (thinking on, battery v1) | v1.9 (NVFP4 draft D16, this repo) | v1.2 (DFlash2, this repo) | v1.1 (DSpark) | Stable-MTP engines |
|---|---|---|---|---|
| Agentic coding (code, diffs, tool calls) | **40 / 34** | 32-40 | 28-36 | 24-28 |
| Math & structured reasoning | **49.5** | 41-44 | 38-42 | 24-33 |
| Technical explanations (FR) | **32** | 26 | 23-25 | ~22 |
| Free-form prose EN / FR / DE | **22 / 20 / 18** | 22 / 20 / 17 | 17 / 14 / 13 | 17-20 |
| **8 concurrent streams, aggregate** | **135-148 (v1.2 battery)** | 135-148 | 100-104 | ~92 |
| **32 concurrent streams, aggregate** | **258 (v1.2 battery)** | 258 | not measured | not measured |

v1.9 wins every row of the frozen battery against v1.2 except eval-style math (one skipped sample on the v1.9 run; `./bench.sh` math peak 57-71) and holds prose, historically the weak spot of block drafters. Every number above is deterministic across boots (`--disable-flashinfer-autotune`, see BENCHMARKS.md "The boot lottery") and was re-verified after a full machine reboot, with output-quality canaries passing. This machine serves its own opencode sessions daily on this config (stretched to the 1M preset from the field report below): if something breaks, it breaks here first.

**Quality, measured (not claimed).** The 27B lane, same box, v1.2.1 (2026-08-20), thinking on:

| Quality check | Result |
|---|---|
| GSM8K, 200 problems | **94.0%** (188/200), exact parity with the DSpark profile |
| IFEval, 200 prompts | **81.4%** prompt-level / **87.4%** instruction-level |
| tool-eval-bench, 69 scenarios | **91/100** (Excellent), reproducible to the point across seeds |
| Independent users on this config | **92-94/100** tool-calling ([forum thread](https://forums.developer.nvidia.com/t/380257)) |
| Losslessness | token-identity study vs the pure model in BENCHMARKS.md ("The losslessness study") |

On the engine it runs today (SGLang 1.0.0 without torch.compile), SGLang's own GSM8K
(`sglang.test.run_eval`, 250 problems, the test set's 6th to 255th after the five it shows as examples, 8 at a time)
gives **99.2%** (250 problems, 2026-12-02; v0.5.22 gave 98.8% the same day, and 99.2% on 2026-11-05, BENCHMARKS.md). The table's GSM8K is the v1.2.1 study's, 200 problems on that release's
engine: the two scores are not a before and after.

And the flash lane (`flash`, the RadixArk export), measured on this box on 2026-09-18 at the
`context` tier, every eval run against the serving surface this repo installs:

| Quality check | Result |
|---|---|
| GSM8K, 1,314 questions (its 1,319 less the 5 shown as examples) | **97.41%** |
| MMLU, 500 questions | **90.8%** (STEM 95.6, other 94.2, social sciences 89.2, humanities 86.1) |
| HumanEval, 164 problems, pass@1 at temperature 0 | **95.73%** (157/164) |
| Tool calling, `./tools-check.py`, 15 cases | **15/15** with reasoning off, **15/15** with reasoning on |
| Needle retrieval at 120K and 200K prompt tokens | **2/2 exact** |
| `conc-check.py`, serial and 4 concurrent | **40/40 and 80/80 exact**, no false or cross-contaminated answer |

The same battery ran against `flash-nvda`, NVIDIA's export of the same model, and the two tie
inside the sampling noise on every one of them. Their N-gram tables are the same bytes; the
difference that does hold up is the KV pool, in RadixArk's favour. Method and full table:
BENCHMARKS.md, "RadixArk against NVIDIA, head to head".

Full study (methodology, engine-vs-engine matrix, an independent reproduction, the physics of the GB10 ceiling, and a frozen benchmark battery you can run against **any** engine, `./bench-matrix.sh`): in **[BENCHMARKS.md](BENCHMARKS.md)**.

How the repo is tested, and what the tests found in code that was already in production: in **[TESTING.md](TESTING.md)**. Measured branch coverage with a floor per module, property-based checks over generated inputs, a fuzzed and state-machine-simulated proxy, and a mutation score, because a suite written alongside its own code has to be asked whether it would notice the code being wrong (`lifecycle.py`: 74.8% of injected faults caught before that question was asked, 90.8% after). Everything else this repo documents is in the index at the top.

## ⚠️ The GB10 unified-memory trap (read this before changing anything)

SGLang's memory accounting **does not see 25-40 GB** of transient allocations on GB10 unified
memory: the flashinfer fp8 autotuner and CUDA graph capture allocate outside the tracked pool.
Push `--mem-fraction-static` too high, or run SGLang natively outside Docker, and host available
memory can reach zero. On a machine where SSH rides on that same memory, that is a freeze only a
power cycle fixes. This repo learned it the hard way.

What it does about it, with the measurement behind every number, is in
**[docs/gb10-memory.md](docs/gb10-memory.md)**. The operative rules:

- the installed units pin the fraction for you: **0.76** in 1m mode (the default since v1.12.1,
  autotuner disabled), **0.50** in native mode and under `./run.sh`
- **0.80 was measured crashing** on the 27B under 3 concurrent requests (the flash lane runs 0.85,
  the value of the cookbook's Flash-Next cells, [docs/flash-lane.md](docs/flash-lane.md)). On the
  27B, treat anything past it as livelock territory, and note that the 27B cookbook's 0.80 for DGX
  Spark is a single-stream boot-and-serve bound rather than a multi-client operating point
- the Docker cap (`--memory 100g`) bounds host RSS only: on GB10 the cgroup is not charged for
  the engine's GPU memory (plain `cudaMalloc`, while managed and pinned memory are, [measured by another
  owner](https://forums.developer.nvidia.com/t/387182)), so the fraction is the real guard
- the number to watch is GPU-side headroom after graph capture: 21.30 GiB at 0.76 against 19.38
  at the 0.70 pin that preceded it

## Typed decisions: a System One endpoint

Since v1.15 the keepalive proxy answers **`POST /v1/systemone`** with the wire contract of
TypeSafe's [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev), from the Qwen lane
(27B or flash) already running on this box; on the other text lanes the proxy says so (400). A
state and typed questions (`choice`, `score`, and `noul` for yes or no) in, calibrated
probabilities out, with nothing generated, nothing parsed and nothing sent anywhere:

```bash
printf 'Authorization: Bearer %s\n' "$(cat ~/.config/qwen38/api-key)" | curl -s http://127.0.0.1:30001/v1/systemone \
  -H @- -H 'Content-Type: application/json' -d '{
  "state": "Hi, I have been trying to connect my Stripe account for 3 days and it keeps failing.",
  "model": "jev-latest",
  "questions": {
    "department":  {"type": "choice", "instructions": "Which team should handle this",
                    "criteria": {"billing": "Payment issues", "technical": "Bugs", "sales": "Pricing"}},
    "is_urgent":   {"type": "noul", "instructions": "The message conveys urgency"}
  }}'
```

Every question becomes one chat completion of exactly one token: the options are named by
single-token letters and the probability of each letter is the probability of its option. A
question answers in **0.2 s** warm at any state size. The TypeSafe SDK runs against it with one
base URL changed, and the cockpit's **Decide** view exercises the whole contract from a
browser, with prefilled examples and the matching curl.

**Measured against the hosted model, byte-identical payloads to both:** 92.9% against 93.2% on
TypeSafe's own 20 public cases, 89.3% against 91.9% on BoolQ with a better calibration (ECE 1.2%
against 2.4%), and 62.1% against 83.8% on MMLU-Pro, the gap a single forward pass cannot close on
calculation, which a thinking budget closes at 84.5% against 84.0% for 12 s a question.

The contract key by key, the four levers, the refusal parity, the door under load, the label
table and every trap on the way: **[docs/systemone.md](docs/systemone.md)**.

## Images: Qwen-Image 2.1 on the same box

Every plain install includes an image lane since v1.20: text to
image, image editing with up to ten references, and the native RGBA this model is built for.
It costs 46 GB (34 checkpoint, 12 runtime and its build). A plain install puts in its units, and its first Load from the cockpit builds its runtime, as you, with no sudo, and fetches its checkpoint; `--with-image` installs it whole now and proves it with one image.
`--no-image` leaves it out of the run that passes it; `--with-image` installs it whole now:

```bash
curl -fsSL https://get.alzeo.ai | bash -s -- --with-image
```

Then it is a lane driven like the others: on the cockpit's Lanes view, pick
**Qwen-Image 2.1** and press **Load**: one action that switches the boot, stops the serving
lane and starts this one (about a minute to answer). From a terminal,
`./prepare-lane.sh image` builds the lane the first time (no sudo), and `./switch-model.sh image`
does the switch and prints the rest. **Qwen-Image 2.1 Turbo**, Qwen's
eight-step distillation of the same model, is a second checkpoint of the lane, loaded the same
way (`./switch-model.sh image-turbo`, 32.5 GB on its first switch): about four and a half times
faster, close to the base on photographs, portraits, illustrations and short text
([docs/image-lane.md](docs/image-lane.md#the-turbo-checkpoint) shows where it is not).
A second image lane, **MiniMax-H3-Image**, makes images from 2048 x 2048 (15.6 s) to 16.9 megapixels
(4736 x 3552 in 81 s) and edits them, loaded the same way (`./switch-model.sh image-h3`), its own
venv on SGLang's main ([docs/image-h3-lane.md](docs/image-h3-lane.md)). Its licence, the MiniMax-H3-Image Community License, is not granted in the European Union, the United Kingdom, South Korea or the United States (its Excluded Territories: definition 5 and clause V.4 of its LICENSE).

31 GiB of weights do not fit beside a serving LLM, so the lanes take turns: the cockpit refuses
to start any engine while another is busy, for the sixteen lanes alike, and the unit's `Conflicts=` is
a second belt for a `systemctl start` typed at a terminal.

**Measured on a Spark, not copied from the cookbook** (SGLang v0.5.21, 2026-10-10):
1024x1024 at 40 steps in **34.3 s** (34.8 GiB peak), **7.5 s with the Turbo**, 512x512 in 7.8 s
(1.8 s), 2048x2048 in 182.8 s (40.6 s), an edit with one reference in 41.9 s (10.3 s), and a
transparent generation that comes back with about three quarters of its pixels transparent.
Same seed twice is byte-identical.

Three things bite before a client does: **width and height must be multiples of 32** (anything
else is a bare HTTP 500), **an output format must always be sent** (left out, the API falls back
to JPEG, this model always returns RGBA, and the plainest possible request fails), and **CFG needs
both a scale above 1 and a negative prompt** (either alone is ignored byte for byte). The cockpit's
**Image** view refuses all three before they leave the box, exposes every parameter at the model's
own defaults with a **Reset** button, and ships prompts and sample images to try.

**One image at a time.** The diffusion scheduler has no admission cap, so two concurrent
requests do not queue, they each take a working set: measured, one generation holds 31.2 GB
and eight in a row hold exactly the same, but two at once held 90.5 GB of this box's 121.6
and the engine stopped answering. The cockpit refuses a second one in under a millisecond
and says why, and it refuses a call whose images add up to more pixels than the largest
call measured here (one 2752x1536 image): the images of a call are one batch. The runtime
cannot abort a generation, so the Image view's **Cancel** restarts the lane, in about a
minute.

Editing redraws the whole picture rather than patching it: the edit you ask for happens, and the
rest comes back with about twice the fine detail of what you sent (2.16x, reproduced across every
reference, prompt, step count and guidance setting). Licence: Qwen Research, **not commercial**.

Every number, every refusal and how the runtime is pinned: **[docs/image-lane.md](docs/image-lane.md)**.

## Videos: MiniMax-H3 on the same box

Every plain install includes a video lane beside the others since v1.20: text to video
with joint video-and-audio, plus first/last-frame conditioning. It needs about 174 GB of
headroom. A plain install puts in its units, and its first Load from the cockpit builds its runtime
and fetches its checkpoint; `--with-video` installs it whole now and proves it with one 4 s video
(about 23 minutes with its boot).
`--no-video` leaves it out of the run that passes it; `--with-video` installs it whole now:

```bash
curl -fsSL https://get.alzeo.ai | bash -s -- --with-video
```

Then it is a lane driven like the others: on the cockpit's Lanes view, pick
**MiniMax-H3** and press **Load**: one action that switches the boot, stops the serving
lane and starts this one (about 12 min to answer). From a terminal,
`./prepare-lane.sh video` builds the lane the first time (no sudo), and `./switch-model.sh video`
does the switch and prints the rest.

It serves the SGLang cookbook's MiniMax-H3 recipe as upstream wrote it, on the v0.5.21
release, with one local patch (an idle lane waits on its socket instead of holding a CPU
core): the cookbook verifies about 12.1 s per denoise step, about 40 s of decode and about
12 min per warm 4 s 480P request on the DGX Spark, with no flags at all. One request at a
time; the Video view refuses a second one, and a duration outside the cookbook's 4 to 15 s band.

**A Turbo switch** in the Video view puts the cookbook's recommended speed adapter (larryvrh's
MiniMax-H3 Turbo LoRA, 8 steps) on for one video and takes it off after: 4 s at 480P in
**127 s against 623 s** for the base at its 50 steps, the same prompt, measured here, the
speech intact, and the base's next video identical to the byte to one made before. It is
admitted at 480P and 4 s for now, the sizes measured with it.

Every number, every refusal and how the runtime is pinned: **[docs/video-lane.md](docs/video-lane.md)**.

## Kolibri-1: Aleph Alpha's German and English model on the same box

Since v1.29 every plain install includes a fifth lane: [Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1),
Aleph Alpha's open model (Apache 2.0), a 78B mixture of experts with 3.5B active per token,
built for German and English, with reasoning and tool calls. SGLang cannot load it, so it runs
on Aleph Alpha's own serving stack: vLLM 0.29 with their plugin, built here for ARM64 from
their Dockerfile, with the model card's settings (temperature 1.0, top_p 0.97, top_k 128, a
262,144-token window, reasoning on, at the effort a request asks for). It serves on the text
port behind the same proxy and key, so every client reaches it as model `kolibri-1`, OpenAI or
Anthropic dialect alike. It needs about 102 GB, installed on demand: a plain run puts its units
on the box, and its first Load from the cockpit builds its image and fetches its checkpoint
(`--all-weights` or `--with-kolibri` does it at install); `--no-kolibri` leaves it out of the run
that passes it.

On the cockpit's Lanes view, pick **Kolibri-1** and press **Load** (about 10 minutes to answer);
from a terminal, `./prepare-lane.sh kolibri` the first time (it builds its image, no sudo), then
`./switch-model.sh kolibri`. Two checkpoints, measured here:

| | decode, 1 / 8 / 16 streams | weights | quality against the official FP8 |
|---|---|---|---|
| `kolibri` (default): Aleph Alpha's FP8 | 48.0 / 165.8 / 202.0 tok/s | 73.6 GiB | the reference, deterministic to the bit |
| `kolibri-nvfp4`: its experts in NVFP4 | 52.9 / 248.2 / 377.2 tok/s | 42.8 GiB | English and German level; French about 4 % of perplexity weaker |

Every number, the builds tried and why this one: **[docs/kolibri-lane.md](docs/kolibri-lane.md)**.

## Nemotron 3.5 Bolt: NVIDIA's 74B that reads images and video, in 24 GB

Since v1.34 every plain install includes a sixth lane: [Nemotron 3.5 Bolt](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB),
NVIDIA's open model, a 74B mixture of experts with 9B active per token whose experts NVIDIA
compressed to 2 bits so that the whole of it holds in 24 GB. It reads text, images and video, calls
tools and reasons (by default, a shorter way on request, or not at all). It runs on vLLM as NVIDIA's
model card serves it on a DGX Spark, with its LiLiCorr draft model and NVIDIA's b12x kernels for the
GB10, 16 requests at a time over a 262,144-token window. It serves on the text port behind the same
proxy and key, so every client reaches it as model `nemotron-3.5-bolt`, OpenAI or Anthropic dialect
alike; images and videos come inside the request, 16 images and 2 videos per conversation. It needs
about 51 GB, installed on demand: a plain run puts its units on the box, and its first Load from the
cockpit builds its image and fetches its checkpoint and drafter (`--all-weights` or
`--with-nemotron` does it at install); `--no-nemotron` leaves it out of the run that passes it.

On the cockpit's Lanes view, pick **Nemotron 3.5 Bolt** and press **Load** (about 8 minutes to
answer); from a terminal, `./prepare-lane.sh nemotron` the first time (it builds its image, no
sudo), then `./switch-model.sh nemotron`. Measured here:

| | |
|---|---|
| one request, real work, reasoning off | 140 tok/s rewriting code, 63 summarising, 50 writing prose |
| several at once, in all (median of 3 passes) | 74.8 / 113.4 / 163.6 / 201.2 tok/s at 1 / 4 / 8 / 16 streams |
| without its draft model (one pass, at 0.45 of the pool) | 30.3 / 80.3 / 124.8 / 178.0 tok/s |
| KV cache | 6.5 million tokens: 24 requests at the full window |
| an agent's next turn, 40,000 tokens | 5.0 s before the first token, 79 % of the prompt from the prefix cache |
| long context | a code hidden in 252,000 tokens found 3 times in 3 |

On random tokens, which its draft model cannot guess, it gives 19 to 77 tok/s from 1 to 16 streams.
Every number, the settings tried and why these: **[docs/nemotron-lane.md](docs/nemotron-lane.md)**.

## Nemotron 3.5 Super VL: NVIDIA's 120B with vision and a 1M-token window

Since v1.35 every plain install includes a seventh lane: [Nemotron 3.5 Super VL](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4),
the model Bolt was compressed from: a 120B mixture of experts with 12B active per token, in NVFP4,
that reads text, images and video, calls tools and reasons (by default, a shorter way on request, or
not at all), over a window of 1,048,576 tokens. It runs on vLLM as NVIDIA's model card serves it on
a DGX Spark, with its LiLiCorr draft model, 4 requests at a time sharing its cache, in the Nemotron
lane's image (the card's own vLLM build does not hold the full window with this box's media limits:
[the measurements](docs/nemotron-super-lane.md)). It serves on the text port behind the same proxy
and key, as model `nemotron-3.5-super-vl`, OpenAI or Anthropic dialect alike; images and videos come
inside the request, 16 images and 2 videos per conversation. It needs 77 GB beside the Nemotron
lane (102 without it), installed on demand like the others: `--with-nemotron-super` or
`--all-weights` does it at install, `--no-nemotron-super` leaves it out.

On the cockpit's Lanes view, pick **Nemotron 3.5 Super VL** and press **Load** (about 9 to 11
minutes to answer); from a terminal, `./prepare-lane.sh nemotron-super` the first time, then
`./switch-model.sh nemotron-super`. Measured here:

| | |
|---|---|
| one request, real work, reasoning off | 70 tok/s rewriting code, 36 summarising, 31 writing prose |
| several at once, in all | 45.6 / 51.9 / 81.7 tok/s at 1 / 2 / 4 streams |
| KV cache | 1.17 to 1.38 million tokens: the whole window more than once |
| long context | a code hidden in 32,000, 128,000, 500,000 and 1,000,000 tokens found 12 times in 12; at a million, the first token after 19 and a half minutes, 16 s when the same prompt comes back |

Every number, the builds tried and why this one: **[docs/nemotron-super-lane.md](docs/nemotron-super-lane.md)**.

## Qwen3.8 Flash-Next FP4-Local: NVIDIA's FP4 build of the flash model, on vLLM

Since v1.37 a plain install includes an eighth lane: [Qwen3.8-Flash-Next FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local),
NVIDIA's own build of the flash model for one local GPU. Its experts are in NVFP4 and its other
layers in MXFP8, refined by quantization-aware distillation, and its n-gram table, in NVFP4 too,
stays inside the checkpoint's files, read where it lies at every token: nothing is written at boot.
It runs on vLLM with NVIDIA's b12x kernels, in the community image and with the command its model
card gives for a DGX Spark, with its MTP head drafting 4 tokens and 8 requests at a time, and one
setting of PyTorch's allocator that keeps its boot from taking the box's memory. It serves
on the text port behind the same proxy and key, as model `qwen3.8-flash-next-fp4`, OpenAI or
Anthropic dialect alike, reasoning at `lean` unless a request asks for another level, as on the
other Qwen lanes (`FLASH_LOCAL_EFFORT=xhigh` gives it its model card's `xhigh`), images inside the
request. It needs 121 GB, installed on demand like the others: `--with-flash-local` or
`--all-weights` does it at install, `--no-flash-local` leaves it out. Contributed by Dimitris
Kontokostas ([#55](https://github.com/hasso5703/alzeo/pull/55)).

On the cockpit's Lanes view, pick **Qwen3.8 Flash-Next FP4-Local** and press **Load** (17 to 19 minutes to
answer the first time, about 5 and a half after). From a terminal, `./prepare-lane.sh flash-local`
the first time, then `./switch-model.sh flash-local`. Measured here, against the flash lane:

| | flash (SGLang) | Qwen3.8 Flash-Next FP4-Local |
|---|---|---|
| alone / 8 at a time, real text at the agents' sampling, both at `lean` | 43.8 / 123.7 tok/s | 47.4 / 106.6 tok/s |
| GSM8K (1,314) / HumanEval (164) | 97.49 % / 96.95 % | 97.64 % / 98.17 % |
| prefill, one 32K prompt | 1,617 tok/s | 2,141 tok/s |
| KV cache / free memory in service | 467,328 tokens / 9.2 to 12.1 GiB | about 950,000 tokens / 16.6 to 19 GiB |
| disk / a later boot | 223 GB / 12 to 15 min | 121 GB / about 5 min 30 s |

Its n-gram table is read at every token, so it must sit on the internal disk: from a USB SSD, eight
requests decoded no faster than one (15.6 tok/s in all, against 77.7). With the Hugging Face cache on
another disk, the Load copies the table's seven files (32 GB) beside the home directory and mounts
them over the cache's own. Every number, the recipe and the settings measured against it:
**[docs/flash-local-lane.md](docs/flash-local-lane.md)**.

## Ornith 1.5 122B: Ornith AI's 122B with vision and a 1M-token window

Since v1.38 a plain install includes a ninth lane: [Ornith 1.5 122B](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4),
Ornith AI's mixture of experts of the Qwen3.5 family, under the MIT licence: 122B parameters with 8
of its 256 experts active per token, that reads text, images and video, calls tools and reasons (on by
default, off on request), over a window of 1,048,576 tokens, its own 262,144 stretched four times
with YaRN. Its authors' NVFP4 build runs on vLLM with NVIDIA's b12x kernels, in the Qwen3.8 Flash-Next FP4-Local
lane's image, its MTP head drafting 2 tokens, 8 requests at a time. It serves on the text port behind
the same proxy and key, as model `ornith-1.5-122b`, OpenAI or Anthropic dialect alike, images and
videos inside the request. It needs 78 GB beside the Qwen3.8 Flash-Next FP4-Local lane (96 without it), installed on demand like
the others: `--with-ornith-122b` or `--all-weights` does it at install, `--no-ornith-122b` leaves it out.

On the cockpit's Lanes view, pick **Ornith 1.5 122B** and press **Load** (5 and a half minutes the first
time, while b12x tunes its kernels, 2 to 4 after). From a terminal, `./prepare-lane.sh ornith-122b` the first time,
then `./switch-model.sh ornith-122b`. Measured here, at its window of a million:

| | |
|---|---|
| one request, `./bench.sh`, greedy | 42.2 to 42.4 tok/s median: 41 to 43 on code, reasoning and math, 32 to 33 on free prose |
| five real jobs at its sampling, in all | 41.2 / 68.1 / 90.0 tok/s at 1 / 4 / 8 requests |
| GSM8K (250) / HumanEval (164) | 98.8 % / 93.9 %, against 97.6 % / 95.1 % at its native window on the same box: within the engine's run-to-run noise |
| KV cache | 1,301,680 tokens, fixed: the whole window 1.24 times over |
| long context | a code hidden at 499,974 tokens found, its first token after 19 and a half minutes, and one at 900,055 (its drafting off) after 55 |
| an agent's next turn, at 40,000 tokens | on the second GX10, its first token after 0.54 to 0.58 s with 99.9 % of the prompt from the cache, where it took 5.1 s before v1.38.3; with opencode and Claude Code, 99 to 100 % from the cache and a turn about twice as fast ([how](docs/ornith-lane.md#an-agents-turns-what-comes-back-from-the-cache)) |

Every number, the engines tried and why this one: **[docs/ornith-lane.md](docs/ornith-lane.md)**.

## Qwen3.8 Flash-Next Unsloth GGUF: the flash model on llama.cpp

Since v1.48 a plain install includes a tenth lane, the first on [llama.cpp](https://github.com/ggml-org/llama.cpp):
[Unsloth's GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) of Qwen3.8-Flash-Next, in its 3-bit
UD-IQ3_XXS since v1.49 (51.1 GiB of weights) or its dynamic 4-bit UD-Q4_K_XL (76.9, the lane's own in v1.48, whose
figures follow), served by llama.cpp's own server from the image its project publishes,
pinned by digest, with llama.cpp's n-gram lookup and ggml-org's DFlash2 draft (Q8_0) proposing tokens. The model's
n-gram table (26.8 GiB) stays on the disk and is read row by row as the tokens need it (`--lazy-mode on`), so the lane
holds 95.3 GiB of the GPU's memory at ready and leaves 12.8 to 19.6 GiB to the box (measured as it ships), with two requests at once, each with a window
of its own of 262,144 tokens; `FLASH_UNSLOTH_CONTEXT=1m ./install-flash-unsloth.sh --units-only` gives one request at a
time a window of 1,048,576 tokens instead, from its next Load (YaRN at four times, 16.1 GiB left to the box at ready). It serves on the text port behind the same proxy
and key, as model `qwen3.8-flash-next-unsloth`, OpenAI or Anthropic dialect alike, text only (the GGUF's vision
projector is not loaded). Its chat template is the GGUF's own with the same fixes as the other Qwen lanes', `lean` its
default. It needs 90 GB (85 for its files, 4.5 for the image; 83 more for UD-Q4_K_XL's), installed on demand like the others:
`--with-flash-unsloth` or `--all-weights` does it at install, `--no-flash-unsloth` leaves it out.

On the cockpit's Lanes view, pick **Qwen3.8 Flash-Next Unsloth GGUF** and press **Load** (35 to 50 s to answer with its
files on the internal disk, 50 to 281 s from a USB disk, the first answers slower after a slow start). From a terminal,
`./prepare-lane.sh flash-unsloth` the first time, then `./switch-model.sh flash-unsloth-iq3`. Measured on the reference box
with llama.cpp's images in the lane's load mode, its files on the USB SSD, one request at a time at the model card's
sampling, on 2026-11-12:

| | code | reasoning | prose | a rewrite of code |
|---|---|---|---|---|
| no draft (b12282's image) | 27.9 | 27.7 | 27.3 | 27.4 tok/s |
| the DFlash2 draft, Q8_0 (b12282's image) | 53.8 | 58.8 | 31.3 | 52.0 tok/s |
| **n-grams, then DFlash2: the lane's (b12316's image, the pinned one)** | **51.8** | **56.9** | **31.5** | **123.7 tok/s** |

The median of three passes, and each text's first pass with the n-grams, whose pool keeps what a pass wrote. On b12282's
image the n-grams slowed the draft down (46.9 / 43.9 / 22.9 / 116.2 tok/s), hence b12316. Two requests at once gave 63.2
tok/s in all (34.2 each) against 54.2 for one (llama.cpp b12291 built on the box, the DFlash2 draft alone), each with a
window of its own, so that neither can make the other fail. A window shared by several requests (`-kvu`) is refused for
now: llama-server stopped itself under load in four of the nine runs that shared one on 2026-11-12 (llama.cpp's
open issue 31656, which the lane page details). The whole window is read: three codes of three found in a prompt of
255,529 tokens; with YaRN, 524,288 tokens is an option, and the 1M mode's 1,048,576 too (the KV cache in q8_0: three
codes of three in 985,296 tokens). GSM8K 98.4 % (250 questions) and HumanEval 99.4 % (164 problems) at the `medium`
effort and temperature 0, and 20 tool calls right out of 20 (llama.cpp b12291 built on the box, the DFlash2 draft
alone); MMLU not measured; in its 1M mode, GSM8K 98.0 % (250 questions) and HumanEval 98.2 % (164 problems, pass@1). These are measures of minutes run back to back,
the box's hottest zone at 88 to 95.5 °C; 75 min of continuous load through the proxy took it to 94.4 °C (2026-11-13). Every number and the settings measured:
**[docs/flash-unsloth-lane.md](docs/flash-unsloth-lane.md)**.

Two quantizations, one lane, as Kolibri's two checkpoints (v1.49): UD-IQ3_XXS, `flash-unsloth-iq3`, is the lane's
default, its experts in 3-bit (51.1 GiB of weights, the same n-gram table), under the same model name, four requests at
once with 262,144 tokens each (its KV cache in q8_0) and the same 1M mode; `./switch-model.sh flash-unsloth` serves
UD-Q4_K_XL instead. One request at temperature 0, each text's first pass: 69.4 / 76.4 / 37.7 / 171.7 tok/s in code,
reasoning, prose and a rewrite of code, against 55.6 / 60.5 / 32.0 / 129.8 for UD-Q4_K_XL (2026-11-14, one measure
each). On the same bench (llama.cpp b12291 built on the box, four requests at once): GSM8K 98.8 % (250 questions,
98.4 % for UD-Q4_K_XL) and HumanEval 98.2 % (164 problems, 99.4 %), and the box kept 28.7 GiB available at the lowest
under GSM8K's four requests (37 at ready); eight windows ran it down to the memory guard. MMLU not measured. A box that
served UD-Q4_K_XL because v1.48 installed it moves to UD-IQ3_XXS at its update; one whose owner chose it keeps it.

## The Liquid AI lanes: LFM2.5 24B-A2B on SGLang and LFM3 1.7B on vLLM

Since v1.51 a plain install includes two lanes of [Liquid AI](https://www.liquid.ai)'s models, hybrids of short
convolutions and attention, under the LFM Open License v1.0, which does not license commercial use by a company with
an annual revenue of 10 million US dollars or more:

- **LFM2.5 24B-A2B**, a mixture of experts of 24B parameters with about 2B active per token, in Liquid AI's FP8 with
  its own DSpark draft, on SGLang in the 27B lane's image, at its window of 131,072 tokens, as model
  `lfm2.5-24b-a2b`. It reasons before every answer: its template has no switch for it. It needs 26 GB beside the
  27B lane (80 without its image): `--with-lfm25` or `--all-weights` does it at install, `--no-lfm25` leaves it out.
- **LFM3 1.7B**, which Liquid AI post-trained for agent harnesses, in its NVFP4 build, on vLLM's own nightly image
  (LFM3 is in no vLLM release yet), at its window of 262,144 tokens, as model `lfm3-1.7b`. It reasons by default and
  can be asked not to. It needs 41 GB: `--with-lfm3` or `--all-weights` does it at install, `--no-lfm3` leaves it
  out.

Both serve on the text port behind the same proxy and key, OpenAI or Anthropic dialect alike, text only. On the
cockpit's Lanes view, pick **Liquid AI LFM2.5 24B-A2B** or **Liquid AI LFM3** and press **Load**. From a terminal,
`./prepare-lane.sh lfm25` (or `lfm3`) the first time, then `./switch-model.sh lfm25` (or `lfm3`). Measured on the
reference box, the GPU clock capped at 2,000 MHz, the LFM3 column in a test container of its own and the LFM2.5
column the lane as it ships, through the proxy:

| | LFM3 1.7B NVFP4, 2026-11-16, no memory share set | LFM2.5 24B-A2B FP8 + DSpark, 2026-11-19, the lane as it ships |
|---|---|---|
| one request alone | 87.7 tok/s (1,024 tokens in, 512 out) | 102.2 tok/s (1,024 tokens in, 191 out of at most 512) |
| many at once, in all | 3,911.8 tok/s at 128 requests | 389.2 tok/s at 8 requests, 73.4 per stream |
| GSM8K (250) | 0.896 | 0.912 (the 2026-11-14 trial, no parser) |
| a long prompt | 131,072 tokens, 10.2 s to its first token | not measured yet |
| an agent's next turn | 99 to 100 % from the prefix cache | 94 % from the prefix cache, from its second turn |
| ready | 160 s at its first boot | 292 s |

The LFM3 lane sets a memory share of 0.75, as vLLM's nightly grows its KV cache into all the memory left (with none
set, the box kept 1,087 MiB available at its lowest): measured at that share, the lane as it ships on 2026-11-19,
through the proxy, it was ready in 133 s with 20 GiB available at its lowest, one stream at 90.7 tok/s and 8 at once
732.2 tok/s in all (1,024 tokens in, at most 512 out), and an agent's next turn 99 to 100 % from the prefix cache.
Every number, what is not measured yet and why: **[docs/lfm3-lane.md](docs/lfm3-lane.md)** and
**[docs/lfm25-lane.md](docs/lfm25-lane.md)**.

## Inkling 2 Mini: a looped mixture of experts and its 1M window, on SGLang

Since v1.59.0 a plain install includes Thinking Machines' [Inkling 2
Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0), a looped mixture of experts: 26.4B
parameters with 3.4B active, its middle twelve layers run three times per token, text and images in, a window of
1,048,576 tokens. It serves on SGLang, from the `inkling-2-mini` image SGLang's cookbook gives it (it is in no SGLang
release yet), with the cookbook's DGX Spark recipe, a few flags measured on the box and the DSpark draft head of its
checkpoint, at the 27B lane's memory share (0.76), whose KV cache holds the whole window (1,197,056 tokens measured),
on the text port behind the same proxy and key, as model `inkling-2-mini`. It reasons at the effort a request asks
(`none` to `xhigh`, `high` by default). It needs 75 GB (21 checkpoint, 54 for its image while it is pulled):
`--with-inkling` or `--all-weights` does it at install, `--no-inkling` leaves it out. On the cockpit's Lanes view,
pick **Inkling 2 Mini** and press **Load**; from a terminal, `./prepare-lane.sh inkling` the first time, then
`./switch-model.sh inkling`.

The 27B stays the lane a box serves by default. With the flags it has since v1.60.0, the Inkling lane was ready 127 to 226 s
after its unit's start (five starts, 2026-12-01), where the seven before took 229 to 302 s, and served 48 agents for 30 min at
161.8 tok/s in all; at its share of 0.76 (2026-11-24) it held 84.4 GiB of GPU memory once ready, and its own unit found
a needle in a prompt of 960,037 tokens and decoded 62.6 tok/s on `bench.sh`, both days with the GPU clock capped at
2,000 MHz. At the recipe's share of 0.45 it was measured on the reference box on 2026-11-22, against the 27B lane the
same evening by the same tools (the quality from 2026-11-22 to 24, which the share does not change):

| | Inkling 2 Mini, the recipe at 0.45 | Qwen3.8 27B, its unit |
|---|---|---|
| `bench.sh`, greedy median | 64.7 tok/s | 72.3 tok/s |
| one stream / 8 at once, in all | 30.3 / 89.2 tok/s | 34.0 / 119.0 tok/s |
| GSM8K (250) | 0.980 at its default effort, 0.972 at its highest | 99.2 % |
| HumanEval (164), pass@1 | 0.976 at its default effort | 97.6 % at temperature 0 ([asus-gx10.md](docs/asus-gx10.md)) |

A 64 GB DGX Spark leaves it out until a 64 GB run measures it. Every number, what is not measured yet and why:
**[docs/inkling-lane.md](docs/inkling-lane.md)**.

## Qwen4 35B-A3B: Qwen's first Qwen4, with a DFlash2 draft, on SGLang

Since v1.62.0 a plain install includes Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0),
released on 2026-12-04: a mixture of experts of 35B parameters with 3B active per token, beside a 20B n-gram embedding
table, Gated DeltaNet and Qwen Sparse Attention layers, text and images in, a window of 1,048,576 tokens. It serves on
SGLang, from the `qwen4` image SGLang's cookbook gives it (it is in no SGLang release yet), with the DFlash2 arm of the
cookbook's DGX Spark recipe for RadixArk's NVFP4 of it: RadixArk's DFlash2 draft proposes 7 tokens at a time, and the
model's KV cache, in FP8, holds the whole window (1,278,336 tokens at its share of 0.72, 41 requests at a time), on the
text port behind the same proxy and key, as model `qwen4-35b-a3b`. It reasons at the effort a request asks (`off`,
`low`, `high` or `xhigh`, `high` by default; the proxy maps the other levels clients send onto these four). It needs
101 GB (48 checkpoint and draft, 53 for its image while it is pulled): `--with-qwen4-35b` or `--all-weights` does it at
install, `--no-qwen4-35b` leaves it out. On the cockpit's Lanes view, pick **Qwen4 35B-A3B** and press **Load**; from a
terminal, `./prepare-lane.sh qwen4-35b` the first time, then `./switch-model.sh qwen4-35b`.

The 27B stays the lane a box serves by default. Qwen's card gives Qwen4-35B-A3B 61.8 on DeepSWE v1.1 where the 27B has
42.2, 21.2 on Terminal-Bench 4.1 where it has 5.6, 51.7 on NL2Repo where it has 42.3, and 86.9 on GPQA where it has
89.2. Measured on the reference box on 2026-12-04, the lane's flags against the 27B lane's unit on 2026-12-02, by the
same tools, the GPU clock capped at 2,000 MHz (lower bounds):

| | Qwen4 35B-A3B, the lane's flags | Qwen3.8 27B, its unit |
|---|---|---|
| `bench.sh`, greedy probes | 85 to 127 tok/s | 69 to 82 tok/s |
| one stream / 8 at once, in all (1,024 tokens in, 512 out) | 61.1 / 186.7 tok/s | 34.1 / 155.6 tok/s |
| 24 agents x 4 turns, in all (first token, median) | 105.8 tok/s (2.7 s) | 96.4 tok/s (45.4 s) |
| a prompt of 100,000 tokens, prefilled | 24.8 s (at the recipe's share, 0.65) | 92.9 s |
| GSM8K (250, reasoning, temperature 0) | 0.976 (at 0.65) | 0.992 |

With the GPU clock free, the lane's unit as installed and loaded as the cockpit loads it (2026-12-04, NVIDIA driver
595.99.02): `bench.sh`'s greedy medians 113.6 and 121.5 tok/s, by kind of text (medians of four runs) 127.2 on reasoning,
106.5 on code, 136.7 on math at temperature 0.6 and 50.5 on free prose; 64.1, 132.1, 182.4 and 220.1 tok/s in all at 1,
4, 8 and 16 requests; 24 agents at 107.4 tok/s in all, their first token in 2.7 s; a prompt of 100,000 tokens prefilled
in 24.3 s; a KV cache of 1,309,760 tokens that boot. On Artificial Analysis's agent benchmarks it is level with Claude
Opus 4.8 on Terminal-Bench 4.1 (21.2% against 21.7%) and ahead of it on AA-Briefcase (Elo 1485 against 1320) and
AutomationBench-AA (57.9% against 45.6%), behind it on GDP.pdf (15.6% against 22.8%).

From sixteen streams at once the MTP head of its checkpoint serves it faster than DFlash2 (242.7 against 223.7 tok/s;
24 agents, 146.6 against 105.8). Every number, what is not measured yet and why: **[docs/qwen4-35b-lane.md](docs/qwen4-35b-lane.md)**.

## Speech: Qwen3-ASR and Kokoro, on the CPU, beside any lane

Installed by the one command since v1.58.0 (`--no-speech` leaves it out of a run): speech
recognition in 30 languages (Qwen3-ASR) and 41 voices in seven languages (Kokoro-82M), behind
OpenAI-compatible audio routes on `127.0.0.1:30024`. It runs on the CPU alone, five small cores for each engine and no GPU
memory, so it sits beside whichever lane serves: with both engines busy, the flash lane's
decode did not move (47.5 tok/s).

```bash
sudo systemctl start qwen38-speech.service    # it is installed stopped: 2.5 GB of host memory once running
SPEECH_BOOT=1 ./install-speech.sh             # or start it now, and with the box
```

It reads any audio ffmpeg reads (a phone's m4a, a browser's webm), cuts long recordings
into pieces of 30 s at their quiet moments, and answers the official OpenAI SDK as it
is. The languages, every number and the limits: **[docs/speech-lane.md](docs/speech-lane.md)**.

## The 1M context mode

Since v1.12.1 a plain 27B install serves a **1,010,000-token window** (YaRN static scaling, the
fraction above, the keepalive proxy required, and the opencode limits fitted to the pool your own
boot actually got). `CONTEXT_MODE=native ./install.sh` serves the 262,144 window instead, and a
re-run keeps the window the box chose, both directions. What it costs, the boot lottery on
the pool, the proxy guards it makes load-bearing, the 535,361-token field session, and how to go
back: **[docs/context-1m.md](docs/context-1m.md)**.

## The flash lane: Qwen3.8 Flash-Next (176B) on one Spark

Qwen's official validation environment for this model is a dual GB300 node and the public Spark
recipes run it on two boxes. This lane runs it on **one**, at the model's full 262K window and
full NVFP4 quality, because the 47.7 GiB FP8 N-gram table leaves memory entirely: it lives in a
sparse file on the local NVMe and the gather kernel reads its rows through GB10's host page
tables. Three serving tiers trade concurrency against context, and `FLASH_TIER=` picks one.
Everything measured, per tier, plus the three flash targets: **[docs/flash-lane.md](docs/flash-lane.md)**.

## opencode integration

The installer writes a ready-to-use provider config, an `oc` launcher (on OpenCode 2, the default
since v1.56.0, it appends `--auto`; on 1.x it lifts opencode's hidden 32K output cap), limits that
cannot 400, reasoning-effort variants, and a chat template patched for agentic clients.
`./install.sh --no-opencode` installs the API and nothing else, and the choice sticks. What each piece is for, and why the config points at the proxy port rather than the
engine: **[docs/opencode.md](docs/opencode.md)**.

The same generated config is also the single source for **[pi](https://pi.dev)** and **[omp](https://omp.sh) (oh-my-pi)**: `./pi-gen.py` derives their ready configs (`~/.config/qwen38/pi/` JSON, `~/.config/qwen38/omp/` YAML converted from it, one build), and once you ran it, a switch and a fit regenerate them; copying them into the agent's directory stays yours. **[docs/pi.md](docs/pi.md)**.

## The nine targets of the Qwen lanes, and switching between them

| choice | version, as the cockpit names it | checkpoint | revision | engine, unit |
|---|---|---|---|---|
| `stock` (default) | Qwen3.8 27B NVFP4 · RadixArk | `RadixArk/Qwen3.8-27B-NVFP4` | `52d1adc` | SGLang 1.0.0, `qwen38-sglang` |
| `uncensored` | Qwen3.8 27B abliterated NVFP4 · edp1096 | `edp1096/Huihui-RadixArk-Qwen3.8-27B-abliterated-NVFP4` | `21565d3` | SGLang 1.0.0, `qwen38-sglang` |
| `fp8` | Qwen3.8 27B FP8 · Qwen | `Qwen/Qwen3.8-27B-FP8` | `017b9c7` | SGLang 1.0.0, `qwen38-sglang` |
| `uncensored-fp8` | Qwen3.8 27B abliterated FP8 · edp1096 | `edp1096/Huihui-Qwen3.8-27B-abliterated-FP8` | `603028a` | SGLang 1.0.0, `qwen38-sglang` |
| `arete` | Arete 27B NVFP4 · atakans | `atakans/Arete-27B-NVFP4` | `50235ef` | SGLang 1.0.0, `qwen38-sglang` |
| `daisyrose` | DaisyRose 27B NVFP4 · RadixArk | `RadixArk/DaisyRose-27B-NVFP4` | `c4d85c5` | SGLang 1.0.0, `qwen38-sglang` |
| `flash` | Qwen3.8 Flash-Next NVFP4 · RadixArk | `RadixArk/Qwen3.8-Flash-Next-NVFP4` | `7b71922` | SGLang nightly 53295c6, `qwen38-flash` |
| `flash-uncensored` | Qwen3.8 Flash-Next abliterated NVFP4 · dealignai | `dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4` | `be794b9` | SGLang nightly 53295c6, `qwen38-flash` |
| `flash-nvda` | Qwen3.8 Flash-Next NVFP4 · NVIDIA | `nvidia/Qwen3.8-Flash-Next-NVFP4` | `fc694b5` | SGLang nightly 53295c6, `qwen38-flash` |

The ids in the first column are what `MODEL_CHOICE`, `./switch-model.sh` and the cockpit's API take; they did not change
when the cockpit took the official names (v1.45.0).

`./switch-model.sh` also takes `image`, `image-turbo`, `video`, `kolibri`, `kolibri-nvfp4`, `nemotron`, `nemotron-super`, `flash-local`, `ornith-122b`, `flash-unsloth`, `flash-unsloth-iq3`, `image-h3`, `transcribe`, `lfm25`, `lfm3`, `inkling` and `qwen4-35b`: each lane's section above says what it serves.

`flash-uncensored` is the abliterated build of the tree this lane already
serves, and it was chosen on evidence rather than on downloads: of the
abliterated Flash-Next exports published for this architecture, this one has
**206 shards with the same names as RadixArk's export and 205 of them
byte-identical in size**, the same index, the same `hf_quant_config` and the same
chat template. It is an abliteration OF what this lane serves, so every serving
flag transfers unchanged, MTP and the vision tower included. Validated here:
boot 10 min 40 s, KV pool 473,664 tokens, decode 45.4-46.4 tok/s on code,
canaries 4/4, needle 1/1 exact at 120K, prefix caching x5.9, and **0 refusals out
of 5** deliberately blunt probes, which is the point of the variant. Safety
refusals are removed, which moves the guardrails onto you: filtering, human
review and access control are yours to supply, and the proxy in front of the
lane listens on every interface by default, with the API key as its only gate
(`PROXY_BIND=127.0.0.1` keeps it on the box).
Two alternatives were rejected for stated reasons, both worth knowing if you go
looking: `orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4` is a different
packaging (18 shards, 170.9 GiB, no `hf_quant_config`, a separate
`model-mtp.safetensors`), and the Mia/Keys splice cannot be served here at all,
because it is built on the vLLM tree
(`Qwen3_8FlashNextForConditionalGeneration`, `model_type qwen3_8_flash_next`)
while SGLang registers only `Qwen4ExpForConditionalGeneration`, with zero
mentions of the other name anywhere in the image.

`flash-nvda` is NVIDIA's own ModelOpt **MIXED_PRECISION** export of the same
176B model: NVFP4 routed experts, an FP8 N-gram table and FP8 block-scaled MTP
experts, ~124 GiB. Same lane, same tiers, one difference that matters and two
flags that carry it: its MTP draft is fp8 rather than BF16, which leaves a much
larger KV pool at identical pins (upstream measured 174K tokens against 93K on
the cookbook's 8-request cell). It is served with **no `--quantization`**, because
it resolves to `modelopt_mixed` on its own, and with **`--moe-runner-backend
flashinfer_cutlass`** pinned, because the mixed-precision auto-default picks
`flashinfer_trtllm` on GB10 and the NVFP4 MoE method rejects it at autotune.
`./switch-model.sh flash-nvda` rewrites the model path, the revision and that
flag pair together. The two exports were measured against each other probe for
probe on 2026-09-18 (BENCHMARKS.md, "RadixArk against NVIDIA, head to head"):
their N-gram tables are the same bytes, their expert calibrations are not, and
they tie on GSM8K, MMLU, HumanEval and tool calling inside the sampling noise.
The lane keeps `flash` as its default on the one measurement that is outside
that noise, and it is the one the sentence above would not predict: a KV pool
9.6% larger on the means of eleven boots that day, non-overlapping ranges. The
174K against 93K that upstream credits to the fp8 draft was measured on a lane
without `--speculative-token-map`; this one has it, and it removes the very
disadvantage that comparison rewards. It needs the mixed-precision loader of
[sglang#38121](https://github.com/sgl-project/sglang/pull/38121), which is in the
image this repo pins.

It is also the one target whose download needs an exception. Its N-gram table
ships as a **single 53.7 GB file**, over the 50 GB ceiling the Hub's classic CDN
enforces (`MAX_HTTP_DOWNLOAD_SIZE`), and this repo pins itself to that CDN
because the Xet backend stalled at 0-8 MB/s during the release campaign where
the CDN moved 89 MB/s. Until v1.14.1 the two facts met badly: this target could
not be fetched at all. The CDN refused the file, the resume loop retried it four
times, and the run stopped on a failure naming four causes that were all the
wrong one, over a traceback that did name `hf_xet` (seen 2026-09-18, cache left
holding 74 GB of the 124). Both downloaders now answer that one refusal by
retrying the repo that hit it with Xet, then turning Xet back off, so this
target installs with the same command as the other eight.

The `uncensored` target, Qwen3.8 27B abliterated NVFP4 · edp1096, is huihui-ai's abliteration of Qwen3.8 27B
re-quantized with the identical RadixArk modelopt NVFP4 recipe (verified: same
`text_config`, same mixed 8-bit attention / 4-bit MLP quant groups, same
chat template, MTP + vision intact, ~22 GB). It refuses the least while keeping
the serving path of RadixArk's NVFP4 build.

The `arete` target, Arete 27B NVFP4 · atakans, is
[Arete 27B](https://huggingface.co/NousResearch/Arete-27B), Nous Research's fine-tune of
Qwen3.8 27B (Apache-2.0), in [atakans's NVFP4](https://huggingface.co/atakans/Arete-27B-NVFP4)
(ModelOpt 0.48.0 with NVIDIA's recipe for the 27B: NVFP4 MLP, FP8 attention, 21.1 GB, no MTP
layer). The architecture and the chat template are the 27B's, so it takes the lane's unit, image
and DFlash2 draft as they are. Its checkpoint declares no KV cache, and SGLang would give it a
bf16 one and about half the pool: its switch (and `MODEL_CHOICE=arete ./install.sh`) writes the
declaration RadixArk's NVFP4 carries into its cached config with `patch-kv.py`, after the YaRN
step, rather than pass `--kv-cache-dtype fp8_e4m3`, which would put the draft's cache in fp8 too.
Measured on the reference box on 2026-11-14 under the lane's own unit, against Nous's BF16 and
veladan's NVFP4 of the same model: a KL divergence of 0.030 to the BF16 over 30 texts, GSM8K
99.2% on 250 questions, MMLU 88.0% on 500, HumanEval 96.3%, 69 to 72 tok/s alone on `bench.sh`'s
code and reasoning prompts, the needle exact at 120,000 and 300,000 tokens, and a pool of
905,941 and 902,974 tokens on its two boots, its target's cache in fp8 and its draft's in bf16,
as `stock` serves them.

The `daisyrose` target, DaisyRose 27B NVFP4 · RadixArk, is
[DaisyRose 27B](https://huggingface.co/RadixArk/DaisyRose-27B), RadixArk's
reinforcement-learning-only fine-tune of Qwen3.8 27B (Apache-2.0; no SFT, no
distillation), in [its own NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4):
RadixArk's recipe for the 27B, layer for layer the one of
`RadixArk/Qwen3.8-27B-NVFP4` (MIXED_PRECISION, 401 layers: 208 FP8 and 193 NVFP4,
21.95 GB), with the same architecture, its tokenizer files and chat template byte for
byte (its tokenizer_config marks nine more tokens special, none of the think or tool tags:
the same text encodes and decodes the same), and its config loads with the lane image's
transformers 5.19.0, so it
takes the lane's unit, image and DFlash2 draft as they are. Its checkpoint declares no
KV cache either: its switch (and `MODEL_CHOICE=daisyrose ./install.sh`) writes the
declaration RadixArk's NVFP4 carries into its cached config with `patch-kv.py`, after
the YaRN step, as for `arete`. Nothing is measured on the reference box yet. RadixArk
publishes, at xhigh reasoning and temperature 1.0: Terminal-Bench 2.1 at 75.5 against
73.0 for Qwen3.8-27B, Terminal-Bench 4.1 at 12.0 against 5.6, SWE Bench Pro v2 at 94.7
against 91.3, GPQA Diamond at 90.7 against 89.2; several of the Qwen3.8-27B scores come
from model cards or an article, not a paired run.

**NVIDIA published its own 27B NVFP4 export on 2026-09-08**
([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)), and it
is not a new option here, for a reason worth writing down. Its quantization map is the
**same one this repo already serves**, layer for layer: 401 quantized layers, NVFP4
group-16 on the 64 MLP triplets and on `lm_head`, FP8 on all 48 linear-attention and 16
self-attention projections, `mtp*` excluded, and the three shards match the RadixArk
export **byte for byte in size** (9,965,652,544 / 9,985,757,064 / 1,970,287,672; the
weights themselves differ, as two calibrations do). One field differs and it is the one
that costs something: RadixArk declares `kv_cache_quant_algo: FP8`, NVIDIA's declares
`null`, so SGLang's `--kv-cache-dtype auto` gives it a **bf16 KV cache and about half the
pool** unless you pass `--kv-cache-dtype fp8_e4m3` yourself, which is what NVIDIA's own
card tells you to do (and what this repo already does for the FP8 pair). Two things on
that card are worth knowing: it says the checkpoint was produced with **modelopt v0.48.0**
while the checkpoint's own `hf_quant_config.json` names `0.47.0.dev80+g913f5e224`, and its
accuracy table, measured by NVIDIA on GB300 under vLLM, prices this recipe against BF16 at
**GPQA Diamond 88.01 against 88.92, Terminal-Bench 74.02 against 75.56, IFBench 78.93
against 80.07, MMMU-Pro 74.86 against 75.14**, with **AA-LCR 73.38 against 72.63** and
**SciCode 48.41 against 47.93** landing the other way. That is the size of the NVFP4
question on this model, from the people who quantized it. Adding a tenth target for a
recipe-identical export would cost 22 GB and a validation cycle for, at best, a tie: say
so in an issue if you want it, the switch surface has room.

The FP8 pair is Qwen's own release and huihui-ai's abliteration of it in the
same format. SGLang reads the weight scheme from the checkpoint's config, but
one flag does change: **the FP8 targets are served with `--kv-cache-dtype
fp8_e4m3`**. The whole 27B lane runs an fp8 KV cache; the NVFP4 checkpoints
carry their own KV scales so SGLang picks it up on its own, while Qwen's FP8
release does not and would otherwise fall back to a bf16 KV cache costing about
half the pool (measured on the same 1m unit: 771,139 tokens with the flag,
382,706 without). `install.sh` and `run.sh` add it for these two targets only.
Arete's and DaisyRose's NVFP4 declare none either, and get RadixArk's declaration in
their config instead (above).

The [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B)
states the mechanism directly: "Both NVFP4 checkpoints declare
`kv_cache_quant_algo: FP8`; SGLang's default `--kv-cache-dtype auto` honors it,
so the KV pool runs in fp8_e4m3 with the checkpoint's calibration scales
automatically." Qwen's FP8 release carries no such declaration, which is why it
is the one target that has to ask. The cookbook also prices the difference at
32.8 KB per token in fp8 against 65.5 KB in bf16, exactly the factor of two this
box measures between a flagged and an unflagged FP8 pool. Take it when you want the quantization question off the table, and know
what it costs: the weights are **30.9 GB against 21.9 GB** for NVFP4, SGLang takes
that out of the KV pool: the same 1m unit measures **863,398 tokens on NVFP4 and
771,139 on FP8**, about 92,000 fewer, and decode is bandwidth bound on GB10 so it
is also slower (**108 tok/s aggregate at
8 streams** against 135-148 for the NVFP4 default). The abliterated FP8 was
checked against Qwen's official FP8 file by file before pinning: 66 weight names
in common and not one shared hash, so the abliteration is real and not a rename,
and `lm_head` is left out of the quantization, which is what keeps an FP8
checkpoint loadable by SGLang.

Two honest gaps on the FP8 pair, still open: it does not yet carry a full
`./bench-matrix.sh` run the way the other three targets do (the 108 tok/s figure
is a single aggregate probe), and **the memory ceiling of FP8 combined with
`CONTEXT_MODE=1m` is not measured**. The "27B lane measured flat at 100K, 200K
and 300K" result (BENCHMARKS.md, "Host memory vs prompt length on the flash lane") was measured on NVFP4, and FP8
puts about 10 GB more in residence. Until that curve exists, run the FP8 pair at
native context, or watch host `MemAvailable` if you run it at 1M.

The flash target is Qwen3.8-Flash-Next (Qwen4-generation preview: 176B hybrid
MoE, 6B active, QSA sparse attention, multimodal) in RadixArk's NVFP4, served
by SGLang with the model's own NEXTN/MTP speculative head and a working radix
(prefix) cache. The twelve text units publish the same port and are never enabled
together: switching targets flips which unit starts at boot, the API surface
and the keepalive proxy stay put.

- Fresh install: `MODEL_CHOICE=uncensored ./install.sh` or
  `MODEL_CHOICE=flash ./install.sh` (one-liner: `curl -fsSL https://get.alzeo.ai |
  MODEL_CHOICE=flash bash`). Upgrades keep the installed choice.
- Existing install, within the 27B lane (`stock`, `uncensored`, `fp8`,
  `uncensored-fp8`, `arete`, `daisyrose`, in any direction): `./switch-model.sh uncensored` (or
  `stock`, `fp8`, `uncensored-fp8`, `arete`, `daisyrose`), as many times as you like. It downloads the
  checkpoint (cached after the first time), applies the 1M YaRN config patch if
  the installed unit uses `--context-length 1010000` (and, for `arete` and `daisyrose`, the fp8 KV
  cache declaration their checkpoints lack), regenerates the patched
  chat template from the target's own snapshot, rewrites the `--model-path`,
  `--revision` and KV cache lines of `/etc/systemd/system/qwen38-sglang.service`
  and daemon-reloads.
- Existing install, across lanes (`flash` ↔ any 27B target): each stack is
  prepared once (a plain run installs the other text lane's units, and its first
  Load from the cockpit, or `./prepare-lane.sh flash` / `27b`, downloads its
  image and checkpoint); after that `./switch-model.sh flash` /
  `./switch-model.sh stock` is surgical too: it re-verifies the checkpoint,
  regenerates the target's template, flips which unit is enabled at boot, and
  points the opencode default model at the target.
- `switch-model.sh` never starts, stops or restarts an engine: every switch takes
  effect on the next restart or reboot, and the script prints the exact stop/start
  commands for the engine pair it just queued. It restarts opencode-web when the
  limits it reads change (across lanes), and nothing else: the proxy's one-prompt
  ceiling follows the lane that serves by itself since v1.18.7 (until then the
  switch moved it, with a proxy restart, while the old lane still served).
- Speculation stays lossless with every target (DFlash2 drafts and MTP drafts
  are verified against the target model); only acceptance rates vary.

## Four tools worth knowing about

```bash
./bench-agent.py                  # the agent-loop shape: ms/tok on a growing conversation
./bench-agent.py --turns 6 --prefix-tokens 30000
./tools-check.py                  # can an agent execute what this checkpoint emits? 15 cases
./build-token-map.py --help       # the reduced draft vocabulary (install.sh runs it for you)
./check-pins.sh                   # does every pinned revision and digest still resolve?
```

`bench-agent.py` measures the shape an agent client actually has, which none of
the tok/s numbers above capture: it resends a growing conversation and asks for a
short answer, with the work pinned so ms/tok compares engines and not answer
lengths. The number to read is **TTFT per 1,000 added prompt tokens**: near zero
means the prefix cache is being reused, and a figure that tracks the whole prompt
means it is not, which is what to check before blaming decode. That distinction
is not academic. On vLLM a third party measured the drafter ranking *invert*
between the two shapes: MTP had the best decode on their box and the worst agent
loop, worse than no speculation at all, because their scheduler drops a cacheable
block per request when a drafter is configured. This lane does not pay that, and
`bench-agent.py` is how you check yours.

`tools-check.py` asks the question a speed number cannot: can a client execute
what comes back? Fifteen cases through this repo's own serving surface (chat
template, reasoning parser, `qwen3_coder` tool parser), scored in four buckets
that fail for different reasons. **called** and **well formed** are not the same
failure: a model that emits nothing is inert, while a model whose call the
parser cannot turn into `tool_calls` looks to a client like a plain answer full
of JSON, which it pastes back to the user. **arguments** checks the values the
request names, including the places a re-export degrades first (an escaped
newline, an apostrophe inside SQL, a date normalized to the schema's format, an
enum spelled the schema's way). **restraint** is the other direction: three
questions no tool answers, which a lane that over-triggers will call on anyway.
Run it after any switch, and with `--min` in a script to fail a run on it.

`check-pins.sh` is deliberately not in CI: a green build must not depend on
Hugging Face being up. Run it before a release, or when an install fails on a
fresh box.

## Operations

```bash
systemctl status qwen38-sglang          # 27B server state (the 27B lane, whichever of its six targets serves)
systemctl status qwen38-flash           # Flash-Next server state (target flash)
systemctl status qwen38-lfm25           # Liquid AI LFM2.5 24B-A2B server state (SGLang)
systemctl status qwen38-inkling         # Inkling 2 Mini server state (SGLang)
systemctl status qwen38-qwen4-35b       # Qwen4 35B-A3B server state (SGLang)
systemctl status qwen38-kolibri qwen38-nemotron qwen38-nemotron-super qwen38-flash-local qwen38-ornith-122b qwen38-lfm3   # the vLLM text lanes
systemctl status qwen38-flash-unsloth qwen38-transcribe                 # the llama.cpp lanes, when installed
systemctl status qwen38-embed           # the embeddings lane (pplx-embed on the CPU, beside whichever lane serves), when installed
systemctl status qwen38-clipstral       # the Mistral Multimodal Embed 1B lane (texts and images, on the CPU beside them), when installed
systemctl status qwen38-ocr             # the OvisOCR3 lane (documents read on the GPU beside them), when installed
systemctl status qwen38-image qwen38-image-h3 qwen38-video qwen38-speech   # images, video, speech, when installed
systemctl status qwen38-keepalive       # keepalive proxy state
systemctl status qwen38-dashboard       # cockpit state, if you installed it
python3 conc-check.py                   # does this lane still answer correctly at concurrency 8
python3 systemone-check.py              # /v1/systemone: every shape, every refusal, mixed with ordinary chat
# restart the lane that serves; start another one, which stops it (systemd refuses to restart a lane while another is active)
sudo systemctl restart qwen38-sglang    # 27B: ~3.5-6.5 min boot (7-8 for its FP8 and abliterated versions); the radix (prefix) cache starts empty
sudo systemctl restart qwen38-flash     # flash: ~12-15 min boot (weight load, and the PLE table written from scratch)
journalctl -u qwen38-sglang -f          # server logs (or the unit of the lane that serves)
journalctl -u qwen38-keepalive -f       # one line per proxied request (bytes, first/last event, outcome)
./bench.sh                              # re-measure this config
./bench-matrix.sh                       # per-workload profile, works on any engine
./uninstall.sh --list                   # inventory: everything any version of this repo left here, with sizes
# one model, engine image, runtime, table or cache, the rest kept: its Delete in the cockpit's Library view
./uninstall.sh                          # removes services + config; prints reclaim commands for data it found
./uninstall.sh --yes                    # same, and deletes ~/.config/qwen38 (API key) without asking; opencode's config loses this box's providers
# the images the installer pulls by digest are tagged qwen38-pinned:<lane>-<digest>, so a docker image prune leaves them alone
```

Killing an abandoned generation, reading a dead decode from both sides of the wire, the opt-in
extras, and what an upgrade from an earlier version actually does:
**[docs/operations.md](docs/operations.md)**.

## The cockpit (installed by default)

A local dashboard for this stack: what is served right now, whether it is healthy for real, and
the handful of actions you would otherwise type by hand. A stdlib backend (cockpit.py and six modules beside it), no pip and no
venv. Since v1.12 `install.sh` installs it as step 10/10, once the engine has answered a real
generation, and prints its URL as the last thing it says:

```bash
curl -fsSL https://get.alzeo.ai | bash
# ... ends with:  ▶ OPEN THE COCKPIT:  http://<address>:30090
#                 on this box's own screen: http://localhost:30090
# the login is the API key from ~/.config/qwen38/api-key
```

On a first install it binds the box's **tailnet address** when there is one, so the page opens
from a laptop or a phone over a private network, and `127.0.0.1` otherwise. `http://localhost:30090`
opens it on the box's own screen, and through an SSH tunnel, whatever it binds. A re-run never changes
that. The login is the same API key over plain HTTP, so this belongs on a tailnet or a LAN you
trust and never on the open internet.

![The Lanes view: the lane that serves edged in green with its Stop button, and each lane with its maker's mark, every version it can load in one row of buttons with the chosen one lit, its Load button, its facts and its last five boots](docs/img/cockpit-lanes.png)

*Lanes: every version of each lane in sight, what its boots took on this box and the KV pool each one won, and one button that loads it: switch, stop, start, each step asking first and showing its command.*

Every panel answers one question about this box, and the view it sits in is the
question you had when you opened the page.

| View | What it answers | What you can do there |
|---|---|---|
| **Now** | Is the box serving, and on what? The pool of unified memory and what holds it, the sixteen lanes with each one's engine and its version, activity (how far a long prompt has got), the last events | Load a lane from the rack; the Engine actions button at the top, on every view, runs a smoke generation, flushes the prefix cache, aborts every generation, writes a diagnostics bundle and fits opencode's limits |
| **Agent** | opencode's own web interface, framed behind this login | Run a session on the box from a laptop or a phone, no terminal |
| **Lanes** | Which lanes exist, which one serves, each one's versions by their official names and its engine with its version, what the probes and containers say, the engine's facts and the proxy | Act on any lane this repo installed: Load runs the switch-stop-start journey in one path |
| **Traffic** | What the engine and the proxy each did with the same traffic: live feed, abandoned-request guard, pool and decode, and the last 5 minutes from the engine's own counters (prompt tokens from the cache, decode speed, first token, tokens per second) | Read a dead decode from both sides of the wire |
| **Machine** | Unified memory, the GB10, the CPU, and whether the safety belts are holding | Watch the memory edge this hardware actually has; cap the GPU clock (none by default, 2,400, 2,200 or 2,000 MHz), each cap with what it cost and gave on the reference box |
| **Library** | Every target as data: recipes and the engine each runs, drift against what is running, what each disk holds, registry of what is on disk, upstream watch, full inventory (`./uninstall.sh --list`) | Download a target's checkpoint; free a disk one item at a time: delete a model, an engine image, a lane's runtime, a flash lane's table or the diffusion caches and keep the rest, each after its plan (what it frees, what brings it back) and refused while something uses it. `./uninstall.sh` is for the whole stack |
| **Decide** | The typed-decisions endpoint, from a browser: is it served, and what does it answer? | Ask the lane with prefilled examples, copy the matching curl, read the probabilities |
| **Image** | Qwen-Image 2.1 or MiniMax-H3-Image, the image lane that serves: generation, editing with up to ten references, native RGBA (Qwen-Image 2.1), up to 16.9 megapixels (MiniMax-H3-Image) | Generate and edit at the model's defaults (**Reset**), start from the sample prompts, follow each stage of a request, copy the matching curl |
| **Video** | MiniMax-H3, when it is the serving lane: text to video with joint video-and-audio, first/last-frame conditioning | Generate at the cookbook's defaults (**Reset**), follow the request to completed, play and download the MP4, copy the matching curl |
| **Transcription** | NVIDIA Nemotron Transcribe, when it is the serving lane: speech to text from a file or the microphone, through the cockpit's relay with the box's key | Drop or record a wav, mp3 or flac (the formats the lane reads), pick the language or let it detect, copy the transcript or download the `.txt`, copy the matching curl |
| **OCR** | OvisOCR3, the lane that reads documents beside the lane that serves: PDFs, scans and photos, page by page, through the cockpit's relay | Drop, paste or photograph documents, pick what to read (text, tables and formulas, Markdown, text alone, formulas, fields by name), see each page beside what was read on it, copy or download it as `.md`, `.json` or `.csv`, save it for the agent |
| **Logs** | Live logs, the last 40 events, recent jobs | Tail or follow a service's log, read what each recent job printed |
| **Settings** | The repo itself, opencode integration, whether a newer release is out, a link to the release notes, the cockpit's own settings | Fit opencode's limits to the engine that serves; copy the command that updates the stack, which runs in a terminal because the installer needs an interactive sudo |

The other screenshots, what each panel does that a terminal does not, how it behaves on a
phone, and the Agent view that runs opencode in the browser behind this same login:
**[docs/cockpit.md](docs/cockpit.md)**.

## Credits

All the heavy lifting belongs to the [SGLang](https://github.com/sgl-project/sglang) team (day-0 Qwen3.8 support, the DSPARK and DFLASH implementations, the `lmsysorg/sglang:qwen38-27b` image), [z-lab / Inco AI](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) for the DFlash2 drafter, [maurienne-ai](https://huggingface.co/maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal) for its calibrated NVFP4 build of that draft (what the 27B lane serves since v1.9), [MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark) for the quantized-lm_head fix that makes DFlash2 safe on GB10, [r0b0tlab](https://github.com/r0b0tlab/qwen38-27b-nvfp4-sm121-sglang) for the draft-block sweep, [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 + DSpark checkpoints, [DeepSeek](https://arxiv.org/abs/2607.05147) for the DSpark method, [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B) for the model, [Unsloth](https://unsloth.ai/docs/models/qwen3.8) for their guides, [vLLM](https://github.com/vllm-project/vllm) for the engine of the Kolibri, Nemotron, Qwen3.8 Flash-Next FP4-Local and Ornith lanes, [eugr](https://hub.docker.com/r/eugr/spark-vllm-b12x) for the b12x vLLM image the last two serve, Aleph Alpha for [Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1) and [its serving plugin](https://github.com/Aleph-Alpha/aleph-alpha-inference), [Quantinine](https://huggingface.co/Quantinine/Kolibri-1-NVFP4A16-FP8) for its NVFP4 build, NVIDIA for Nemotron 3.5 Bolt and Super VL, their LiLiCorr drafters, b12x and the Flash-Next NVFP4 export, Ornith AI for [Ornith 1.5 122B](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4), MiniMax for MiniMax-H3 and larryvrh for its Turbo LoRA, Qwen for Qwen-Image 2.1 and Qwen3-ASR, the Kokoro-82M authors, opencode, and huihui-ai, edp1096 and dealignai for the abliterated exports. This repo just packages a validated, hardened configuration of their work for GB10 machines. The SGLang cookbook's DGX Spark cell was marked "not yet validated" at the time; consider this an independent field validation (2026-08-15). On 2026-08-21 the cookbook made DFlash2 the official recipe for this model (same algorithm, same draft block 8; its `incoai/Qwen3.8-27B-DFlash2` draft path is byte-identical to the z-lab checkpoint this repo served until v1.9), with the DGX Spark cell marked "Final Verification In Progress": this repo's validation data is submitted upstream in [sgl-project/sglang#35860](https://github.com/sgl-project/sglang/issues/35860).

## License

MIT, see [LICENSE](LICENSE). Performance numbers are point-in-time measurements on one machine; your acceptance lengths (and therefore tok/s) vary with workload and language, see [BENCHMARKS.md](BENCHMARKS.md).
