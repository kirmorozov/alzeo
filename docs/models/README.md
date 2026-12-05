# Which model to run on your DGX Spark

One page per model Alzeo serves, each with the one command that loads it, the numbers measured on
the reference box, an ASUS Ascent GX10 (128 GB), and where their method lives. The numbers come
from [BENCHMARKS.md](../../BENCHMARKS.md) and the lane pages it links, nothing here is estimated.

| Model, as the cockpit names it | Engine | Page | One command | Headline |
|---|---|---|---|---|
| Qwen3.8 27B NVFP4 · RadixArk, with its DFlash2 draft | SGLang 1.0.0 | [qwen38-27b.md](qwen38-27b.md) | `./switch-model.sh stock` | 120.2 tok/s in all at 4 and 155.6 at 8 on 1K-token prompts (2026-12-02), 1M window |
| Qwen3.8 Flash-Next NVFP4 · RadixArk (176B) | SGLang nightly 53295c6 | [qwen38-flash-next.md](qwen38-flash-next.md) | `./switch-model.sh flash` | 47.9 tok/s on code, on one box |
| Qwen3.8 Flash-Next FP4-Local · NVIDIA | vLLM b12x build 8244d1c | [qwen38-flash-next-fp4-local.md](qwen38-flash-next-fp4-local.md) | `./switch-model.sh flash-local` | 55.4 tok/s at `xhigh`, twice the flash lane's KV cache |
| Nemotron 3.5 Bolt 24GB · NVIDIA | vLLM nightly 77154ca6 + b12x 1.5.1 | [nemotron-35-bolt.md](nemotron-35-bolt.md) | `./switch-model.sh nemotron` | 140 tok/s on code alone, the default of a 64 GB box |
| Nemotron 3.5 Super VL NVFP4 · NVIDIA | vLLM nightly 77154ca6 + b12x 1.5.1 | [nemotron-35-super-vl.md](nemotron-35-super-vl.md) | `./switch-model.sh nemotron-super` | 69.5 tok/s on code alone, a 1M window with images and video |
| Kolibri-1 FP8 · Aleph Alpha (German) | vLLM 0.29.0 + Aleph Alpha plugin 1.0.0 | [kolibri-1.md](kolibri-1.md) | `./switch-model.sh kolibri` | 48 tok/s alone, German-first |
| Ornith 1.5 122B NVFP4 · Ornith AI | vLLM b12x build 8244d1c | [ornith-122b.md](ornith-122b.md) | `./switch-model.sh ornith-122b` | 42.4 tok/s, vision, a 1M window |
| Qwen3.8 Flash-Next UD-IQ3_XXS GGUF · Unsloth | llama.cpp b12316 | [qwen38-flash-next-unsloth-gguf.md](qwen38-flash-next-unsloth-gguf.md) | `./switch-model.sh flash-unsloth-iq3` | the lane's default: 69.4 tok/s on code alone against 55.6 for UD-Q4_K_XL, GSM8K 98.8 %, four requests at once |
| Qwen3.8 Flash-Next UD-Q4_K_XL GGUF · Unsloth | llama.cpp b12316 | [qwen38-flash-next-unsloth-gguf.md](qwen38-flash-next-unsloth-gguf.md) | `./switch-model.sh flash-unsloth` | 51.8 tok/s on code and 123.7 on a rewrite of code at the card's sampling |
| LFM2.5 24B-A2B FP8 · Liquid AI, with its DSpark draft | SGLang 1.0.0 | [lfm25.md](lfm25.md) | `./switch-model.sh lfm25` | GSM8K 0.912 and 362 tok/s in all at 8 requests, in one trial |
| LFM3 1.7B NVFP4 · Liquid AI | vLLM nightly 60bd6dd | [lfm3.md](lfm3.md) | `./switch-model.sh lfm3` | 87.7 tok/s alone, 3,912 in all at 128 requests, GSM8K 0.896, before its memory share |
| Inkling 2 Mini · Thinking Machines, with its DSpark draft head | SGLang nightly 03fde9cc | [inkling.md](inkling.md) | `./switch-model.sh inkling` | its 1M window held whole (1,197,056 tokens of KV cache), images in; 64.7 tok/s, GSM8K 0.980 and HumanEval 0.976 at the recipe's share |
| Qwen4 35B-A3B NVFP4 · RadixArk, with its DFlash2 draft | SGLang 0.5.24.dev1 (its `qwen4` image) | [qwen4-35b.md](qwen4-35b.md) | `./switch-model.sh qwen4-35b` | 61.1 tok/s on one stream and 85 to 127 on `bench.sh`'s greedy probes under a 2,000 MHz clock cap, its 1M window held whole with 41 requests at a time, images |
| Qwen-Image 2.1 · Qwen | SGLang Diffusion 0.5.21 | [qwen-image-21.md](qwen-image-21.md) | `./switch-model.sh image` | 1024x1024 in 7.5 s with its Turbo |
| MiniMax-H3 · MiniMax, video with sound | SGLang Diffusion 0.5.21 | [minimax-h3.md](minimax-h3.md) | `./switch-model.sh video` | 4 s of 480P in about 127 s with its Turbo |
| MiniMax-H3-Image · MiniMax | SGLang Diffusion main 49f1a44 | [minimax-h3-image.md](minimax-h3-image.md) | `./switch-model.sh image-h3` | 2048x2048 in 15.6 s, 4736x3552 in 81 s |
| NVIDIA Nemotron Transcribe 30B-A4B · NVIDIA, speech to text | llama.cpp b12316 | [nemotron-transcribe.md](nemotron-transcribe.md) | `./switch-model.sh transcribe` | French WER 2.76 % against the speech lane's 5.6 %, ready in 15 s |
| Mistral Multimodal Embed 1B · Mistral AI, embeddings of texts and images | this repo's server, torch 2.14.1 (CPU) | [mistral-multimodal-embed-1b.md](mistral-multimodal-embed-1b.md) | `./install.sh --with-clipstral` | texts and images in one space of 1024 dimensions: 1.2 photos/s and 1,024 tokens/s on the CPU, beside every lane |
| OvisOCR3 · ATH-MaaS, documents read | SGLang 1.0.0 | [ovisocr3.md](ovisocr3.md) | `./install.sh --with-ocr` | 0.22 pages a second eight at a time beside the 27B under a load of agents, 1.10 alone at 32 pages at a time |
| pplx-embed v1 0.6B · Perplexity, embeddings | this repo's server, torch 2.14.1 (CPU) | [pplx-embed-v1-0.6b.md](pplx-embed-v1-0.6b.md) | `./install.sh --with-embeddings` | 1024 dimensions, 736 to 741 tokens/s on the CPU, beside every lane |

Each engine is the version the lane's pinned image reads on the reference box (the cockpit says the same, and the
version its engine reports for the lane that serves).

Speech (Qwen3-ASR, Kokoro) is installed with the rest, stopped, and runs on the CPU, see
[docs/speech-lane.md](../speech-lane.md). The Nemotron Transcribe lane's page, its port and its
measures: [docs/transcribe-lane.md](../transcribe-lane.md). The embeddings lanes', on the CPU beside
every lane: [docs/embed-lane.md](../embed-lane.md) and [docs/clipstral-lane.md](../clipstral-lane.md). The OvisOCR3 lane's,
on the GPU beside every lane with a share of its own: [docs/ocr-lane.md](../ocr-lane.md). The lanes share one pool of unified memory and take turns
in it, and the [cockpit](../cockpit.md) loads one with a button.

The license of every model on this page, read at the source at the pinned revision, and what a
business should check before it serves one: [docs/licenses.md](../licenses.md).
