# The licenses of everything Alzeo installs

Every model, drafter, adapter, engine image and third-party package this repo installs or offers,
with the license read at the source: the Hugging Face Hub API's `cardData.license` field, then the
LICENSE file or the model card at the exact pinned revision, then the engine's or the package's
own repository. Everything on this page was read on 2026-11-19 and again on 2026-12-01, the rows of a lane added since on the
day it was added (the OCR lane's on 2026-12-02, the Qwen4 35B-A3B lane's on 2026-12-04); each row names the repository and
the revision the installers pin, so a moved pin is a row to re-read. What could not be read at the
source is marked **not verified**, never guessed.

Alzeo itself is [MIT](../LICENSE). Nothing here is legal advice: it is the license inventory a
business needs before it checks the rest with its own counsel.

## Text lanes: the Qwen3.8 27B family

| Lane | Model, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| 27b | Qwen3.8 27B NVFP4, [RadixArk/Qwen3.8-27B-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4) @ `52d1adc5` | Apache 2.0 | Yes, no condition |
| 27b | Qwen3.8 27B FP8, [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) @ `017b9c7a` | Apache 2.0 | Yes, no condition |
| 27b | Huihui abliterated FP8, [edp1096/Huihui-Qwen3.8-27B-abliterated-FP8](https://huggingface.co/edp1096/Huihui-Qwen3.8-27B-abliterated-FP8) @ `603028a1` | Apache 2.0 | Yes, no condition |
| 27b | Huihui abliterated NVFP4, [edp1096/Huihui-RadixArk-Qwen3.8-27B-abliterated-NVFP4](https://huggingface.co/edp1096/Huihui-RadixArk-Qwen3.8-27B-abliterated-NVFP4) @ `21565d38` | **not verified**: the card states no license and the repository carries no LICENSE file; the base model it abliterated, huihui-ai/Huihui-Qwen3.8-27B-abliterated, is Apache 2.0 | Not verified |
| 27b | Arete 27B NVFP4, [atakans/Arete-27B-NVFP4](https://huggingface.co/atakans/Arete-27B-NVFP4) @ `50235efb` | Apache 2.0 (its base, NousResearch/Arete-27B, is Apache 2.0 too) | Yes, no condition |
| 27b | DaisyRose 27B NVFP4, [RadixArk/DaisyRose-27B-NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4) @ `c4d85c5d` | Apache 2.0 | Yes, no condition |

## Text lanes: the Qwen3.8 Flash-Next family

The Flash-Next tree is not Apache 2.0: Qwen releases it under the Qwen Community License 1.0, and
every quantization below carries those terms or defers to them.

| Lane | Model, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| flash | Flash-Next NVFP4, [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) @ `7b719225` | Qwen Community License 1.0 (the card defers to [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)) | Yes, under conditions (below) |
| flash | Flash-Next NVFP4, NVIDIA's export, [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) @ `fc694b54` | NVIDIA Open Model License (2025-10-24); the card adds that the base model is governed by the Qwen Community License 1.0 | Yes; the NVIDIA grant ends if you bypass a model guardrail or sue over it, and the Qwen conditions apply to the base |
| flash | Flash-Next abliterated, [dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4](https://huggingface.co/dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4) @ `be794b99` | Qwen Community License 1.0 (the card's `license_name`, with its LICENSE file) | Yes, under conditions (below) |
| flash-local | Flash-Next FP4-Local, [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) @ `b9ce18a6` | NVIDIA Open Model Agreement (2026-04-02); the card adds that the base model is governed by the Qwen Community License 1.0 | Yes; the NVIDIA grant is permissive (commercial use, derivative works, no claim on outputs), and the Qwen conditions apply to the base |
| flash-unsloth | Flash-Next GGUF, Unsloth's build, [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) @ `d9620119` | Qwen Community License 1.0 (the card's `license_name`; the text lives in Qwen's repository) | Yes, under conditions (below) |
| flash-unsloth | Flash-Next GGUF draft, [ggml-org/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF) @ `b9ad2d24` | **not verified**: the card states `license: other` with no name and no LICENSE file; the base model is under the Qwen Community License 1.0 | Not verified |

The Qwen Community License 1.0 conditions, read in
[Qwen's LICENSE](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) on 2026-12-01:

- a commercial product or service with more than 100,000,000 monthly active users or more than
  US$ 20,000,000 monthly revenue must display the model name prominently on its user interface;
- a Model as a Service or AI Work Assistant business needs a separate license from Qwen before
  any commercial use (internal use that serves no third party is exempt);
- the notice and this license text travel with every copy or substantial portion.

## Text lanes: the other families

| Lane | Model, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| kolibri | Kolibri-1 FP8, [Aleph-Alpha/Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1) @ `258cae8f` | Apache 2.0 | Yes, no condition |
| kolibri | Kolibri-1 NVFP4A16-FP8, [Quantinine/Kolibri-1-NVFP4A16-FP8](https://huggingface.co/Quantinine/Kolibri-1-NVFP4A16-FP8) @ `4a840645` | Apache 2.0 | Yes, no condition |
| nemotron | Nemotron 3.5 Bolt 74B-A9B 24GB, [nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) @ `c6cc2e8f` | OpenMDW 1.1 | Yes, no condition on use or outputs; keep the agreement and the notices when you distribute |
| nemotron-super | Nemotron 3.5 Super VL 120B-A12B NVFP4, [nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4) @ `8a115b9d` | OpenMDW 1.1 | Yes, same terms |
| ornith-122b | Ornith 1.5 122B NVFP4, [ornith-ai/Ornith-1.5-122B-NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4) @ `f049036f` | MIT | Yes, no condition |
| lfm25 | LFM2.5 24B-A2B FP8, [LiquidAI/LFM2.5-24B-A2B-FP8](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8) @ `f54bf395` | LFM Open License v1.0 | Yes, under condition (below) |
| lfm3 | LFM3 1.7B NVFP4, [LiquidAI/LFM3-1.7B-NVFP4](https://huggingface.co/LiquidAI/LFM3-1.7B-NVFP4) @ `cfe4b5ea` | LFM Open License v1.0 | Yes, under condition (below) |
| inkling | Inkling 2 Mini with its DSpark draft head, [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) @ `b85c3cfa` | Apache 2.0 (the card's `license`; the repository holds no LICENSE file), and the card names Thinking Machines' [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) | Yes, within that policy |
| qwen4-35b | Qwen4 35B-A3B NVFP4, Qwen's tokenizer beside it, [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) @ `7d83fac3` | Apache 2.0 (the card's `license` and its License section; the repository holds no LICENSE file, and the model it is quantized from, [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), holds the Apache License 2.0 itself) | Yes, no condition |
| qwen4-35b | Its DFlash2 draft, [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @ `cb9d9b21` | **not verified**: the card states no license and the repository carries no LICENSE file; the model it drafts for, Qwen/Qwen4-35B-A3B, is Apache 2.0 | Not verified |

The LFM Open License v1.0 condition, read in Liquid AI's LICENSE on 2026-12-01: commercial use is
licensed only below the Threshold, which the license defines as annual revenue of
US$ 10,000,000 or more; at or above it, commercial use is not licensed and needs a separate
agreement with Liquid AI. A qualified non-profit's research use is exempt from the Threshold.

## Drafters and adapters

| Lane | What, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| 27b | DSpark drafter, [RadixArk/Qwen3.8-27B-DSpark](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark) @ `85ef153b` | **not verified**: the card states `license: other` with no name and the repository carries no LICENSE file; the base model, Qwen/Qwen3.8-27B, is Apache 2.0 | Not verified |
| 27b | DFlash2 drafter, NVFP4 RTNcal, [maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal](https://huggingface.co/maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal) @ `bd7a9342` | Apache 2.0 (its base, incoai/Qwen3.8-27B-DFlash2, is Apache 2.0 too) | Yes, no condition |
| 27b | DFlash2 drafter in BF16, the one an operator rolls back to (`DRAFT2_REPO`, install.sh's help), [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) @ `50307d4c` | Apache 2.0 (the card's `license`, read on 2026-12-02) | Yes, no condition |
| nemotron | Bolt's LiLiCorr drafter, [nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr) @ `4c6a5613` | OpenMDW 1.1 | Yes, same terms as Bolt |
| nemotron-super | Super VL's LiLiCorr drafter, [nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr) @ `7c7221ae` | OpenMDW 1.1 | Yes, same terms as Super VL |
| lfm25 | LFM2.5 DSpark drafter, [LiquidAI/LFM2.5-24B-A2B-DSpark](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-DSpark) @ `e052e5b1` | LFM Open License v1.0 | Yes, under the same Threshold as LFM2.5 |
| video | MiniMax-H3 Turbo LoRA, [larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) @ `43a74557` | Apache 2.0 for the adapter itself; the model it adapts stays under MiniMax's terms (below) | The adapter: yes; the use: MiniMax's conditions govern |

## Image lanes

| Lane | Model, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| image | Qwen-Image 2.1, [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) @ `790c9263` | Qwen RESEARCH LICENSE AGREEMENT (2026-09-20) | **No**: research and evaluation only; any commercial use needs a separate license from Qwen (model-business@notice.qwencloud.com) |
| image | Qwen-Image 2.1 Turbo, [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) @ `d65dbc9a` | Qwen RESEARCH LICENSE AGREEMENT | **No**: same terms |
| image-h3 | MiniMax-H3-Image, [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) @ `5f904730` | MiniMax-H3-Image Community License Agreement (2026-11-10) | Yes, under conditions (below) |

The MiniMax-H3-Image conditions, read in its LICENSE on 2026-12-01:

- the license covers the world **except the European Union, the United Kingdom, the Republic of
  Korea and the United States of America**: use in those territories needs a separate license
  from MiniMax;
- a separate, prior written authorization from MiniMax is needed if the annualized revenue of the
  licensee or its affiliates exceeds US$ 1,000,000, or if it provides Hosted Services to any third
  party;
- attribution ("MiniMax-H3" on the user interface of a commercial product), the Acceptable Use
  Policy, no use of the outputs to improve another AI model, and downstream users bound to terms
  at least as protective.

## Video lane

| Lane | Model, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| video | MiniMax-H3, [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) @ `42ed227e` | MiniMax H3 Community License Agreement (2026-08-02) | Yes, under conditions (below) |

The MiniMax H3 conditions, read in its LICENSE on 2026-12-01:

- the license covers the world **except the European Union, the United Kingdom, the Republic of
  Korea and the United States of America**: use in those territories needs a separate license
  from MiniMax;
- a separate, prior written authorization from MiniMax is needed if commercial products and
  services generate more than US$ 20,000,000 in yearly revenue;
- "MiniMax H3" displayed on the user interface of a commercial product, the Acceptable Use
  Policy, no use of the outputs to improve another AI model, and downstream users bound to terms
  at least as protective.

## Speech lane

| Lane | Model, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| speech | Qwen3-ASR 0.6B GGUF, [ggml-org/Qwen3-ASR-0.6B-GGUF](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF) @ `928ab958` | The card states no license at the pinned revision and Apache 2.0 since (read on 2026-12-01); the base model, Qwen/Qwen3-ASR-0.6B, is Apache 2.0 | Yes, by the card since |
| speech | Qwen3-ASR 1.7B GGUF, [ggml-org/Qwen3-ASR-1.7B-GGUF](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF) @ `36a67868` | As above; the base model, Qwen/Qwen3-ASR-1.7B, is Apache 2.0 | Yes, by the card since |
| speech | Kokoro v1.0 ONNX voice, [thewh1teagle/kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) release `model-files-v1.0` | The Kokoro weights are Apache 2.0 ([hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)); the kokoro-onnx code is MIT | Yes, no condition |

## Transcription lane

| Lane | Model, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| transcribe | Nemotron 3.5 Transcribe 30B-A4B GGUF, [mradermacher/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF](https://huggingface.co/mradermacher/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF) @ `76a736c1` | OpenMDW 1.1 (the card's `license_name`; the base, nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B, is OpenMDW 1.1 too) | Yes, no condition on use or outputs; keep the agreement and the notices when you distribute |

## Embeddings lanes

| Lane | Model, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| embeddings | pplx-embed v1 0.6B, [perplexity-ai/pplx-embed-v1-0.6b](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b) @ `2c4d510d` | MIT (the card's `license`; the repository holds no LICENSE file) | Yes, no condition |
| clipstral | Mistral Multimodal Embed 1B, [mistralai/Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) @ `4d0e9366` | Apache 2.0 (its LICENSE file) | Yes, no condition |

## OCR lane

| Lane | Model, repository and pinned revision | License | Commercial use |
|---|---|---|---|
| ocr | OvisOCR3, [ATH-MaaS/OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) @ `5b252386` | Apache 2.0 (the card's `license` and its LICENSE file) | Yes, no condition |

## Engines and their images

| Engine, image and pinned digest | License | Commercial use |
|---|---|---|
| SGLang, [lmsysorg/sglang](https://hub.docker.com/r/lmsysorg/sglang) @ `sha256:02dea62...` (= v1.0.0), the 27B, LFM2.5 and two embeddings lanes (their torch) | Apache 2.0 ([sgl-project/sglang](https://github.com/sgl-project/sglang)) | Yes, no condition |
| SGLang, [lmsysorg/sglang](https://hub.docker.com/r/lmsysorg/sglang) @ `sha256:3e79541...` (= nightly-cu134-20261011-53295c6), the Flash-Next lane | Apache 2.0 | Yes, no condition |
| SGLang, [lmsysorg/sglang](https://hub.docker.com/r/lmsysorg/sglang) @ `sha256:bc811ac7...` (= `inkling-2-mini`, nightly 03fde9cc), the Inkling lane | Apache 2.0 | Yes, no condition |
| SGLang, [lmsysorg/sglang](https://hub.docker.com/r/lmsysorg/sglang) @ `sha256:ee7b5f2e...` (= `qwen4-arm64`, 0.5.24.dev1+gcd1dc28), the Qwen4 35B-A3B lane | Apache 2.0 | Yes, no condition |
| SGLang, [lmsysorg/sglang](https://hub.docker.com/r/lmsysorg/sglang) @ `sha256:02dea624...` (= v1.0.0), the OCR lane (its engine, and the Python and Pillow of its drawing containers) | Apache 2.0; Pillow: MIT-CMU (HPND) | Yes, no condition |
| SGLang Diffusion wheel 0.5.21 and main @ `e00930c5`, the image and video lanes; wheel 0.5.23 and main @ `49f1a44e`, the image-h3 lane | Apache 2.0 | Yes, no condition |
| vLLM, [vllm/vllm-openai](https://hub.docker.com/r/vllm/vllm-openai) @ `sha256:18372a72...` (= v0.29.0), the Kolibri lane | Apache 2.0 ([vllm-project/vllm](https://github.com/vllm-project/vllm)) | Yes, no condition |
| vLLM, [vllm/vllm-openai](https://hub.docker.com/r/vllm/vllm-openai) @ `sha256:1ee85ca8...` (= nightly-77154ca6), the Nemotron lanes | Apache 2.0 | Yes, no condition |
| vLLM, [vllm/vllm-openai](https://hub.docker.com/r/vllm/vllm-openai) @ `sha256:19cfbac0...` (= nightly 60bd6dd), the LFM3 lane | Apache 2.0 | Yes, no condition |
| vLLM b12x build, [eugr/spark-vllm-b12x](https://hub.docker.com/r/eugr/spark-vllm-b12x) @ `sha256:03a95654...`, the Flash-Next FP4-Local and Ornith lanes | The Docker Hub repository states no license; what builds it, [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker), is MIT, and what it packages, vLLM and the b12x wheel, is Apache 2.0 | Its sources and contents: yes; the image itself states nothing |
| llama.cpp, [ghcr.io/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) @ `sha256:a5600a59...`, the Flash-Next Unsloth GGUF and Transcribe lanes | MIT ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)) | Yes, no condition |
| llama.cpp source @ `6c59c40`, built on the CPU by the speech lane | MIT | Yes, no condition |

## Third-party software

| What, version and source | License | Commercial use |
|---|---|---|
| aleph-alpha-inference 1.0.0 (the Kolibri lane's vLLM plugin, from PyPI) | Apache 2.0 (PyPI metadata) | Yes, no condition |
| b12x 1.5.1 (NVIDIA's kernels, from PyPI) | Apache 2.0 (PyPI metadata) | Yes, no condition |
| opencode 2.4.3 (the Agent view's client), and 1.19.6 where a box asks for OpenCode 1 (`--opencode 1`) | MIT ([anomalyco/opencode](https://github.com/anomalyco/opencode), formerly sst/opencode) | Yes, no condition |
| FlashInfer 0.7.2, its cubin and JIT-cache wheels (the MiniMax-H3-Image lane's runtime, from its GitHub release) | Apache 2.0 ([flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)) | Yes, no condition |
| blake3 1.0.11 (the MiniMax-H3-Image lane's runtime) | CC0 1.0 or Apache 2.0 (PyPI metadata) | Yes, no condition |
| pypdfium2 5.15.2, its wheel for aarch64 (the OCR lane's PDF reader, from PyPI), and the PDFium it ships (build 159.0.8149) | pypdfium2: Apache 2.0 or BSD 3-Clause; PDFium: BSD 3-Clause; the libraries PDFium is built with (FreeType, HarfBuzz, ICU, libjpeg-turbo, OpenJPEG, libpng, libtiff, Little CMS, zlib, Abseil and others) under their own permissive licenses, each file in the wheel's `dist-info/licenses` | Yes, no condition |
| kokoro-onnx 0.6.1 (the speech lane's voice runtime) | MIT ([thewh1teagle/kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx)) | Yes, no condition |
| onnxruntime 1.30.0 | MIT (PyPI metadata) | Yes, no condition |
| numpy 2.5.3 | BSD-3-Clause and permissive parts (PyPI metadata) | Yes, no condition |
| phonemizer 3.4.0 (the speech lane's phonemizer) | GPL v3 or later (PyPI metadata) | Yes to run it in place; the GPL's obligations start when you distribute software that includes it |
| espeakng-loader 0.2.4 (ships the eSpeak NG library) | **not verified**: no license statement found in its PyPI metadata; the eSpeak NG library it ships is GPL v3 | Not verified for the wrapper; the library: GPL v3 |
| The speech lane's other packages, each at its pin of speech-requirements.txt: attrs 26.1.0, dlinfo 2.0.0; cloudpickle 3.1.2, joblib 1.6.0, protobuf 7.36.2; flatbuffers 25.12.19; packaging 26.3; typing_extensions 4.16.0 | MIT; BSD 3-Clause; Apache 2.0; Apache 2.0 or BSD 2-Clause; PSF 2.0 (each package's PyPI metadata, read on 2026-12-02) | Yes, no condition |

## What a business should check

Before it serves any of this to customers, a business should check, with its own counsel, the
terms this page names and the ones it cannot:

- **The non-commercial and territory-bound lanes are the two hard stops.** Qwen-Image 2.1 and its
  Turbo are research-only: no commercial use without a separate license from Qwen. MiniMax-H3
  and MiniMax-H3-Image exclude the European Union, the United Kingdom, South Korea and the
  United States, and MiniMax-H3-Image needs a written authorization from MiniMax as soon as the
  annualized revenue passes US$ 1,000,000 or a hosted service serves any third party. A business
  in the European Union is inside the excluded territory of both.
- **The revenue thresholds move with the customer, not the software.** The Qwen Community License
  1.0 (every Flash-Next lane) asks for the model name on the interface past 100 million monthly
  active users or US$ 20 million monthly revenue, and a separate Qwen license for a Model as a
  Service or AI Work Assistant business. The LFM Open License v1.0 (the LFM lanes) stops at
  US$ 10 million annual revenue. A deployment that is fine for one customer can cross a
  threshold as the customer grows.
- **The not verified rows are open questions, not clearances.** The Huihui NVFP4 and DSpark
  repositories, ggml-org's Flash-Next GGUF and the eugr image state no license of their own;
  their bases are Apache 2.0 or Qwen Community License 1.0, but nothing at the source says the
  derivative carries the same terms. Ask the publisher, or read the repository again the day the
  card grows a license field.
- **Attribution and notices travel with redistribution.** Apache 2.0, MIT, OpenMDW 1.1 and the
  Qwen and MiniMax community licenses all ask for notices, license copies or interface
  attribution when the model or a product around it is distributed or served.
- **The GPL pieces stay inside the box.** phonemizer and the eSpeak NG library, in the speech
  lane, are GPL v3: running them on your own server imposes nothing on your outputs, but shipping
  the speech lane's runtime inside a product you distribute would trigger the GPL's source
  obligations.
- **The pins are the scope.** Every row was read at the exact revision the installers pin; a
  moved pin can move the license with it, so this page should be re-read whenever a pin changes.
