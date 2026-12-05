#!/usr/bin/env python3
"""The lanes of this box, one entry each, with what every script, unit and page writes about them by hand.

Adding a lane touched some 76 files (Ornith 1.5 122B, in the six commits of its own, counted on 2026-11-10),
and the lists written by hand drifted apart: the offline suite's guard never learnt the video and speech lanes'
ports, and install.sh named three lanes by short names beside the official ones its lane_title gives.
This is the one place that says what each lane is. Nothing reads it at run time yet (step 1 of the lane
factory, 2026-11-10): tests/test_lane_registry.py holds the lists and tables written by hand to it, so a
lane added, renamed or moved in one of them and not in the others fails there, with the file and the line.

Each value is read where the repo declares it, named beside it. A field is here because that test reads
it. Standard library only, and nothing happens at import.
"""

# The port every text lane's engine listens on, one at a time, behind the proxy: install.sh's PORT and
# vllm-lane.sh's vlane_engine_env, both 30000 by default; each text lane's unit says --port __PORT__.
TEXT_PORT = 30000

# By the names install.sh gives the lanes (its --with-<lane> flags, lane_title, boxmem.LANES), in
# boxmem.LANES' order.
#   unit       the systemd unit its installer writes (UNIT= in install-<lane>.sh; install.sh's
#              UNIT_NAME for the two lanes it installs itself)
#   installer  the script that installs it
#   flags      whether install.sh installs it as a lane prepared at its first Load, --with-<lane> and
#              --no-<lane> (the lanes of the GPU, and the two embed lanes on the CPU; the speech lane has the two
#              flags since v1.58.0 and none of that machinery: install.sh's speech_step hands it whole to
#              install-speech.sh, so it stays False here)
#   kind       what it serves: text, image, video, speech, transcribe (speech heard on the GPU, on a port of
#              its own, by no chat client: install-transcribe.sh), embed (an embedding service on the CPU,
#              beside any lane, like the speech lane: install-embeddings.sh, install-clipstral.sh) or ocr (documents
#              read on the GPU beside any lane, with a share of the memory of its own: install-ocr.sh)
#   engine     sglang (lmsysorg/sglang images: install.sh's two lanes, install-lfm25.sh's on the 27B's image,
#              and install-inkling.sh's on its own), vllm (the installers that source vllm-lane.sh),
#              llamacpp (llama.cpp's own llama-server image, the installers that source
#              llamacpp-lane.sh), diffusion (SGLang Diffusion's wheel in the lane's own venv), own
#              (this repo's speech-server.py, in front of llama.cpp's llama-server and Kokoro),
#              torch (this repo's pplx-server.py and clipstral-server.py, on the PyTorch of the 27B lane's image)
#   b12x       whether its vLLM engine runs NVIDIA's b12x kernels, as its installer says
#   targets    the switch targets of the lane (switch-model.sh, boxmem.TARGETS), in boxmem.TARGETS' order
#   heavy_64   those of its targets a 64 GB DGX Spark does not take although the lane fits it
#   served     its engine's --served-model-name (a text lane's), what clients ask for
#   provider   its opencode provider (a text lane's)
#   ports      where its engine listens: TEXT_PORT for a text lane, else its own ports
#   fits_64    whether a 64 GB DGX Spark holds it (boxmem.FITS_64)
#   title      its official name (decision 1180 of Hasan, 2026-11-07), as base.js's LANE_NAME gives it
LANES = {
    # install.sh: IMAGE lmsysorg/sglang, UNIT_NAME qwen38-sglang.service, MODEL_CHOICE's 27B targets
    "27b": {"unit": "qwen38-sglang.service", "installer": "install.sh", "flags": True, "kind": "text",
            "engine": "sglang", "b12x": False,
            "targets": ("stock", "uncensored", "fp8", "uncensored-fp8", "arete", "daisyrose"), "heavy_64": ("fp8", "uncensored-fp8"),
            "served": "qwen3.8-27b", "provider": "qwen38", "ports": (TEXT_PORT,), "fits_64": True,
            "title": "Qwen3.8 27B"},
    # install.sh: FLASH_IMAGE lmsysorg/sglang, the launcher qwen38-flash-launch.sh.template serves it
    "flash": {"unit": "qwen38-flash.service", "installer": "install.sh", "flags": True, "kind": "text",
              "engine": "sglang", "b12x": False,
              "targets": ("flash", "flash-nvda", "flash-uncensored"), "heavy_64": (),
              "served": "qwen3.8-flash-next", "provider": "flashnext", "ports": (TEXT_PORT,), "fits_64": False,
              "title": "Qwen3.8 Flash-Next"},
    # install-image.sh: WHEEL sglang[diffusion], PORT 30020 (IMAGE_PORT)
    "image": {"unit": "qwen38-image.service", "installer": "install-image.sh", "flags": True, "kind": "image",
              "engine": "diffusion", "b12x": False,
              "targets": ("image", "image-turbo"), "heavy_64": (),
              "served": None, "provider": None, "ports": (30020,), "fits_64": False,
              "title": "Qwen-Image 2.1"},
    # install-video.sh: WHEEL sglang[diffusion], PORT 30022 (VIDEO_PORT)
    "video": {"unit": "qwen38-video.service", "installer": "install-video.sh", "flags": True, "kind": "video",
              "engine": "diffusion", "b12x": False,
              "targets": ("video",), "heavy_64": (),
              "served": None, "provider": None, "ports": (30022,), "fits_64": False,
              "title": "MiniMax-H3"},
    # install-kolibri.sh: vLLM 0.29 with Aleph Alpha's plugin, no b12x; VLANE_SERVED kolibri-1
    "kolibri": {"unit": "qwen38-kolibri.service", "installer": "install-kolibri.sh", "flags": True, "kind": "text",
                "engine": "vllm", "b12x": False,
                "targets": ("kolibri", "kolibri-nvfp4"), "heavy_64": (),
                "served": "kolibri-1", "provider": "kolibri", "ports": (TEXT_PORT,), "fits_64": False,
                "title": "Kolibri-1"},
    # install-nemotron.sh: vLLM nightly with b12x; VLANE_SERVED nemotron-3.5-bolt; no 64 GB guard, Bolt fits
    "nemotron": {"unit": "qwen38-nemotron.service", "installer": "install-nemotron.sh", "flags": True,
                 "kind": "text", "engine": "vllm", "b12x": True,
                 "targets": ("nemotron",), "heavy_64": (),
                 "served": "nemotron-3.5-bolt", "provider": "nemotron", "ports": (TEXT_PORT,), "fits_64": True,
                 "title": "Nemotron 3.5 Bolt"},
    # install-nemotron-super.sh: the Bolt lane's image; VLANE_SERVED nemotron-3.5-super-vl
    "nemotron-super": {"unit": "qwen38-nemotron-super.service", "installer": "install-nemotron-super.sh",
                       "flags": True, "kind": "text", "engine": "vllm", "b12x": True,
                       "targets": ("nemotron-super",), "heavy_64": (),
                       "served": "nemotron-3.5-super-vl", "provider": "nemotron-super", "ports": (TEXT_PORT,),
                       "fits_64": False, "title": "Nemotron 3.5 Super VL"},
    # install-flash-local.sh: the community b12x vLLM image; VLANE_SERVED qwen3.8-flash-next-fp4
    "flash-local": {"unit": "qwen38-flash-local.service", "installer": "install-flash-local.sh", "flags": True,
                    "kind": "text", "engine": "vllm", "b12x": True,
                    "targets": ("flash-local",), "heavy_64": (),
                    "served": "qwen3.8-flash-next-fp4", "provider": "flash-local", "ports": (TEXT_PORT,),
                    "fits_64": False, "title": "Qwen3.8 Flash-Next FP4-Local"},
    # install-ornith-122b.sh: the Flash FP4-Local lane's image; VLANE_SERVED ornith-1.5-122b
    "ornith-122b": {"unit": "qwen38-ornith-122b.service", "installer": "install-ornith-122b.sh", "flags": True,
                    "kind": "text", "engine": "vllm", "b12x": True,
                    "targets": ("ornith-122b",), "heavy_64": (),
                    "served": "ornith-1.5-122b", "provider": "ornith-122b", "ports": (TEXT_PORT,),
                    "fits_64": False, "title": "Ornith 1.5 122B"},
    # install-flash-unsloth.sh: llama.cpp's official image, Unsloth's GGUF of the flash model in two quantizations
    # (UD-Q4_K_XL and UD-IQ3_XXS, v1.49); its unit's --alias is qwen3.8-flash-next-unsloth (llama-server has no
    # --served-model-name)
    "flash-unsloth": {"unit": "qwen38-flash-unsloth.service", "installer": "install-flash-unsloth.sh", "flags": True,
                      "kind": "text", "engine": "llamacpp", "b12x": False,
                      "targets": ("flash-unsloth", "flash-unsloth-iq3"), "heavy_64": (),
                      "served": "qwen3.8-flash-next-unsloth", "provider": "flash-unsloth", "ports": (TEXT_PORT,),
                      "fits_64": False, "title": "Qwen3.8 Flash-Next Unsloth GGUF"},
    # install-image-h3.sh: WHEEL sglang[diffusion] under SGLang main at PIN, PORT 30026 (IMAGE_H3_PORT); MiniMax's
    # image model, beside the Qwen-Image 2.1 lane, its text encoder the video lane's
    "image-h3": {"unit": "qwen38-image-h3.service", "installer": "install-image-h3.sh", "flags": True, "kind": "image",
                 "engine": "diffusion", "b12x": False,
                 "targets": ("image-h3",), "heavy_64": (),
                 "served": None, "provider": None, "ports": (30026,), "fits_64": False,
                 "title": "MiniMax-H3-Image"},
    # install-transcribe.sh: llama.cpp's official image (the Unsloth GGUF lane's), NVIDIA's Nemotron-3.5-Transcribe in
    # mradermacher's GGUF, PORT 30036 (TRANSCRIBE_PORT): /v1/audio/transcriptions and /v1/realtime, no chat, so no served
    # name and no opencode provider; it takes the GPU in turn like every engine lane
    "transcribe": {"unit": "qwen38-transcribe.service", "installer": "install-transcribe.sh", "flags": True,
                   "kind": "transcribe", "engine": "llamacpp", "b12x": False,
                   "targets": ("transcribe",), "heavy_64": (),
                   "served": None, "provider": None, "ports": (30036,), "fits_64": False,
                   "title": "NVIDIA Nemotron Transcribe"},
    # install-lfm25.sh: the 27B lane's SGLang image (v0.5.22, the same digest), Liquid AI's official FP8 of LFM2.5
    # 24B-A2B with its DSpark draft, on the text lanes' port behind the proxy; LFM25_SERVED lfm2.5-24b-a2b
    "lfm25": {"unit": "qwen38-lfm25.service", "installer": "install-lfm25.sh", "flags": True, "kind": "text",
              "engine": "sglang", "b12x": False,
              "targets": ("lfm25",), "heavy_64": (),
              "served": "lfm2.5-24b-a2b", "provider": "lfm25", "ports": (TEXT_PORT,), "fits_64": False,
              "title": "Liquid AI LFM2.5 24B-A2B"},
    # install-lfm3.sh: vLLM's own nightly image (60bd6dd, by its digest), Liquid AI's official NVFP4 of LFM3 1.7B, on
    # the text lanes' port behind the proxy; LFM3_SERVED lfm3-1.7b
    "lfm3": {"unit": "qwen38-lfm3.service", "installer": "install-lfm3.sh", "flags": True, "kind": "text",
             "engine": "vllm", "b12x": False,
             "targets": ("lfm3",), "heavy_64": (),
             "served": "lfm3-1.7b", "provider": "lfm3", "ports": (TEXT_PORT,), "fits_64": False,
             "title": "Liquid AI LFM3"},
    # install-inkling.sh: SGLang's own inkling-2-mini image (by its arm64 digest), Thinking Machines' Inkling 2 Mini with
    # the DSpark draft head of its checkpoint, on the text lanes' port behind the proxy; its unit's --served-model-name
    # inkling-2-mini
    "inkling": {"unit": "qwen38-inkling.service", "installer": "install-inkling.sh", "flags": True, "kind": "text",
                "engine": "sglang", "b12x": False,
                "targets": ("inkling",), "heavy_64": (),
                "served": "inkling-2-mini", "provider": "inkling", "ports": (TEXT_PORT,), "fits_64": False,
                "title": "Inkling 2 Mini"},
    # install-qwen4-35b.sh: SGLang's own qwen4 image (by its arm64 digest), Qwen's Qwen4-35B-A3B in RadixArk's NVFP4 with
    # RadixArk's DFlash2 draft and Qwen's tokenizer of its checkpoint, on the text lanes' port behind the proxy; its unit's
    # --served-model-name qwen4-35b-a3b
    "qwen4-35b": {"unit": "qwen38-qwen4-35b.service", "installer": "install-qwen4-35b.sh", "flags": True, "kind": "text",
                  "engine": "sglang", "b12x": False,
                  "targets": ("qwen4-35b",), "heavy_64": (),
                  "served": "qwen4-35b-a3b", "provider": "qwen4-35b", "ports": (TEXT_PORT,), "fits_64": False,
                  "title": "Qwen4 35B-A3B"},
    # install-embeddings.sh: this repo's pplx-server.py on the CPU, in the 27B lane's SGLang image, beside any lane like the
    # speech lane, PORT 30028 (EMBED_PORT); Perplexity's pplx-embed-v1-0.6b, served under its own name on /v1/embeddings,
    # which the proxy relays to this lane for every request that names no other (no chat, no switch target, no opencode
    # provider)
    "embeddings": {"unit": "qwen38-embed.service", "installer": "install-embeddings.sh", "flags": True, "kind": "embed",
              "engine": "torch", "b12x": False,
              "targets": (), "heavy_64": (),
              "served": None, "provider": None, "ports": (30028,), "fits_64": False,
              "title": "pplx-embed v1 0.6B"},
    # install-clipstral.sh: this repo's clipstral-server.py on the CPU, in the 27B lane's SGLang image, PORT 30030
    # (CLIPSTRAL_PORT); Mistral's Multimodal Embed 1B, texts and images, on /v1/embeddings under its own name, which the
    # proxy relays to this lane for the requests that name it (no chat, no switch target, no opencode provider)
    "clipstral": {"unit": "qwen38-clipstral.service", "installer": "install-clipstral.sh", "flags": True, "kind": "embed",
                  "engine": "torch", "b12x": False,
                  "targets": (), "heavy_64": (),
                  "served": None, "provider": None, "ports": (30030,), "fits_64": False,
                  "title": "Mistral Multimodal Embed 1B"},
    # install-ocr.sh: ATH-MaaS's OvisOCR3 on SGLang 1.0.0's image (OCR_IMAGE), on the GPU beside any lane with a share of its own,
    # behind this repo's ocr-server.py, its front: PORT 30032 (OCR_PORT), the engine on 30034 (OCR_ENGINE_PORT); Mistral's /v1/ocr,
    # which the proxy relays to it (no chat, no switch target, no opencode provider)
    "ocr": {"unit": "qwen38-ocr.service", "installer": "install-ocr.sh", "flags": True, "kind": "ocr",
            "engine": "sglang", "b12x": False,
            "targets": (), "heavy_64": (),
            "served": None, "provider": None, "ports": (30032, 30034), "fits_64": False,
            "title": "OvisOCR3"},
    # install-speech.sh: on the CPU beside any lane, PORT 30024 (SPEECH_PORT) and its recognizer on the
    # next one (ASR_PORT); no switch target, no official name of its own (it is "the speech lane")
    "speech": {"unit": "qwen38-speech.service", "installer": "install-speech.sh", "flags": False, "kind": "speech",
               "engine": "own", "b12x": False,
               "targets": (), "heavy_64": (),
               "served": None, "provider": None, "ports": (30024, 30025), "fits_64": True,
               "title": None},
}


def lanes(**fields):
    """The lanes whose fields hold the values given, in LANES' order: lanes(kind="text"), lanes(engine="vllm")."""
    return tuple(lane for lane, f in LANES.items() if all(f[k] == v for k, v in fields.items()))


def targets():
    """{target: lane} of every switch target, in LANES' order."""
    return {t: lane for lane, f in LANES.items() for t in f["targets"]}
