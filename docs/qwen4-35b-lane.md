# The Qwen4 35B-A3B lane: Qwen's mixture of experts on SGLang

Qwen4-35B-A3B is Qwen's first open model of the Qwen4 series (Apache-2.0, released on 2026-12-04): text, images and
video in, text out, a window of 1,048,576 tokens. A mixture of experts of 35B parameters with 3B active per token (256
experts, 8 routed and one shared), beside a 20B n-gram embedding table and a 2B MTP head, over 40 layers that alternate
three Gated DeltaNet layers and one Qwen Sparse Attention layer. This lane serves RadixArk's NVFP4 of it,
`RadixArk/Qwen4-35B-A3B-NVFP4` at its pinned revision (its routed experts in NVFP4, the n-gram table in FP8, everything
else as Qwen published it, Qwen's tokenizer beside them), with RadixArk's DFlash2 draft for it,
`RadixArk/Qwen4-35B-A3B-Dflash2` at its pinned revision, on the same port and behind the same proxy and key as the other
text lanes, as model `qwen4-35b-a3b`.

Its maker says it outperforms the dense Qwen3.8 27B and matches Qwen3.8 Flash-Next at a third of its size. The 27B stays
the lane a box serves by default.

## Why SGLang, and this image

Qwen4 is in no SGLang release yet. SGLang's cookbook serves it from the `lmsysorg/sglang:qwen4` image and gives a recipe
for each platform, the DGX Spark's among them, for the BF16, FP8 and NVFP4 checkpoints, with no draft, with the model's
MTP head, or with RadixArk's DFlash2 draft. Qwen's card names SGLang first among the engines for it. The lane pins the
arm64 build of that image by its digest (its engine says `0.5.24.dev1+gcd1dc28`), 37.8 GB unpacked and 16.3 GB to
download, and runs the DFlash2 arm of the cookbook's DGX Spark recipe for the NVFP4 checkpoint, with one flag of its own:
the model's KV cache in FP8.

The cookbook says its DFlash2 arm needs a change of SGLang that is not in the published image, and the draft's card names
a branch that is not public. On the reference box the published image served it (2026-12-04): its seven checks of a lane
passed, it accepted 5.35 tokens per step on average over GSM8K's 250 first questions (its card: 5.80 greedy, measured
on a GB300), and it answered them as well as the MTP arm (0.984 with the model's KV cache in BF16, 0.976 in FP8, the MTP arm 0.976).
The draft only proposes: the model verifies each token it keeps, so a draft that read the wrong state would see fewer
of its tokens accepted.

## The serving command

`qwen38-qwen4-35b.service` runs, in that image:

```
python3 -m sglang.launch_server --model-path RadixArk/Qwen4-35B-A3B-NVFP4 --revision <pinned sha> --tp 1 \
  --tokenizer-path /root/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/<pinned sha> \
  --trust-remote-code --served-model-name qwen4-35b-a3b \
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --no-ple-offload-embedding --mem-fraction-static 0.72 --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-draft-model-revision <pinned sha> --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification \
  --sleep-on-idle --enable-metrics --enable-cache-report --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --config /out/engine-secrets.yaml --host 127.0.0.1 --port 30000
```

- **The recipe's own**, for the NVFP4 checkpoint on a DGX Spark: the QSA indexer's cache in FP8, the Gated DeltaNet
  layers on FlashInfer with their state in BF16, the n-gram table kept in GPU memory, and a memory share of 0.65.
- **RadixArk's DFlash2 draft proposes**: five layers (395M parameters in BF16) that read the model's layers 19, 23, 27,
  31 and 35 and propose 7 tokens after each checked one, in blocks of 8, its own KV cache in BF16 as its card asks (an
  FP4 one fails at CUDA graph capture), checked as a block. The checkpoint's MTP head is left unused: on the same box and
  probes, the MTP arm of the recipe decoded 50 to 58 tok/s on `bench.sh`, this one 85 to 127 on its greedy probes
  and up to 151 on its sampled one, and one stream of 1,024 tokens in and 512 out at 61.1 tok/s against 43.3.
- **The KV cache in FP8**, the lane's one flag of its own. With the draft's KV in BF16, SGLang keeps the model's in BF16
  too when nothing sets it (its FP4 default for Qwen4 on Blackwell goes with an FP4 draft only), and at the recipe's share
  that held 612,672 tokens, less than the window. In FP8 it holds 1,062,464 at the same share, and the model's
  probabilities on 30 texts stay as close to the BF16 reference (FP8 weights and BF16 KV) as the recipe's FP4 KV kept them:
  a mean NLL of 1.5577 against 1.5575, the reference 1.5550 (`~/qa-tools/qwen4/banc-dflash2`, 2026-12-04).
- **The window**, 1,048,576 tokens, is the model's (its config's `max_position_embeddings`), which SGLang takes, and the
  KV cache holds it whole: 1,278,336 tokens at the lane's share of 0.72, 41 requests at a time. The recipe's share of
  0.65 held 1,062,464 tokens and 34 requests, as fast on one stream and on sixteen; 0.72 leaves the box 18.3 GiB
  available at its lowest under 48 agents, the 27B lane's margin (it runs at 0.76).
- **The tokenizer is read from the checkpoint's folder** in the cache, at the same pinned revision. Named by its repository
  and a commit, the engine asked the Hub for the repository's file tree at its start and failed, the lane running offline
  (SGLang looks for a Jinja template beside a tokenizer that has none, and huggingface_hub 1.33.0 lists the tree of a commit
  unless a listing of it is cached: found by starting the unit as installed, 2026-12-04).
- **The tokenizer is Qwen's**, its own code (`--trust-remote-code`: `tokenization_qwen4.py` and `encoding_qwen4.py`), as
  the cookbook and Qwen's card recommend: it builds the prompt in token space, so text a client sends that spells a
  control token stays text. RadixArk's checkpoint carries it as RadixArk copied it from Qwen's repository: it renders a
  conversation as Qwen's own does, and refuses an argument it does not know, which SGLang never passes it (it hands Qwen4's
  tokenizer its three thinking arguments alone). That code was read whole before it ran on the reference box: no network,
  no process, no file written while it serves. Transformers copies it into the lane's own cache, not the Hugging Face
  cache the lane mounts.
- **Reasoning, by effort.** Qwen's tokenizer takes four levels, `xhigh`, `high`, `low` and `off`, `high` when a request
  names none, and refuses any other. SGLang's image maps the other levels a client sends onto those four as its cookbook
  says (`none` off, `minimal` low, `medium` high, `max` and `ultra` xhigh), and so does the proxy (v6.70), which also
  settles a request whose `enable_thinking` disagrees with its level instead of passing on what the tokenizer refuses.
  SGLang's `qwen4` parser puts the reasoning in `reasoning_content`.
- **Tool calls**: SGLang's `qwen4` parser turns the model's own tool messages into OpenAI `tool_calls`.
- **Images**: Qwen's processor (`processing_qwen4.py`); an image costs the tokens the Qwen-VL sizing gives, which the
  proxy counts. The model reads video too: no video has been measured on the lane yet.
- **Sampling, as Qwen's card gives it for each mode.** With the reasoning: temperature 1.0, top_p 0.95 and top_k 20, the
  checkpoint's `generation_config.json`, which SGLang applies to a request that sets none (min_p 0, presence_penalty 0
  and repetition_penalty 1.0 are SGLang's own defaults). Without it, the card asks temperature 0.7, top_p 0.80 and
  presence_penalty 1.5, the rest the same: a chat request that turns the reasoning off and sets none of its sampling gets
  those three from the proxy (v6.70, decision 1714), and one that sets any of them keeps its own. On the Anthropic route
  the checkpoint's set applies to a request that sends none, whatever its thinking: SGLang's conversion carries
  temperature, top_p and top_k alone, never a presence_penalty.
- **No System One**: `/v1/systemone` is refused on the lane (400, decision 1713). It is measured on the 27B and the flash
  lanes; on Qwen4 nothing of it is measured yet, and its two levers write Qwen3.8's chat format.
- **Its caches, kept**: the lane mounts a folder of its own for the kernels SGLang, FlashInfer and Triton compile and tune
  at the engine's first start, and for the tokenizer's code.
- **What every SGLang lane of this box passes besides**, as the 27B's unit says why: the health route that generates
  nothing, the rendezvous through a file, gloo and NCCL on loopback, the request header overrides the proxy's request ids
  need, the offline cache, the scheduler parked when idle, the metrics and the cache report, the key by `--config`.
  `--memory 100g`, the 27B lane's cap: the cgroup is not charged for the engine's GPU memory, which the share bounds.

## Measured on the reference box

On 2026-12-04, from a container of the bench's own with the lane's flags, the GPU clock capped at 2,000 MHz (lower
bounds) and the NVIDIA driver 595.99.02, against the 27B lane's unit measured on 2026-12-02 by the same tools in the same
conditions (`~/qa-tools/qwen4/banc-dflash2` and `~/qa-tools/etudes/sglang-1.0.0` on the reference box). The rows marked
0.65 were measured at the recipe's share, which changes neither one stream's speed nor the answers:

| | Qwen4 35B-A3B, the lane's flags | Qwen3.8 27B, its unit |
|---|---|---|
| ready after its start | 562 s | 233 s |
| KV cache, requests at a time | 1,278,336 tokens, 41 | 1,102,114 tokens, 8 |
| `bench.sh`, greedy probes | 85 to 127 tok/s | 69 to 82 tok/s |
| 1 / 4 / 8 / 16 streams at once, in all (1,024 tokens in, 512 out) | 61.1 / 138.8 / 186.7 / 223.7 tok/s | 34.1 / 120.2 / 155.6 / not measured |
| 24 agents x 4 turns, in all (first token, median) | 105.8 tok/s (2.7 s) | 96.4 tok/s (45.4 s) |
| 48 agents x 3 turns, in all (first token, median) | 160.0 tok/s (15.3 s) | not measured |
| one stream's token after 25,000 / 100,000 tokens of prompt | 45 / 45 ms (0.65) | 106 / 122 ms |
| a prompt of 100,000 tokens, prefilled | 24.8 s (0.65) | 92.9 s |
| needles, one each | found at 120,000 and 300,000 (0.65) and 900,000 | found at 120,000 and 300,000 |
| GSM8K, 250 questions, reasoning, temperature 0 | 0.976 (0.65) | 0.992 |
| the box's memory available at its lowest | 18.3 GiB | 17.7 GiB |

Against the recipe's MTP arm, the same day and by the same tools, DFlash2 is faster from one stream to eight (61.1
against 43.3 tok/s on one, 186.7 against 174.7 on eight) and slower from sixteen on (223.7 against 242.7; 24 agents
105.8 against 146.6): a box that serves many agents at once is where the MTP head would serve better.

### With the GPU clock free

The lane's unit as v1.62.0 installs it, loaded as the cockpit loads it (switch, then start), on 2026-12-04 with the NVIDIA
driver 595.99.02, the GPU clock free (2,411 MHz at the median, the chip up to 96 °C), by the same tools
(`~/qa-tools/qwen4/finales/mesures-finales.sh` on the reference box):

| | Qwen4 35B-A3B, its unit |
|---|---|
| ready after its start | 219 s, a KV cache of 1,309,760 tokens, 41 requests at a time |
| `bench.sh`, greedy median of each run | 113.6 and 121.5 tok/s |
| `bench.sh`, by probe (median of four runs, the best in brackets) | reasoning 127.2 (135.8), code 106.5 (113.9), math at temperature 0.6 136.7 (153.3), free prose 50.5 (52.6) |
| 1 / 4 / 8 / 16 streams at once, in all (1,024 tokens in, 512 out, median of 3) | 64.1 / 132.1 / 182.4 / 220.1 tok/s |
| 24 agents x 4 turns, in all (first token, median) | 107.4 tok/s (2.7 s), 96 turns of 96 |
| a prompt of 100,000 tokens, prefilled | 24.3 s (32,000 in 7.3 s) |
| the box's memory available at its lowest | 17.35 GiB |

The needles and GSM8K were not measured again: neither depends on the clock (both above, 2026-12-04).

### Against Claude Opus 4.8, on Artificial Analysis's agent benchmarks

Artificial Analysis runs the same benchmarks on both models (their pages, read on 2026-12-04): Terminal-Bench 4.1, 21.2%
for Qwen4 35B-A3B (xhigh) against 21.7% for Claude Opus 4.8 (max); AA-Briefcase v1.1, Elo 1485 against 1320;
AutomationBench-AA, 57.9% against 45.6%; GDP.pdf, 15.6% against 22.8%. Qwen's card compares the model with Qwen3.8
Flash-Next, Qwen3.8 27B and Inkling 2 Mini, not with Claude.

## Clients

Through the proxy on `:30001`, with the box's key, as model `qwen4-35b-a3b`:

- **OpenAI** and **Anthropic** routes, SGLang's own, as on the 27B lane.
- **opencode** gets a `qwen4-35b` provider that takes images, with four variants, each a level of the tokenizer by its
  name in `chat_template_kwargs.reasoning_effort`: `high` (its default) first, then `off`, `low` and `xhigh`. Its limits
  are 823,000 tokens of context and 200,000 of output, the room Qwen's card asks for a long answer: past a native window
  the pool decides at the fit, and the pair is that fit on the least pool measured, which a boot's own fit finds whole
  ([docs/opencode.md](opencode.md)). Loading the lane makes it opencode's default.
- **pi** sends its level as it is, its `off` as `off`, and starts at `high` ([docs/pi.md](pi.md)).

## Its licence

The checkpoint is published under the Apache License 2.0, as Qwen's own.

## Switching to it, and back

- The cockpit: **Qwen4 35B-A3B** in the Lanes view, then **Load**. Its first Load pulls its image (16.3 GB to download),
  then fetches its checkpoint and its draft (47.7 GB) in that image.
- A terminal: `./prepare-lane.sh qwen4-35b` the first time, then `./switch-model.sh qwen4-35b` and the commands it prints.
- Installed on demand by every plain `./install.sh` on a 128 GB box (its unit, and its first Load prepares it).
  `--with-qwen4-35b` installs it whole now and proves it, and `--no-qwen4-35b` leaves it out of the run that passes it
  (101 GB with its image). A 64 GB DGX Spark leaves it out: its memory was measured on a 128 GB box only, and no 64 GB run
  was made. `./install-qwen4-35b.sh --uninstall` removes its unit and its image's tag: the checkpoint and the image stay,
  named, and a `docker image prune` reclaims the image.
- **The box is its own** (decision 1725): its Load stops every lane beside first (the OCR, Clipstral and embeddings lanes),
  and none of them starts while it serves or is the boot lane: their units' heads refuse it, the cockpit says so before the
  click, and the OCR lane's Load stops it first, in its turn. Its KV cache then holds its whole window with nothing else in
  memory. Under 24 agents, in the lane's proof of 2026-12-04, the box's MemAvailable, lowest seen: 13.5 GiB, less than the
  16 GiB the OCR lane starts with.
