# Qwen4 35B-A3B on a DGX Spark

Qwen's `Qwen4-35B-A3B` (Apache-2.0, released on 2026-12-04), a mixture of experts of 35B parameters with 3B active per
token beside a 20B n-gram embedding table, Gated DeltaNet and Qwen Sparse Attention layers, text, images and video in, a window
of 1,048,576 tokens. Served by SGLang from the image its cookbook gives Qwen4, in RadixArk's NVFP4 build with RadixArk's
DFlash2 draft, its KV cache in FP8 holding the whole window.

## One command

```bash
./switch-model.sh qwen4-35b
```

The one-line install sets up its unit and its first Load prepares it (101 GB with its image).
`./install.sh --with-qwen4-35b` installs it at install and proves it.

## Measured on our box (ASUS Ascent GX10, 128 GB)

On 2026-12-04, the lane's flags from a container of the bench's own, the GPU clock capped at 2,000 MHz (lower bounds),
against the 27B lane's unit measured on 2026-12-02 by the same tools:

- **85 to 127 tok/s** on `./bench.sh`'s greedy probes, against 69 to 82; **61.1 tok/s** on one stream and 186.7 in all at
  8 at once (1,024 tokens in, 512 out), against 34.1 and 155.6.
- 24 agents of 4 turns at **105.8 tok/s** in all, their first token in 2.7 s at the median, against 96.4 and 45.4 s; 41
  requests at a time against 8.
- A KV cache of **1,278,336 tokens**, its window whole, and a needle found at 900,000 tokens; a prompt of 100,000 tokens
  prefilled in 24.8 s against 92.9.
- **GSM8K 0.976** (250 questions, reasoning, temperature 0), against 0.992; the draft accepting 5.35 tokens per step on
  average over GSM8K.

With the GPU clock free, the lane's unit as installed (2026-12-04, NVIDIA driver 595.99.02):

- **118 tok/s** on one stream for code and reasoning (medians of 106.5 and 127.2 over four runs), **136.7** on math at
  temperature 0.6, 50.5 on free prose; 64.1, 132.1, 182.4 and **220.1 tok/s** in all at 1, 4, 8 and 16 requests.
- 24 agents of 4 turns at 107.4 tok/s in all, their first token in 2.7 s at the median; a prompt of 100,000 tokens
  prefilled in 24.3 s; a KV cache of 1,309,760 tokens that boot.

On Artificial Analysis's agent benchmarks it is level with Claude Opus 4.8 on Terminal-Bench 4.1 (21.2% against 21.7%) and
ahead of it on AA-Briefcase (Elo 1485 against 1320) and AutomationBench-AA (57.9% against 45.6%), behind it on GDP.pdf
(15.6% against 22.8%).

## What it is good at

Qwen's card puts it ahead of the 27B on agents and code (61.8 on DeepSWE v1.1 against 42.2, 21.2 on Terminal-Bench 4.1
against 5.6) and behind it on GPQA (86.9 against 89.2). On this box it is faster than the 27B on one stream and under
load, its prefill nearly four times as fast, and its window held whole with 41 requests at a time. From sixteen streams
at once the MTP head of its checkpoint would serve it faster than its DFlash2 draft; this lane is set for one user and a
few agents. Its draft's card states no license (`docs/licenses.md`).

## In the repo

- [docs/qwen4-35b-lane.md](../qwen4-35b-lane.md), the lane page with its pins, its recipe and what is measured
- [BENCHMARKS.md](../../BENCHMARKS.md), every number with its method
