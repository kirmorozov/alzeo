# Inkling 2 Mini on a DGX Spark

Thinking Machines' `Inkling-2-Mini` (Apache-2.0), a looped mixture of experts of 26.4B parameters with 3.4B active
per token, its middle layers run three times, text and images in, served by SGLang from the image its cookbook gives
the model, with the DSpark draft head of its checkpoint, at its window of 1,048,576 tokens, which its KV cache holds
whole at the 27B lane's memory share (0.76).

## One command

```bash
./switch-model.sh inkling
```

The one-line install sets up its unit and its first Load prepares it (75 GB with its image).
`./install.sh --with-inkling` installs it at install and proves it.

## Measured on our box (ASUS Ascent GX10, 128 GB)

With the flags the lane has since v1.60.0, on 2026-12-01: ready **127 to 226 s** after its unit's start, median 179 over five (127 to 142 s in a
container of the bench's own), a KV cache of **1,196,960 to 1,203,664 tokens**, 161.8 tok/s in all under 48 agents for 30 min (eight
runs), GSM8K 0.980.

With the recipe's, at the lane's share of 0.76, on 2026-11-24: ready in 237 s, **84.4 GiB** of GPU memory once ready, a KV cache of
**1,091,200 tokens**, the whole window.

At the recipe's share of 0.45, on 2026-11-22 to 24, from a container of the bench's own, against the 27B lane's unit
the same evening:

- **64.7 tok/s** greedy median (`./bench.sh`), against 72.3; 30.3 tok/s on one stream and 89.2 in all at 8 at once,
  against 34.0 and 119.0.
- **GSM8K 0.980** (250 questions) and **HumanEval 0.976** (164 problems, pass@1) at its default effort with its card's
  sampling (0.964 on GSM8K greedy), 0.972 on GSM8K at its highest effort; three tool calls of three.

The lane's own unit at 0.76, the same day, the GPU clock capped at 2,000 MHz (a lower bound): **62.6 tok/s** greedy
median (`./bench.sh`, two runs, 62.6 and 62.8); a needle found in a prompt of **960,037 tokens**; an image read; the
prefix cache read from an agent's second turn on; Claude Code, opencode, Hermes, pi, LiteLLM, the OpenAI and Anthropic
SDKs and fetch from Node and Bun, through the proxy, all answered. Several requests at once at 0.76 are not measured yet.

## What it is good at

The model's window of a million tokens, held whole, reasoning at the effort a request asks (`none` to `xhigh`), tool
calls, images. At the recipe's share it was slower than the 27B lane on this box, alone and under load. Its card warns of reasoning that can loop and of actions taken without confirmation in agents.

## In the repo

- [docs/inkling-lane.md](../inkling-lane.md), the lane page with its pins, its recipe and what is measured
- [BENCHMARKS.md](../../BENCHMARKS.md), every number with its method
