#!/usr/bin/env python3
"""The Qwen4 35B-A3B lane's opencode provider, in one place.

install.sh's generator writes it into the opencode config once the lane is installed, and
switch-model.sh adds it to a config written before that, so both take it from here and the two
cannot drift.

Usage: oc-qwen4-35b.py <base_url> <api-key file> <ctx> <out> <name>
prints {"provider": {"qwen4-35b": ...}}, the shape oc-merge-limits.py --add-providers reads.
"""
import json
import sys

# Qwen's tokenizer for Qwen4 (its encoding_qwen4.py, served as published, read at the pinned revision on 2026-12-04)
# takes reasoning_effort xhigh, high, low or off and refuses any other (medium among them); with none given it reasons at
# high. Four variants, each one of its levels by its name, in chat_template_kwargs as on the Inkling 2 Mini lane: high,
# the default, first as a picker lists it, then the others from the lowest. The proxy maps the levels other clients send
# onto these four (keepalive-proxy.py, qwen4_effort), and turns enable_thinking off with off, as the tokenizer asks.
LEVELS = ("high", "off", "low", "xhigh")


def provider(base_url, key_file, ctx, out, name):
    """The provider block. The model reads images (its vision tower, which Qwen's processor and SGLang serve), so
    opencode may attach one."""
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Qwen4 35B-A3B (DGX Spark)",
        "options": {"baseURL": base_url, "apiKey": f"{{file:{key_file}}}"},
        "models": {"qwen4-35b-a3b": {
            "name": name,
            "limit": {"context": ctx, "input": ctx, "output": out},
            "variants": {lvl: {"chat_template_kwargs": {"reasoning_effort": lvl}} for lvl in LEVELS},
            "attachment": True,
            "modalities": {"input": ["text", "image"], "output": ["text"]},
        }},
    }


def main():
    if len(sys.argv) != 6:
        print(__doc__.strip(), file=sys.stderr)
        sys.exit(2)
    base_url, key_file, ctx, out, name = sys.argv[1:6]
    try:
        ctx, out = int(ctx), int(out)
    except ValueError:
        print("ctx and out are token counts", file=sys.stderr)
        sys.exit(2)
    print(json.dumps({"provider": {"qwen4-35b": provider(base_url, key_file, ctx, out, name)}}, indent=2))


if __name__ == "__main__":
    main()
