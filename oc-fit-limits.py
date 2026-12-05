#!/usr/bin/env python3
"""Fit the opencode limits to the engine that is actually serving.

Usage: oc-fit-limits.py [--dry-run] [--restart-agent | --restart-agent-if-lowered] [--engine http://127.0.0.1:30000]
(without --engine: the one the keepalive proxy's unit relays to)

opencode's `limit.context` is what it grows a conversation up to before it
compacts, and `limit.output` is what it asks the engine to generate. Both are
static numbers in a config file, while the KV pool they must fit into is
decided at boot and changes with the checkpoint: 863,398 tokens for the 27B
NVFP4 build, 771,139 for Qwen's FP8 one, 382,706 for that same FP8 build before
the KV cache was pinned to fp8. Declaring more than the pool can serve does not
fail early: the session grows until the keepalive proxy refuses a prompt it
cannot serve, mid-conversation (field case 2026-08-30).

So this reads the pool from the live engine and writes limits that fit, using
the same usable share the proxy's own guard applies, minus a margin for the
boot lottery (the pool moves by a few percent from one boot to the next).

It edits only the `limit` object of the served lane's model, in both the
generated artifact and the config opencode really reads, through
oc-merge-limits.py, and does nothing at all when the integration is off.
"""
import hashlib
import importlib.util
import json
import re
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", Path.home() / ".config/qwen38"))
REPO_DIR = Path(__file__).resolve().parent


def _oc_major() -> str:
    """The OpenCode this box serves (./install.sh --opencode 2 wrote the marker), so the
    compaction merge writes the v2 block on such a box, as install.sh exports OC_MAJOR
    for its own calls."""
    try:
        # an empty marker is the default too: [0] of its no lines raised IndexError, which OSError does not catch, and
        # the tool failed at import (2026-11-24)
        return ((CONFIG_DIR / "opencode.major").read_text().splitlines() or [""])[0].strip() or "1"
    except OSError:
        return "1"


OC_MERGE_ENV = {**os.environ, "OC_MAJOR": _oc_major(), "OC_ONE_FILE": "1"}     # each file is a line of its own here
# Same knob and default as the proxy's oversize guard, so one prompt that opencode
# is willing to build is one prompt the proxy is willing to relay.
USABLE = 1.0 - float(os.environ.get("OVERSIZE_MARGIN_FRAC", "0.08"))
# The pool is not the same on every boot (measured: 863,398 then 893,479 then
# 913,334 for the same checkpoint). Leave room so today's limits still fit
# tomorrow's boot.
BOOT_MARGIN = float(os.environ.get("OC_BOOT_MARGIN", "0.10"))
# Output is a slice of the budget, capped: past this, a runaway generation costs
# more pool than any real answer needs.
OUTPUT_SHARE = 0.25
OUTPUT_CAP = 200_000
# When a lane sets a prompt ceiling, the opencode context must sit under it, and
# by how much is a derivation, not a guess.
#
# opencode compacts when the LAST response's reported usage reaches
# limit.input - min(COMPACTION_RESERVE, its output cap), so its threshold is
# context - COMPACTION_RESERVE (opencode 1.18.27, SessionCompaction). It decides
# between turns; the next turn then appends its tool results and sends. So what
# must fit under the ceiling is threshold + one worst step:
#
#     context - COMPACTION_RESERVE + WORST_STEP <= ceiling
#     context <= ceiling - (WORST_STEP - COMPACTION_RESERVE)
#
# WORST_STEP is measured, not assumed: 43,863 tokens, the largest single-step
# prompt growth over 2,156 flash-lane steps in opencode's own session store
# (2026-09; p99 is 18,512). The derived minimum is 23,863; it is rounded up to
# the next 5,000 so this tool and the oc-limits.sh table land on the same number
# (250,000 - 25,000 = 225,000) instead of one grid step apart.
#
# Context == ceiling means the proxy refuses before compaction fires, which is
# the exact failure this tool exists to prevent.
COMPACTION_RESERVE = int(os.environ.get("OC_COMPACTION_RESERVE") or "20_000")
WORST_STEP = int(os.environ.get("OC_WORST_STEP") or "43_863")
_MARGIN_FLOOR = max(0, WORST_STEP - COMPACTION_RESERVE)
CEILING_MARGIN = int(os.environ.get("OC_CEILING_MARGIN") or
                     -(-_MARGIN_FLOOR // 5000) * 5000)
# The SGLang lanes, by the name each serves under: the two install.sh serves, the Liquid AI LFM2.5 24B-A2B lane
# (install-lfm25.sh), the Inkling 2 Mini lane (install-inkling.sh) and the Qwen4 35B-A3B lane (install-qwen4-35b.sh), whose
# engines say their pool the same way.
LANE_MODEL = {"qwen3.8-27b": "qwen38", "qwen3.8-flash-next": "flashnext", "lfm2.5-24b-a2b": "lfm25",
              "inkling-2-mini": "inkling", "qwen4-35b-a3b": "qwen4-35b"}
# The lanes whose pair (oc-limits.sh) stays a ceiling whatever their window, not only on a native one: the Inkling 2
# Mini lane, whose card recommends limits on output tokens (the model can loop in its reasoning). Its window of
# 1,048,576 tokens would otherwise give its answer a quarter of the pool (OUTPUT_SHARE) up to OUTPUT_CAP, 200,000 tokens
# on the pool the reference box measured, where its pair keeps the 32,000 of the other lanes.
ANSWER_CAPPED = frozenset({"inkling-2-mini"})
AGENT_UNIT = "opencode-web.service"
# The engine's window is the third bound, and it holds the prompt PLUS the answer:
# SGLang refuses any request where input + max_new_tokens exceeds its context_length
# (validate_total_tokens, set on in both serving images; checked live on the 27B lane,
# 2026-09-24), and opencode asks for max_tokens = min(limit.output, its output cap),
# a cap the oc launcher and the Agent tab lift to 200,000. The prompt that reaches it is
# the threshold + one worst step derived above, so on top of the answer:
#
#     context - min(COMPACTION_RESERVE, output) + WORST_STEP + output <= window
#
# The pool was the only bound here until v1.18.7: on a 262,144 window a big flash pool
# came out at 225,000/116,000, and every prompt past 146,144 got a 400 that opencode
# reads as an overflow and compacts on (found in review, 2026-09-24).
NATIVE_WINDOW = 262_144
SGL_UNIT = Path(os.environ.get("OC_SGL_UNIT", "/etc/systemd/system/qwen38-sglang.service"))
LFM25_UNIT = Path(os.environ.get("OC_LFM25_UNIT", "/etc/systemd/system/qwen38-lfm25.service"))
INKLING_UNIT = Path(os.environ.get("OC_INKLING_UNIT", "/etc/systemd/system/qwen38-inkling.service"))
QWEN4_35B_UNIT = Path(os.environ.get("OC_QWEN4_35B_UNIT", "/etc/systemd/system/qwen38-qwen4-35b.service"))


def step_margin(output: int) -> int:
    """How far past limit.context one request can reach before opencode compacts: its
    threshold is limit.input - min(COMPACTION_RESERVE, output), and one worst step comes
    after the check. Rounded up to 5,000 like CEILING_MARGIN, which it equals for every
    output of 20,000 or more."""
    floor = max(0, WORST_STEP - min(COMPACTION_RESERVE, output))
    return -(-floor // 5000) * 5000


def lane_cap(served: str) -> tuple[int, int] | None:
    """The static pair oc-limits.sh gives the lane that serves, read from its installed
    invocation (the flash tier from the launcher, the 27B mode from the unit). A lane on
    a native window keeps that pair as a ceiling: its answer budget is chosen per lane
    (32,000 on flash and on the Liquid AI LFM2.5 24B-A2B lane, 64,000 on the 27B), and a
    pool bigger than the window is no reason to grow it. A lane of ANSWER_CAPPED keeps its pair as a ceiling on any
    window."""
    choice, invocation = {"qwen3.8-27b": ("stock", SGL_UNIT),
                          "qwen3.8-flash-next": ("flash", CONFIG_DIR / "launch-flash.sh"),
                          "lfm2.5-24b-a2b": ("lfm25", LFM25_UNIT),
                          "inkling-2-mini": ("inkling", INKLING_UNIT),
                          "qwen4-35b-a3b": ("qwen4-35b", QWEN4_35B_UNIT)}.get(served, (None, None))
    if not choice:
        return None
    r = subprocess.run(["bash", str(REPO_DIR / "oc-limits.sh"), choice, "--from", str(invocation)],
                       capture_output=True, text=True)
    parts = r.stdout.split()
    if r.returncode != 0 or len(parts) < 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    return int(parts[0]), int(parts[1])


def cap_for(served: str, window: int) -> tuple[int, int] | None:
    """The ceiling fit() keeps for the lane that serves at this window: its pair (lane_cap) on a native window, or on any
    window for a lane of ANSWER_CAPPED; none past a native window otherwise, where the pool decides. main() and the
    cockpit's automatic fit (autofit_pair) both ask here: the cockpit kept the native-window rule alone, so on a boot of
    the Inkling 2 Mini lane whose pool did not hold its pair, its fit gave the answer 200,000 tokens, read that as raising
    a declared limit and fitted nothing, where the Settings button fitted it (code review of v1.59.0, 2026-11-24)."""
    return lane_cap(served) if 0 < window <= NATIVE_WINDOW or served in ANSWER_CAPPED else None


def restart_agent() -> str:
    """Make the Agent tab's opencode server run the limits just written.

    It parses opencode.json once, at startup, and never again (measured 2026-09-13:
    the file said 225,000 while the running server still answered 175,000), so limits
    written under it change nothing until it restarts. install.sh restarted it before
    this tool ran and the cockpit's button never did: both left the Agent tab on the
    limits this tool exists to replace, while the page's check, which reads the files,
    said they fitted. Only a running server is restarted, through the one sudoers line
    the cockpit already holds for it."""
    if subprocess.run(["systemctl", "is-active", "--quiet", AGENT_UNIT]).returncode != 0:
        return f"{AGENT_UNIT} is not running: it reads the new limits when it starts"
    r = subprocess.run(["sudo", "-n", "/usr/bin/systemctl", "restart", AGENT_UNIT],
                       capture_output=True, text=True)
    if r.returncode == 0:
        return f"{AGENT_UNIT} restarted: the Agent view now runs the new limits"
    return (f"NOTE: could not restart {AGENT_UNIT} ({(r.stderr or '').strip()[:120]}); "
            f"restart it by hand, or the Agent view keeps the old limits")


def agent_started() -> str:
    """The second the Agent tab's server started, as systemd gives it and as install-agent.sh reads it; "" when it
    does not run."""
    if subprocess.run(["systemctl", "is-active", "--quiet", AGENT_UNIT]).returncode != 0:
        return ""
    out = subprocess.run(["systemctl", "show", "-p", "ExecMainStartTimestamp", "--value", "--timestamp=unix",
                          AGENT_UNIT], capture_output=True, text=True).stdout
    return "".join(c for c in out if c.isdigit())


def file_sha(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def keep_agent(rewritten: list, started: str) -> None:
    """Tell install-agent.sh which configs the running Agent server does not have to read.

    install-agent.sh, which the installer runs after this fit, restarts opencode-web when one of the two configs it
    reads is newer than its start. A fit that only raised the limits had just rewritten them, so the server this
    fit left alone was restarted three seconds later and the Agent tab's turn ended all the same (the reference box,
    updates to v1.45.2 and v1.45.3, 2026-11-09: 421,000/140,000 -> 436,000/145,000 on the second).

    opencode-web.kept holds one line per such config: which of the two it is ("artifact", this repo's own, or
    "user", the one under ~/.config/opencode), the sha256 of the file as this fit left it, and the start of the
    server that may keep running on what it read. install-agent.sh leaves out of its check a config listed for the
    server that runs. A line is written only for a config that server was up to date with before this fit touched
    it (the file was no newer than its start, to the second as install-agent.sh compares them, or was already
    listed for it): a change made by anything else since its start still restarts it, and so does any later change
    of the file. The line names the file because the two are often the same bytes (the installer creates the user's
    as a copy of the artifact): one vouched for must not vouch for the other (found in review, 2026-11-10). A server
    started since has read the files, and its start no longer matches the lines.

    `rewritten` is (which, path, its mtime before, its sha256 before) per config this fit changed. Nothing here may
    stop the fit, whose limits are written by now: at worst the record is dropped and the server restarts."""
    path = CONFIG_DIR / "opencode-web.kept"       # read here, not at import: the tests point CONFIG_DIR elsewhere
    tmp = path.with_name(path.name + ".tmp")
    try:
        try:
            kept = {tuple(ln.split()) for ln in path.read_text().splitlines() if len(ln.split()) == 3}
        except (OSError, ValueError):
            kept = set()
        lines = {ln for ln in kept if started and ln[2] == started}
        for which, target, mtime, sha in rewritten:
            if started and (mtime <= int(started) or (which, sha, started) in kept):
                after = file_sha(target)
                if after:
                    lines.add((which, after, started))
        if lines:
            tmp.write_text("".join(" ".join(ln) + "\n" for ln in sorted(lines)))
            os.replace(tmp, path)
        else:
            path.unlink(missing_ok=True)
    except (OSError, ValueError) as e:
        print(f"  NOTE: could not record what the Agent server may keep ({type(e).__name__}): it restarts at the "
              f"installer's next step")
        for left in (tmp, path):
            try:
                left.unlink(missing_ok=True)
            except OSError:
                pass


def shadow_config() -> list:
    """The user's opencode.jsonc, when it names a provider of this box (oc-merge-limits.py, shadow): one that names none, or
    cannot be read, is not this fit's to fail on."""
    spec = importlib.util.spec_from_file_location("oc_merge_limits", REPO_DIR / "oc-merge-limits.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    beside = mod.shadow(str(Path.home() / ".config/opencode/opencode.json"))
    return [Path(beside)] if beside else []


def engine_info(base: str) -> dict:
    """/server_info, and the deprecated /get_server_info only on an engine that answers
    404 to it: SGLang logs a warning for each call of the old route and says it will go."""
    key = (CONFIG_DIR / "api-key").read_text().strip()
    for path in ("/server_info", "/get_server_info"):
        req = urllib.request.Request(base + path, headers={"Authorization": f"Bearer {key}"})
        try:
            # this box's own engine, never through a proxy of the environment's, which got the key (2026-11-30)
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=10) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code != 404 or path == "/get_server_info":
                raise
    raise RuntimeError("unreachable")


def fit(pool: int, ceiling: int = 0, window: int = 0,
        cap: tuple[int, int] | None = None) -> tuple[int, int]:
    """(context, output) that one request can always hold: in this pool, under the lane's
    prompt ceiling, inside the engine's window, and at most the lane's own pair `cap`."""
    budget = int(pool * USABLE * (1.0 - BOOT_MARGIN))
    output = min(OUTPUT_CAP, int(budget * OUTPUT_SHARE))
    context = budget - output
    if cap:                              # a native-window lane never goes above its pair
        output = min(output, cap[1])
        context = min(budget - output, cap[0])
    if ceiling > 0:                      # a per-lane prompt ceiling caps the context too
        context = min(context, max(0, ceiling - CEILING_MARGIN))
    if window > 0:                       # and the window holds the prompt and the answer
        context = min(context, max(0, window - step_margin(output) - output))
    return (context // 1000) * 1000, (output // 1000) * 1000


# The flash lane's served name: its own one-prompt ceiling applies while it serves (v6.25), and
# while the Flash FP4-Local lane serves, whose window is the flash lane's (v6.43), and the Unsloth
# GGUF lane, the same model at the same window on llama.cpp (v6.55).
FLASH_SERVED_NAMES = ("qwen3.8-flash-next", "qwen3.8-flash-next-fp4", "qwen3.8-flash-next-unsloth")


def ceiling_from_env(text: str, served=None, window: int = 0) -> int:
    """The one-prompt ceiling the proxy applies to the `served` model, out of
    `systemctl show -p Environment` output: PROMPT_CEILING_TOKENS on any lane, and
    FLASH_PROMPT_CEILING_TOKENS while the flash lane serves (v6.25), the proxy's own rule
    (lane_ceiling in keepalive-proxy.py). An unknown served model gets the flash one too,
    as the proxy does. The cockpit reads its verdict through this function.

    systemd prints every variable on one line behind a single `Environment=`
    prefix, so the FIRST variable carries that prefix and the rest do not. The
    naive startswith() missed the ceiling whenever it happened to be listed
    first, which is one template reordering away and fails silently: a flash
    lane would then get 27B-sized opencode limits and refuse a prompt
    mid-conversation, the exact failure this tool exists to prevent.
    """
    values = {}
    for part in text.split():
        part = part[len("Environment="):] if part.startswith("Environment=") else part
        for key in ("PROMPT_CEILING_TOKENS", "FLASH_PROMPT_CEILING_TOKENS"):
            if part.startswith(key + "="):
                try:
                    values[key] = int(part.split("=", 1)[1] or 0)
                except ValueError:
                    values[key] = 0
    ceiling = values.get("PROMPT_CEILING_TOKENS", 0)
    flash = values.get("FLASH_PROMPT_CEILING_TOKENS", 0)
    # the FP4-Local lane at its 1M window (FLASH_LOCAL_CONTEXT=1m, v1.45.2), and the Unsloth GGUF lane past its 262,144
    # (its YaRN, 2026-11-12), get no flash ceiling, as the proxy decides (wide_flash): their engine's window says so
    wide = served in ("qwen3.8-flash-next-fp4", "qwen3.8-flash-next-unsloth") and window > 262144
    if flash > 0 and (not served or served in FLASH_SERVED_NAMES) and not wide:
        ceiling = flash if ceiling <= 0 else min(ceiling, flash)
    return ceiling


def upstream_from_env(text: str) -> str:
    """The engine the proxy relays to, as its unit names it (install.sh's PORT=), "" when it names none: the cockpit's
    button and this command run by hand asked :30000 on a box installed on another port (found 2026-11-30)."""
    m = re.search(r"(?<![A-Za-z0-9_])UPSTREAM=(https?://[^\s\"']+)", text or "")
    return m.group(1).rstrip("/") if m else ""


def main(argv: list[str]) -> int:
    dry = "--dry-run" in argv
    restart = "--restart-agent" in argv
    # the installer's: the Agent tab's server is restarted only when a limit had to come DOWN. Limits lower than the
    # pool allows still fit, and a restart ends the turn the Agent tab is in: every update cut it, its fit raising the
    # limits a smaller pool of an earlier boot had set (the reference box, v1.44.3, 2026-11-08: 498000/166000 ->
    # 555000/185000). The server reads the higher ones at its next start
    restart_lowered = "--restart-agent-if-lowered" in argv
    env = subprocess.run(["systemctl", "show", "qwen38-keepalive.service", "-p", "Environment"],
                         capture_output=True, text=True).stdout
    base = upstream_from_env(env) or "http://127.0.0.1:30000"
    if "--engine" in argv:
        base = argv[argv.index("--engine") + 1]
    if (CONFIG_DIR / "opencode.off").exists():
        print("opencode integration is off on this box (./install.sh --no-opencode): nothing to fit")
        return 0
    try:
        info = engine_info(base)
    except Exception as e:  # noqa: BLE001
        if isinstance(e, urllib.error.HTTPError) and e.code == 404:
            # 404 on both routes (engine_info asks the second on a 404 only): an engine answers, and it is not
            # SGLang. vLLM has neither route, and this said "start one first" under a vLLM lane that served
            # (found 2026-11-10). The code stays 1: the installer and the cockpit's job read it as "not fitted"
            print(f"the engine at {base} is not SGLang (404 on /server_info and /get_server_info, as on vLLM and "
                  f"llama.cpp): a vLLM or llama.cpp lane's opencode limits are its own, set when it is loaded, and "
                  f"there is nothing to fit to its pool")
        else:
            print(f"no engine to read at {base} ({type(e).__name__}): start one first, "
                  f"the pool is only known once it has booted")
        return 1
    pool = int(info.get("max_total_num_tokens") or 0)
    served = info.get("served_model_name") or ""
    provider = LANE_MODEL.get(served)
    if not pool or not provider:
        print(f"cannot fit: pool={pool}, served model={served!r} is not one of {sorted(LANE_MODEL)}")
        return 1
    window = int(info.get("context_length") or 0)
    ceiling = ceiling_from_env(env, served, window)
    cap = cap_for(served, window)
    context, output = fit(pool, ceiling, window, cap)
    # Rounding to the kilo bottoms out at zero on an implausibly small pool, and
    # writing "context": 0 into opencode's config would break it far more loudly
    # than not writing anything. No real engine gets here (the smallest pool this
    # repo has measured is 382,706), so say so rather than invent a floor.
    if context <= 0 or output <= 0:
        print(f"cannot fit: pool {pool:,} is too small to derive usable limits "
              f"(computed context {context}, output {output}); nothing written")
        return 1
    print(f"engine: {info.get('model_path')} serving as {served}")
    print(f"pool {pool:,} tokens, usable share {USABLE:.0%}, boot margin {BOOT_MARGIN:.0%}"
          + (f", lane ceiling {ceiling:,}" if ceiling else "")
          + (f", window {window:,}" if window else "")
          + (f", lane pair {cap[0]:,}/{cap[1]:,}" if cap else ""))
    print(f"limits that fit: context {context:,}, output {output:,} "
          f"(worst case {context + output:,} of {pool:,})")
    if dry:
        print("dry run: nothing written")
        return 0
    # The compaction block is sized from the context it goes with, and install.sh sized it
    # from the table's: a context fitted smaller left it at the table's, up to 53% of the
    # new threshold instead of a quarter (found in review, 2026-09-24).
    keep = subprocess.run([str(REPO_DIR / "oc-limits.sh"), "--preserve", str(context)],
                          capture_output=True, text=True).stdout.strip()
    rc, changed, merged, lowered = 0, False, False, False
    started, rewritten = (agent_started() if restart_lowered else ""), []
    for which, target in (("artifact", CONFIG_DIR / "opencode.json"),
                          ("user", Path.home() / ".config/opencode/opencode.json"),
                          *(("user", p) for p in shadow_config())):     # it wins over the one above
        if not target.exists():
            continue
        before = (int(target.stat().st_mtime), file_sha(target))
        out = subprocess.run([sys.executable, str(REPO_DIR / "oc-merge-limits.py"), str(target),
                              provider, served, str(context), str(output)],
                             capture_output=True, text=True, env=OC_MERGE_ENV)
        said = (out.stdout or out.stderr).strip()
        print(f"  {target}: {said.splitlines()[-1] if said else 'no output'}")
        if out.returncode not in (0, 3):
            rc = out.returncode
            continue
        if out.returncode == 3:
            continue                              # this config has no entry for the lane
        merged = True
        changed = changed or "unchanged" not in said
        m = re.search(r"limits: (\d+)/(\d+) -> (\d+)/(\d+)", said)
        # a pair it did not have before ("limits: None/None -> ..."), one that came down, or the same pair said again,
        # which means another key of the block was rewritten: its input, which can only come down to the context (the
        # merge sets input to it), unseen in this line (review of v1.45.1)
        if "unchanged" not in said:
            a, b, c, d = (int(g) for g in m.groups()) if m else (0, 0, 0, 0)
            lowered = lowered or not m or c < a or d < b or (c, d) == (a, b)
        if keep.isdigit() and int(keep) > 0:
            out = subprocess.run([sys.executable, str(REPO_DIR / "oc-merge-limits.py"), str(target),
                                  "--compaction", keep], capture_output=True, text=True, env=OC_MERGE_ENV)
            said = (out.stdout or out.stderr).strip()
            print(f"  {target}: {said.splitlines()[-1] if said else 'no output'}")
            if out.returncode != 0:
                rc = out.returncode
            elif "unchanged" not in said:
                changed = True
        if file_sha(target) != before[1]:
            rewritten.append((which, target, *before))
    if rc == 0 and not merged:
        # nothing was compared, so nothing can be said about what opencode asks for
        # (it used to say "already asks for no more" here, found in review, 2026-09-24)
        print(f"no opencode config here has an entry for {provider}/{served}: nothing fitted")
    elif rc == 0 and not changed:
        print("opencode already asks for no more than this engine can serve: nothing to restart")
    elif rc == 0 and (restart or (restart_lowered and lowered)):
        print("opencode now asks for no more than this engine can serve")
        print(restart_agent())
    elif rc == 0 and restart_lowered:
        # install-agent.sh runs next and judges the server by the date of these files: it is told what was only raised
        keep_agent(rewritten, started)
        # said as it is: the server may not run, and the change may be the compaction block alone (review of v1.45.1)
        print("opencode now asks for no more than this engine can serve; the Agent tab's server, if it runs, keeps "
              "what it read at its start, which still fits: it reads the new settings at its next start")
    elif rc == 0:
        print("opencode now asks for no more than this engine can serve; "
              "restart opencode to pick the new limits up")
    if rc == 0 and changed and ((CONFIG_DIR / "pi").is_dir() or (CONFIG_DIR / "omp").is_dir()):
        # pi and omp carry the same limits, generated from the artifact just fitted
        # (docs/pi.md), on a box that asked for them once
        out = subprocess.run([sys.executable, str(REPO_DIR / "pi-gen.py"), "--config",
                              str(CONFIG_DIR / "opencode.json"), "--out", str(CONFIG_DIR)],
                             capture_output=True, text=True)
        print((out.stdout or out.stderr).strip() or "pi-gen.py said nothing")
        if out.returncode == 0:
            print("the pi and omp files follow the new limits: copy them into the agents again (docs/pi.md)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
