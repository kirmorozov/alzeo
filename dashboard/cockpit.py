#!/usr/bin/env python3
"""Alzeo cockpit: the repo's web dashboard.

Single-file stdlib backend: no pip, no venv, nothing to break. Collectors, an
SSE stream, a static UI, and a supervised action surface that runs one job at a
time: unit start/stop/restart, lane switch, cache flush, abort, smoke probe, GPU clock cap.
Belts on top of that: a real generation canary (a wedged engine still answers
/health), a host memory floor, and an NVRM allocation-refusal counter.

Run (dev):  python3 dashboard/cockpit.py
Then open http://127.0.0.1:30090 and paste the API key from
~/.config/qwen38/api-key at the login prompt.
"""
from __future__ import annotations

import base64
import calendar
import hashlib
import hmac
import concurrent.futures
import datetime
import getpass
import http.server
import importlib.util
import json
import os
import re
import pwd
import secrets
import shlex
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from collections import deque

import agent_relay as ar
import ocr_view
import engine_metrics as em
import engines as en
import experts as ex
import lifecycle as lc
import registry as rg
import recipes as rp

# ── Configuration (env-overridable, safe defaults) ──────────────────────────
HERE = Path(__file__).resolve().parent
REPO_DIR = Path(os.environ.get("COCKPIT_REPO_DIR", HERE.parent))
CONFIG_DIR = Path(os.environ.get("COCKPIT_CONFIG_DIR", Path.home() / ".config/qwen38"))
# Every unit the cockpit READS departs from here: /etc/systemd/system on a box, and wherever
# COCKPIT_SYSTEMD_DIR points a test or a local CI run (a runner has no units there; ci-local.sh
# poses an empty directory of the step's own HOME, C20, 2026-11-19). What the cockpit writes
# (the sudo install of a switched unit) stays on the real /etc/systemd/system.
SYSTEMD_DIR = Path(os.environ.get("COCKPIT_SYSTEMD_DIR", "/etc/systemd/system"))
# the address the cockpit answers on for the network; the box's own loopback beside it (ar.listen_on)
BIND = os.environ.get("COCKPIT_BIND", "127.0.0.1") or "0.0.0.0"
PORT = int(os.environ.get("COCKPIT_PORT", "30090"))
# The per-expert routing counter the flash-local lane's engine writes (dashboard/experts.py says how)
EXPERTS_FILE = os.environ.get("COCKPIT_EXPERTS_FILE", "/dev/shm/qwen38-experts.bin")


def proxy_unit_bases() -> tuple:
    """(engine, proxy): where the keepalive proxy's unit says each answers, its file then its drop-ins (systemctl edit),
    the last word of each; the defaults on a box with no such unit. PORT=, PROXY_PORT= and a certificate of the operator's
    (docs/clients.md) were followed by every unit and not here: :30000 and :30001 over plain HTTP, whatever the box was
    installed with (found 2026-11-30)."""
    unit, lines = SYSTEMD_DIR / "qwen38-keepalive.service", []
    for path in [unit, *sorted(Path(f"{unit}.d").glob("*.conf"))]:
        try:
            lines += [ln for ln in path.read_text(errors="replace").splitlines() if not ln.lstrip().startswith(("#", ";"))]
        except OSError:
            continue

    def last(pattern, default):
        return (re.findall(pattern, "\n".join(lines)) or [default])[-1]
    engine = last(r"(?<![A-Za-z0-9_])UPSTREAM=(https?://[^\s\"']+)", "http://127.0.0.1:30000").rstrip("/")
    tls = last(r"(?<![A-Za-z0-9_])QWEN38_TLS_CERT=([^\s\"']*)", "")
    return engine, f"http{'s' if tls else ''}://127.0.0.1:{last(r'keepalive-proxy.py ([0-9]+)', '30001')}"


ENGINE_BASE, PROXY_BASE = (os.environ.get(name) or base
                           for name, base in zip(("COCKPIT_ENGINE", "COCKPIT_PROXY"), proxy_unit_bases()))
# this machine's own proxy, reached on its loopback: the certificate it serves names the box, never 127.0.0.1
PROXY_TLS = {"context": ssl._create_unverified_context()} if PROXY_BASE.startswith("https:") else {}
ENGINE_PORT, PROXY_PORT = (urllib.parse.urlsplit(base).port or (443 if base.startswith("https:") else 80)
                           for base in (ENGINE_BASE, PROXY_BASE))
# Agent tab: a relay to opencode's web interface, gated by the cockpit session
# (dashboard/agent_relay.py). Port 0 = no relay, no tab content. The bind is
# "tailscale" (the tailnet address, resolved when the interface is up) or an address;
# the relay answers on the box's own loopback whatever it is.
AGENT_PORT = int(os.environ.get("COCKPIT_AGENT_PORT", "0") or 0)
AGENT_BIND = os.environ.get("COCKPIT_AGENT_BIND", "tailscale")
AGENT_UPSTREAM = os.environ.get("COCKPIT_AGENT_UPSTREAM", "http://127.0.0.1:4096")
AGENT_UNIT = "opencode-web.service"
STATIC_DIR = HERE / "static"
# The dedicated proxy-facing listener (dashboard/proxy.md): the same page and the
# same action surface, but it opens only to requests carrying the secret header the
# reverse proxy injects after its Basic-auth. Point nginx proxy manager at this port;
# the main one keeps the cookie/API-key path for the LAN. 0 = off. (The proxy's own
# port, read off its unit, is the PROXY_PORT above: DASH_PROXY_PORT is this listener's.)
DASH_PROXY_PORT = int(os.environ.get("COCKPIT_PROXY_PORT", "0") or 0)
# Temporary escape for wiring the proxy up: the listener answers without the header.
# Only ever set on purpose (the unit renders it from DASH_PROXY_OPEN), it is loudly
# logged at start, and closing it again takes DASH_PROXY_OPEN=0 and a re-run: the
# installed unit's value is kept otherwise.
PROXY_OPEN = (os.environ.get("COCKPIT_PROXY_OPEN", "") or "").strip() == "1"
# Remote access behind a reverse proxy (dashboard/proxy.md): nginx proxy manager does
# the Basic-auth and injects a header carrying this secret; a request whose header
# matches is treated as signed in, so the page opens through the proxy without a
# second login. Empty = off, which is the default and the direct-LAN path. A custom
# header is not something a cross-origin page can set (its preflight would need a CORS
# answer this server never gives), so possession of it proves the proxy let you through
# Basic-auth, which is what the session cookie proves on the direct path.
MAGIC_SECRET = os.environ.get("COCKPIT_MAGIC_SECRET", "").strip()
_MAGIC_DEFAULT = "X-Alzeo-Auth"
# RFC 7230 token: anything else could not be sent as one header, so fall back and say so
MAGIC_HEADER = os.environ.get("COCKPIT_MAGIC_HEADER", _MAGIC_DEFAULT).strip()
if MAGIC_HEADER and not re.fullmatch(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+", MAGIC_HEADER):
    print(f"cockpit: ignoring invalid COCKPIT_MAGIC_HEADER {MAGIC_HEADER!r}, using {_MAGIC_DEFAULT!r}")
    MAGIC_HEADER = _MAGIC_DEFAULT
# Where the proxy serves the cockpit and the relay publicly (https://dash.example.com,
# https://agent.example.com): CSP only, so a proxied page may frame the proxied relay.
PUBLIC_URL = os.environ.get("COCKPIT_PUBLIC_URL", "").strip().rstrip("/")
AGENT_PUBLIC_URL = os.environ.get("COCKPIT_AGENT_PUBLIC_URL", "").strip().rstrip("/")
try:
    BOX_USER = getpass.getuser()      # whose login an ssh command to this box names
except (KeyError, OSError):           # a user id with no name
    BOX_USER = "you"


def _release() -> str:
    """The release this checkout is, as CHANGELOG.md's first heading names it. A constant
    here said 1.1.2 from v1.7.2 on, in the badge, the Server header and the User-Agent of
    the update check (found in review, 2026-09-24)."""
    try:
        with open(REPO_DIR / "CHANGELOG.md", encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^## v(\d+\.\d+(?:\.\d+)?)\b", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return "unknown"


VERSION = _release()


def clone_release():
    """The release this checkout is: CHANGELOG.md's first heading, read now. The tags were
    the witness until v1.20.2, and get.sh fetched main and no tag, so a box updated by the
    one-liner kept naming the release it was first cloned at and was told an update was out
    for the release it ran (v1.19.0 on the reference box running v1.20.1, 2026-10-01). The
    tags answer only when the file names no release."""
    rel = _release()
    if rel != "unknown":
        return "v" + rel
    return run(["git", "-C", str(REPO_DIR), "describe", "--tags", "--abbrev=0"]).strip() or None


_CONFORMITY: dict = {}


def _conformity():
    """conformity.py at the root of the repo, which reads installed.json, loaded the way
    engine-inputs.py is."""
    if "mod" not in _CONFORMITY:
        spec = importlib.util.spec_from_file_location("conformity_for_cockpit", REPO_DIR / "conformity.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CONFORMITY["mod"] = mod
    return _CONFORMITY["mod"]


def release_state():
    """{installed, clone, behind_clone[, behind_clone_why]}. The release the services run is
    the one the last ./install.sh that ended well recorded in installed.json (since v1.36.0,
    2026-10-17), not the clone's: a git pull moves the CHANGELOG with no install at all, and
    the cockpit then called services up to date that were not. "before v1.36.0" on a box no
    run of v1.36.0 or later recorded. behind_clone_why: no-record, commit (the clone moved on
    since the last run) or no-start (the last run stopped before the side lanes, the proxy
    and the cockpit)."""
    clone = clone_release()
    try:
        mod = _conformity()
        rec = mod.load_record(CONFIG_DIR)[0]
        first = mod.FIRST_RELEASE
    except Exception:  # noqa: BLE001 (what cannot be read is said as unknown, never a failed panel)
        return {"installed": "unknown", "clone": clone, "behind_clone": False}
    head = run(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"]).strip() or None
    lag = mod.release_lag(rec, head)
    out = {"installed": (rec.get("release") or "unknown") if rec else "before " + first,
           "clone": clone, "behind_clone": bool(lag)}
    if lag:
        out["behind_clone_why"] = lag
        # get.sh updates a clone on its channel's branch (main or stable) with no commit of its own
        # past origin/main, and refuses any other ("not 'main' or 'stable'", "local commits not on
        # origin/main"): the banner that asks for the update gave get.sh to a box installed from a
        # worktree that holds commits of its own, which it refused (review of v1.48.0, 2026-11-13).
        # A stable clone sits at a published tag, an ancestor of origin/main, so the count past
        # origin/main stays the one read (decision 1529, 2026-11-19). Such a clone is given its own
        # installer. Read only while a banner shows, as git's other reads here. get.sh
        # also refuses a clone with a tracked file modified ("modified tracked files"; untracked ones it keeps), which
        # its own installer installs as it is (independent review of v1.48.1).
        branch = run(["git", "-C", str(REPO_DIR), "symbolic-ref", "-q", "--short", "HEAD"]).strip()
        ahead = run(["git", "-C", str(REPO_DIR), "rev-list", "--count", "origin/main..HEAD"]).strip()
        edited = run(["git", "-C", str(REPO_DIR), "status", "--porcelain", "--untracked-files=no"]).strip()
        if head and (branch not in ("main", "stable") or (ahead.isdigit() and int(ahead) > 0) or edited):
            out["clone_local"] = True
    # the same release on both sides said nothing of what moved ("the services run v1.40.4, the clone
    # is v1.40.4", Hasan's capture, 2026-10-29): the two commits, and the clone's past the recorded one
    # when git still knows it. A recorded value that is no hash (or no string) never reaches git's argv. Only
    # for the same release on both sides, the one case the banner shows them: this runs at each collect, and
    # the git calls ran for nothing on a box whose clone names another release (review, 2026-10-30).
    was = (rec or {}).get("commit") or ""
    if (lag == "commit" and head and rec.get("release") == clone and isinstance(was, str)
            and re.fullmatch(r"[0-9a-f]{7,40}", was)):
        out["installed_commit"], out["clone_commit"] = was[:7], head[:7]
        # "past it" only for a clone that descends from the recorded commit: one reset to an older commit, or
        # whose history was rewritten, has commits the recorded one lacks without being past it (review, 2026-10-30)
        if run(["git", "-C", str(REPO_DIR), "merge-base", was, head]).strip().startswith(was):
            span = f"{was}..{head}"
            log = run(["git", "-C", str(REPO_DIR), "log", "-n", "5", "--format=%h %s", span], errors="replace").splitlines()
            count = run(["git", "-C", str(REPO_DIR), "rev-list", "--count", span]).strip()
            if log and count.isdigit():
                out["commits"], out["commits_count"] = [ln[:160] for ln in log], int(count)
    return out


def channel():
    """The update channel this box follows (get.sh, decision 1529): stable, the latest published
    release, or edge, main. The file is get.sh's own (~/.config/qwen38/channel); anything it
    cannot read or does not recognize is stable, which is also the default when it never wrote
    one. Read at each config build: a switch of channel is reflected without a restart."""
    try:
        c = (CONFIG_DIR / "channel").read_text(encoding="utf-8").strip()
    except OSError:
        return "stable"
    return c if c in ("stable", "edge") else "stable"


def installed_release():
    """The release the services run (release_state)."""
    return release_state()["installed"]


def install_running():
    """The ./install.sh running on this box now, from the file it keeps while it lasts
    (lanes.sh, run_mark: CONFIG_DIR/install-running.<pid>.json): {started, to} while that very
    process lives (the same pid with the same start time, so a pid used again is not it), else
    None; of two runs at once, the one that started first. The banners that ask to run the
    installer wait for it (an ASUS Ascent GX10, 2026-10-21: an update of 1 h 45 under the banner
    that asked for it)."""
    live = []
    for f in CONFIG_DIR.glob("install-running.*.json"):
        try:
            mark = json.loads(f.read_text())
            stat = (Path("/proc") / str(int(mark["pid"])) / "stat").read_text()
            if stat[stat.rindex(")") + 2:].split()[19] == str(mark["start"]):
                live.append({"started": int(mark["started"]), "to": mark.get("to")})
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    return min(live, key=lambda r: r["started"]) if live else None


# Dry run: every mutating action and every automatic belt is logged, audited and
# shown exactly as usual, but nothing is executed. This is how the click-storm test
# (tests/monkey-check.mjs) exercises the whole UI against a second cockpit instance.
DRY_RUN = os.environ.get("COCKPIT_DRY_RUN", "0") == "1"

# Fields from get_server_info that must never reach a browser.
MASKED_FIELDS = {"api_key", "admin_api_key"}

UNITS = ("qwen38-sglang.service", "qwen38-flash.service", "qwen38-image.service",
         "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service",
         "qwen38-nemotron-super.service", "qwen38-flash-local.service", "qwen38-ornith-122b.service",
         "qwen38-flash-unsloth.service", "qwen38-image-h3.service", "qwen38-transcribe.service",
         "qwen38-lfm25.service", "qwen38-lfm3.service", "qwen38-inkling.service", "qwen38-qwen4-35b.service",
         "qwen38-embed.service", "qwen38-clipstral.service", "qwen38-ocr.service", "qwen38-keepalive.service")
# The speech lane (install-speech.sh): Qwen3-ASR and Kokoro on the CPU, beside whichever engine serves. It is
# none of the engines that take the GPU in turn (lifecycle.ENGINE_UNITS, UNITS above): no Load, no boot to
# follow, no restart owed by an engine's inputs. The page shows it since v1.58.0 and starts or stops its unit.
SPEECH_UNIT = "qwen38-speech.service"
COCKPIT_UNIT = "qwen38-dashboard.service"           # this cockpit's own, whose journal Settings sends to
JOURNAL_UNITS = UNITS + (AGENT_UNIT, SPEECH_UNIT, COCKPIT_UNIT)   # what the Logs tab may read (UNITS carries the image, video, Kolibri and Nemotron lanes)
# The SGLang engines' containers: what their scheduler lines and their abort contract
# are read from (the Liquid AI LFM2.5 24B-A2B lane's too, SGLang on the 27B's image, the Inkling 2 Mini and Qwen4
# 35B-A3B lanes', SGLang each on its own, and the OCR lane's, SGLang 1.0.0 on the GPU beside the lane that serves). The Kolibri and
# Nemotron lanes' vLLM writes neither, so they are only in CONTAINERS, the list the
# Logs tab, the diagnostics bundle and the container stats read.
SGL_CONTAINERS = ("qwen38-sglang", "qwen38-flash", "qwen38-lfm25", "qwen38-inkling", "qwen38-qwen4-35b", "qwen38-ocr")
# The OCR lane's engine runs BESIDE the lane that serves: its stacks are dumped with the others (pyspy-scheduler.sh), but
# the serving lane's readouts (decode telemetry, the zombie guard) read only the text lanes' containers. With a vLLM or
# llama.cpp lane serving and the OCR lane beside it, they took the OCR engine for the serving one and showed its figures
# as that lane's (review of v1.62, 2026-12-04).
SGL_TEXT_CONTAINERS = tuple(c for c in SGL_CONTAINERS if c != "qwen38-ocr")
CONTAINERS = SGL_CONTAINERS + ("qwen38-kolibri", "qwen38-nemotron", "qwen38-nemotron-super", "qwen38-flash-local",
                               "qwen38-ornith-122b", "qwen38-flash-unsloth", "qwen38-transcribe", "qwen38-lfm3",
                               "qwen38-embed", "qwen38-clipstral")

UNIT2CONT = {"qwen38-sglang.service": "qwen38-sglang",
             "qwen38-flash.service": "qwen38-flash",
             "qwen38-kolibri.service": "qwen38-kolibri",
             "qwen38-nemotron.service": "qwen38-nemotron",
             "qwen38-nemotron-super.service": "qwen38-nemotron-super",
             "qwen38-flash-local.service": "qwen38-flash-local",
             "qwen38-ornith-122b.service": "qwen38-ornith-122b",
             "qwen38-flash-unsloth.service": "qwen38-flash-unsloth",
             "qwen38-transcribe.service": "qwen38-transcribe",
             "qwen38-lfm25.service": "qwen38-lfm25",
             "qwen38-lfm3.service": "qwen38-lfm3",
             "qwen38-inkling.service": "qwen38-inkling",
             "qwen38-qwen4-35b.service": "qwen38-qwen4-35b",
             "qwen38-embed.service": "qwen38-embed",
             "qwen38-clipstral.service": "qwen38-clipstral",
             "qwen38-ocr.service": "qwen38-ocr"}
HISTORY_FILE_NAME = "cockpit-history.json"

EVENTS: deque = deque(maxlen=200)
EVENTS_LOCK = threading.Lock()
LIFE: dict = {"states": {}, "enter": {}, "witnessed": {}}
LIFE_LOCK = threading.Lock()


EVENTS_FILE_NAME = "cockpit-events.jsonl"


# One phrase per action. The params dict is the wire format; printing it at a
# reader ("unit started ({'verb': 'start', ...})") is not an event line.
def job_phrase(action: str, params: dict) -> str:
    p = params or {}
    if action == "unit":
        return f"{p.get('verb', 'act on')} {str(p.get('unit', '')).replace('.service', '')}"
    if action == "switch":
        return f"switch the served target to {p.get('target', '')}"
    if action == "flush_cache":
        return "flush the radix cache"
    if action == "abort_all":
        return "abort every generation in flight"
    if action == "smoke":
        return "smoke probe through the proxy"
    if action == "diag_bundle":
        return "write a diagnostics bundle"
    if action == "fit_opencode":
        return "fit the opencode limits to this engine"
    if action == "delete_strays":
        return "delete the stray revisions from the model caches"
    if action == "apply_pending":
        return f"put in place the update {p.get('unit', '')} waited for"
    if action == "speech_boot":
        return "start the speech lane with the box" if p.get("verb") == "enable" else "no longer start the speech lane with the box"
    if action == "boot_off":
        return f"no longer start {str(p.get('unit', '')).replace('.service', '')} with the box"
    if action == "delete_runtime":
        return f"delete the {RUNTIME_LABEL.get(p.get('item'), p.get('item', ''))}"
    if action == "delete_image":
        return f"delete the engine image {p.get('image', '')}"
    if action == "delete_repo":
        return f"delete {p.get('repo', '')} from the model cache"
    if action == "fetch":
        return f"download the {p.get('target', '')} checkpoint"
    if action == "clients":
        return f"set the clients for {p.get('target', '')}'s window"
    if action == "prepare":
        t = p.get("target", "")
        lane = target_lane(t) if t else ""
        return f"build the {lane} lane's runtime" + (f" for {t}" if lane in ("flash", "27b") else "")
    if action == "gpu_clock" and p.get("cap") in GPU_CLOCK_CAPS:
        return "lift the GPU clock cap" if p["cap"] == "none" else f"cap the GPU clock at {gpu_clock_mhz(p['cap'])}"
    return action + (" " + ", ".join(f"{k} {v}" for k, v in p.items()) if p else "")


# The cockpit imports recipes.py and its own module once, at start. A repo that
# is updated underneath a running process therefore serves NEW html from disk
# against OLD python in memory: on 2026-09-08 that meant a target the selector
# offered and the action layer refused, which is a button that errors. install.sh
# now restarts this unit, but a plain `git pull` does not, so the process watches
# its own sources and says so instead of lying quietly.
# The page is several scripts since the rebuild (2026-09-29): every one of them counts,
# found on disk rather than listed, so a script added later is watched too. Each module of its own
# this file imports is in it: engine_metrics.py was not, and a change to it alone left the old code
# running unsaid (found adding engines.py, 2026-11-08).
CODE_FILES = ("cockpit.py", "recipes.py", "lifecycle.py", "registry.py", "experts.py",
              "agent_relay.py", "engine_metrics.py", "engines.py", "ocr_view.py", "static/index.html") + tuple(
    "static/js/" + p.name for p in sorted((HERE / "static" / "js").glob("*.js")))


# The repo's modules this process loads once are its code too: engine-inputs.py (stale_engines),
# oc-fit-limits.py and oc-merge-limits.py (the opencode limits), conformity.py (the release
# installed, and the box against what its clone recommends), boxmem.py (the box's class and name),
# lane_registry.py (which lanes are installed on demand, the cockpit's guard of their cards).
# A change to one of them alone left the cockpit running the old code, and nothing said so (found
# in review, 2026-10-17).
REPO_CODE_FILES = ("engine-inputs.py", "oc-fit-limits.py", "oc-merge-limits.py", "oc-permissions.py", "conformity.py",
                   "boxmem.py", "lane_registry.py")


def code_fingerprint() -> dict:
    """{name: "mtime:size"} for the files this process's behaviour comes from."""
    out = {}
    here = Path(__file__).resolve().parent
    for name in CODE_FILES + REPO_CODE_FILES:
        try:
            st = ((REPO_DIR if name in REPO_CODE_FILES else here) / name).stat()
            out[name] = f"{int(st.st_mtime)}:{st.st_size}"
        except OSError:
            out[name] = "missing"
    return out


CODE_AT_START = code_fingerprint()


def code_is_stale() -> list:
    """Which of this process's sources changed on disk since it started."""
    now = code_fingerprint()
    return sorted(n for n, v in now.items() if CODE_AT_START.get(n) != v)


# The bytes past which a journal becomes its .1, in the place of the one before: they were only ever added to, and the
# events read whole at every start (1.4 MB after ten weeks on the reference box, 2026-11-30). The audit log is the
# long-term record: 5 MB, twice, are years of it.
EVENTS_BOUND, AUDIT_BOUND = 2_000_000, 5_000_000
JOURNAL_LOCK = threading.Lock()


def append_journal(path: Path, entry: dict, bound: int):
    line = json.dumps(entry) + "\n"
    with JOURNAL_LOCK:      # two threads that both found it past its bound: the second put the new file over the old one
        try:
            if path.stat().st_size > bound:
                os.replace(path, path.with_name(path.name + ".1"))
        except OSError:
            pass
        try:
            with open(path, "a") as f:
                f.write(line)
        except OSError:
            pass


def add_event(kind: str, msg: str):
    ev = {"ts": time.time(), "kind": kind, "msg": msg[:300]}
    with EVENTS_LOCK:
        EVENTS.append(ev)
    # the timeline survives cockpit restarts (append-only, bounded read)
    append_journal(CONFIG_DIR / EVENTS_FILE_NAME, ev, EVENTS_BOUND)


def load_events():
    lines: list[str] = []
    for name in (EVENTS_FILE_NAME, EVENTS_FILE_NAME + ".1"):     # the one before, when this one has just begun
        try:
            if len(lines) < 100:
                lines = (CONFIG_DIR / name).read_text().splitlines()[len(lines) - 100:] + lines
        except OSError:
            pass
    with EVENTS_LOCK:
        for ln in lines:
            try:
                EVENTS.append(json.loads(ln))
            except json.JSONDecodeError:
                pass


def load_history() -> dict:
    try:
        return json.loads((CONFIG_DIR / HISTORY_FILE_NAME).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_history(h: dict):
    try:
        tmp = CONFIG_DIR / (HISTORY_FILE_NAME + ".tmp")
        tmp.write_text(json.dumps(h))
        tmp.replace(CONFIG_DIR / HISTORY_FILE_NAME)
    except OSError:
        pass


def api_key() -> str:
    try:
        return (CONFIG_DIR / "api-key").read_text().strip()
    except OSError:
        return ""


class Ran(str):
    """run()'s answer: the text, and .ok, True when the command ran to a zero exit. The text
    alone is "" on a timeout, and a git status that timed out read as a clean checkout, a
    docker inspect that did as a container without the request-id override (found in
    review, 2026-09-24): a reader that must not take that for a fact checks .ok. And .rc,
    its exit code, None when it did not run to an end (a timeout, a command that could not start)."""
    ok = True
    rc = None


def run(argv: list[str], timeout: float = 5.0, merge_err: bool = False, errors: str = "strict") -> str:
    """Fixed-argv runner: never a shell, never client input.

    merge_err folds stderr into the result: docker logs streams the
    container's stderr (where SGLang actually speaks) to its own stderr,
    so every docker-logs reader MUST pass merge_err=True (field bug: the
    stage parser and decode telemetry read empty stdout for a night).
    errors="replace" for text a user wrote that may not be UTF-8: a commit subject that names
    an encoding it does not hold reaches git log's output as its bytes, and read strictly it
    took the whole update panel down (review, 2026-10-30).
    """
    try:
        if merge_err:
            out = subprocess.run(argv, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors=errors,
                                 timeout=timeout)
        else:
            out = subprocess.run(argv, capture_output=True, text=True, errors=errors,
                                 timeout=timeout)
        ran = Ran(out.stdout)
        ran.ok = out.returncode == 0
        ran.rc = out.returncode
        return ran
    except (OSError, subprocess.TimeoutExpired):
        ran = Ran("")
        ran.ok = False
        return ran


def answered(text) -> bool:
    """Did the command behind this run() answer? A stub's plain str counts as one."""
    return getattr(text, "ok", True)


def http_json(url: str, timeout: float = 4.0):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key()}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# The engine's current routes, and the deprecated ones only on an engine that answers 404 to
# the current. SGLang logs a deprecation warning for every call of /get_load and
# /get_server_info, on the 27B image and the flash image alike, and says both will go: this
# cockpit asks /get_load every second, 597 warnings in 10 minutes of the 27B's journal on
# the reference box (2026-09-23). A route that failed to connect is asked afresh, since
# the engine behind the port may have changed with a lane switch.
CURRENT_ROUTES = {"load": "/v1/loads?include=core", "info": "/server_info"}
LEGACY_ROUTES = {"load": "/get_load", "info": "/get_server_info"}
ENGINE_ROUTES = dict(CURRENT_ROUTES)


def engine_json(kind: str, timeout: float):
    path = ENGINE_ROUTES[kind]
    try:
        return path, http_json(ENGINE_BASE + path, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code != 404 or path == LEGACY_ROUTES[kind]:
            raise
    except urllib.error.URLError:
        ENGINE_ROUTES[kind] = CURRENT_ROUTES[kind]
        raise
    ENGINE_ROUTES[kind] = LEGACY_ROUTES[kind]
    return ENGINE_ROUTES[kind], http_json(ENGINE_BASE + ENGINE_ROUTES[kind], timeout=timeout)


def engine_load(timeout: float = 3.0):
    """The engine's load in the /get_load shape the rest of this cockpit and its page read,
    projected from /v1/loads the way SGLang's own /get_load shim does it."""
    path, d = engine_json("load", timeout)
    if path == LEGACY_ROUTES["load"]:
        return d
    rows = []
    for r in (d or {}).get("loads") or []:
        running, waiting = int(r.get("num_running_reqs") or 0), int(r.get("num_waiting_reqs") or 0)
        total, used = int(r.get("num_total_tokens") or 0), int(r.get("num_used_tokens") or 0)
        rows.append({"dp_rank": r.get("dp_rank", 0), "num_reqs": running + waiting,
                     "num_waiting_reqs": waiting, "num_tokens": total, "num_used_tokens": used,
                     "num_pending_tokens": total - used})
    return rows


def engine_server_info(timeout: float):
    return engine_json("info", timeout)[1]


# ── Collectors ───────────────────────────────────────────────────────────────
# Each returns a plain dict and NEVER raises: failures become {"error": ...}
# so one broken source never darkens the rest of the cockpit.

def guard(fn):
    def inner(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 (isolation by design)
            return {"error": f"{type(e).__name__}: {e}"}
    return inner


class CpuTracker:
    def __init__(self):
        self.prev: dict[str, tuple[int, int]] = {}

    def sample(self):
        rows = {}
        for line in Path("/proc/stat").read_text().splitlines():
            if not line.startswith("cpu"):
                break
            parts = line.split()
            name = parts[0]
            vals = [int(x) for x in parts[1:]]
            idle = vals[3] + vals[4]
            total = sum(vals)
            p_total, p_idle = self.prev.get(name, (total, idle))
            dt, di = total - p_total, idle - p_idle
            rows[name] = round(100.0 * (dt - di) / dt, 1) if dt > 0 else 0.0
            self.prev[name] = (total, idle)
        return rows


CPU = CpuTracker()


_BOX: dict = {}


def box_info():
    """{cls, name, fits, targets}: the box's memory class (128, 64 or None) and the name its maker
    sells it under, as boxmem.py at the root of the repo reads them (loaded the way conformity.py
    is), the lanes' units that fit it, and the switch's targets that do (the 27B's FP8 ones are
    not a 64 GB box's: the page offered them, found in review, 2026-10-23). Read once: none of it
    changes while the cockpit runs."""
    if "info" not in _BOX:
        try:
            spec = importlib.util.spec_from_file_location("boxmem_for_cockpit", REPO_DIR / "boxmem.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cls = mod.mem_class()
            _BOX["info"] = {"cls": cls, "name": mod.machine()["name"],
                            "fits": sorted(u for lane, u in UNIT_OF_LANE.items() if mod.fits(lane, cls)),
                            "targets": sorted(t for t in mod.TARGETS if mod.target_fits(t, cls))}
        except Exception:  # noqa: BLE001 (a box that cannot be read is said as unknown, never a failed panel)
            _BOX["info"] = {"cls": None, "name": None, "fits": None, "targets": None}
    return _BOX["info"]


# The caches the lanes read their models from, read again once a minute: this collector runs every second, and their
# units, which name them, change at an install. Now said 128 GiB free of the home while the models' own disk had 2 left
# (audit of 2026-11-30).
_MODEL_CACHES: dict = {"at": 0.0, "paths": []}


def model_caches() -> list[str]:
    if time.time() - _MODEL_CACHES["at"] > 60:
        try:
            _MODEL_CACHES["paths"] = lane_caches()
        except Exception:                                   # noqa: BLE001 (a unit it cannot read costs the disk's row, never the machine's)
            _MODEL_CACHES["paths"] = []
        _MODEL_CACHES["at"] = time.time()
    return _MODEL_CACHES["paths"]


@guard
def collect_machine():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Cached", "Dirty"):
            mem[k] = int(v.strip().split()[0]) * 1024
    load1, load5, load15 = os.getloadavg()
    disks = {}
    for label, path in (("home", str(Path.home())), ("docker", "/var/lib/docker"), *(("models", c) for c in model_caches())):
        try:
            st = os.statvfs(path)
        except OSError:
            continue
        d = {"total": st.f_frsize * st.f_blocks, "free": st.f_frsize * st.f_bavail}
        # several caches: the one nearest to full is the one a download would fill
        if label not in disks or d["free"] < disks[label]["free"]:
            disks[label] = d
    return {"node_id": "local", "mem": mem, "cpu_pct": CPU.sample(),
            "load": [load1, load5, load15], "disks": disks, "box": box_info(), "ts": time.time()}


# ── The GPU clock cap (decision of 2026-11-11) ─────────────────────────────────
# A ceiling on the GPU's clock, set from the Machine view: none (the factory setting, the default),
# 2,400, 2,200 or 2,000 MHz. On the reference box (2026-11-11, the Qwen3.8 Flash-Next FP4-Local lane,
# 4 streams, the same 48 answers of 1,200 tokens at each cap) 2,400 MHz gave 105.87 tok/s for 35.9 W
# of GPU and 90.2 °C at the box's hottest zone, against 105.74 tok/s, 46.6 W and 92.6 °C with no cap, and
# 2,000 MHz 103.15 tok/s for 22.8 W and 84.4 °C (docs/cockpit.md has the whole table). nvidia-smi sets
# it (-lgc 0,<MHz>: no floor, that ceiling) and lifts it (-rgc), each through its exact line of
# sudoers-cockpit.template, and a reboot loses it: the cockpit keeps the choice in CONFIG_DIR and sets
# it again at its start, which is at boot (gpu_clock_at_start), or it would say a cap that is gone.
NVIDIA_SMI = "/usr/bin/nvidia-smi"          # the path the sudoers lines name, the one the calls run
GPU_CLOCK_ARGV = {"none": ["sudo", "-n", NVIDIA_SMI, "-rgc"],
                  "2400": ["sudo", "-n", NVIDIA_SMI, "-lgc", "0,2400"],
                  "2200": ["sudo", "-n", NVIDIA_SMI, "-lgc", "0,2200"],
                  "2000": ["sudo", "-n", NVIDIA_SMI, "-lgc", "0,2000"]}
GPU_CLOCK_CAPS = tuple(GPU_CLOCK_ARGV)       # the only values the action takes
GPU_CLOCK_FILE = CONFIG_DIR / "cockpit-gpu-clock.json"
GPU_CLOCK_TIMEOUT_S = 20                     # nvidia-smi answers in well under a second on the reference box
# What this cockpit did with the cap since it started: set, the cap it set last and that holds as far as
# it knows ("none" once lifted; None while it set nothing), at and origin (ui, boot) when and from where;
# tried, error and said, its last attempt (error None when it held). Written by the gpu_clock job alone.
GPU_CLOCK: dict = {"set": None, "at": None, "origin": None, "tried": None, "error": None, "said": None}
GPU_CLOCK_LOCK = threading.Lock()


def gpu_clock_kept():
    """(the cap kept for the cockpit's next start, what is wrong with its file or None): "none" with no
    file. A file that names no cap the cockpit offers (edited by hand, cut short) keeps nothing, and says
    so: the cockpit never sets a clock it does not offer."""
    try:
        raw = GPU_CLOCK_FILE.read_text(errors="replace")
    except FileNotFoundError:
        return "none", None
    except OSError as e:
        return "none", f"it cannot be read ({e.strerror or e})"
    try:
        cap = json.loads(raw).get("cap")
    except (ValueError, AttributeError, RecursionError):
        cap = None
    if isinstance(cap, str) and cap in GPU_CLOCK_CAPS:
        return cap, None
    return "none", "it names no cap the cockpit offers"


def gpu_clock_keep(cap: str):
    """Keep the cap for the cockpit's next start, or forget it when it is none (the file goes): None when
    done, else why not. One temp file, then one rename, as the recovery marks are written."""
    tmp = GPU_CLOCK_FILE.with_name(GPU_CLOCK_FILE.name + ".tmp")
    try:
        if cap == "none":
            GPU_CLOCK_FILE.unlink(missing_ok=True)
        else:
            tmp.write_text(json.dumps({"cap": cap}) + "\n")
            os.replace(tmp, GPU_CLOCK_FILE)
        return None
    except OSError as e:
        try:
            tmp.unlink()
        except OSError:
            pass
        return e.strerror or str(e)


def gpu_clock_mhz(cap: str) -> str:
    return "no cap" if cap == "none" else f"{int(cap):,} MHz"


def gpu_clock_run(cap: str):
    """Run the cap's exact argv: (ok, what failed or None, the sentence that says it, the lines sudo and
    nvidia-smi wrote, the call's exit code or None when it did not run to an end). What failed: absent (no
    nvidia-smi where the sudoers lines name it), sudo (sudo refused: its last line is its own, "sudo: ...",
    in the box's language), failed (nvidia-smi's own refusal, or a call that said nothing), timeout (no
    answer within GPU_CLOCK_TIMEOUT_S: the cockpit stops waiting and its sudo ends, but the nvidia-smi it
    started runs as root, which the cockpit cannot signal, and may still set or lift the cap after that)."""
    if not os.access(NVIDIA_SMI, os.X_OK):
        return False, "absent", f"this machine has no {NVIDIA_SMI}: the cockpit cannot cap its GPU clock", [], None
    t0 = time.monotonic()
    out = run(GPU_CLOCK_ARGV[cap], timeout=GPU_CLOCK_TIMEOUT_S, merge_err=True, errors="replace")
    lines = [ln.rstrip() for ln in str(out).splitlines() if ln.strip()]
    rc = getattr(out, "rc", None)
    # nvidia-smi can refuse and exit 0: "Setting locked GPU clocks is not supported for GPU ...", then "Treating as warning
    # and moving on." (both in its 595 binary; it fails on a warning with -eow alone), which read as a cap that holds
    refused = next((ln for ln in lines if "is not supported" in ln), None)
    if answered(out) and not refused:
        return True, None, ("GPU clock cap lifted: the GPU runs at its own clocks" if cap == "none"
                            else f"GPU clock capped at {gpu_clock_mhz(cap)}"), lines, rc
    if lines and lines[-1].startswith("sudo:"):
        return False, "sudo", ("sudo refused the call: the cockpit's sudoers allowlist on this box has no line for it "
                               f"yet, which the cockpit's installer writes (cd {REPO_DIR} && "
                               "./dashboard/install-dashboard.sh)"), lines, rc
    if lines:
        # its reason, not the warning it adds after it (after every -lgc on the reference box, 2026-11-11:
        # "Warning: persistence mode is disabled on device ...")
        said = refused or next((ln for ln in reversed(lines) if not ln.startswith("Warning:")), lines[-1])
        return False, "failed", f"nvidia-smi refused: {said[:200]}", lines, rc
    # nothing said: the deadline (no exit code), or a call that could not even start, or one that ended silent
    if rc is None and time.monotonic() - t0 >= GPU_CLOCK_TIMEOUT_S * 0.9:
        return False, "timeout", (f"nvidia-smi did not answer within {GPU_CLOCK_TIMEOUT_S} s and may still run, "
                                  "so the cap in effect is not known"), lines, rc
    return False, "failed", "sudo or nvidia-smi failed and said nothing", lines, rc


def gpu_clock_state(mhz) -> dict:
    """What the Machine view says of the cap: the clock nvidia-smi reads (MHz, None when unread), which can lag behind
    a change of cap (still the old one 2 s after it on the reference box), then follows the cap within a minute, the
    GPU idle included (on the reference box, 2026-11-11, an idle GPU read 2,502 MHz two seconds after a cap of 2,000
    was set, and 1,989 just after it was lifted; 51 to 111 s after a change, at rest, it read each cap, 1,989 MHz
    under 2,000, and 2,411 MHz 51 s after the cap was lifted), whether this machine has the nvidia-smi the
    sudoers lines name, the cap kept for the cockpit's next start, and what this cockpit last did with it
    (GPU_CLOCK)."""
    kept, bad = gpu_clock_kept()
    with GPU_CLOCK_LOCK:
        last = dict(GPU_CLOCK)
    return {"mhz": mhz, "nvidia_smi": os.access(NVIDIA_SMI, os.X_OK), "kept": kept, "kept_bad": bad, **last}


# under this, a GB10's GPU is at rest whatever its clock: 4 to 13 W idle, 17 with its clock stuck high, 60 to 90 at work
GPU_REST_W = 25.0


# What nvidia-smi is asked, in one call: the four first, then what the driver says limits the clock, its version and the
# GPU's maximum clock. An nvidia-smi that has no such field refuses the whole query, power and temperature with it: the
# four are then asked alone for as long as this cockpit runs.
GPU_FIELDS = "power.draw,temperature.gpu,clocks.current.graphics,utilization.gpu"
GPU_MORE_FIELDS = ",clocks_event_reasons.active,driver_version,clocks.max.graphics"
GPU_QUERY = {"more": True}
NVIDIA_MODULE_VERSION = Path("/sys/module/nvidia/version")     # the driver loaded, when nvidia-smi does not say
GPU_READS: deque = deque(maxlen=60)          # the last 3 minutes of reads, for a clock held low (lc.gpu_held)
GPU_BUSY: dict = {"unit": None, "what": None, "since": None}


def mono() -> float:
    return time.monotonic()


def _smi_num(txt: str) -> float | None:
    """A number nvidia-smi printed, None for "[N/A]" or anything else that is none."""
    try:
        v = float(txt)
    except ValueError:
        return None
    return v if abs(v) < 1e6 else None


def _smi_mhz(txt: str) -> int | None:
    return int(txt) if txt.isascii() and txt.isdigit() and len(txt) <= 5 else None


def smi_query() -> tuple[list[str], str | None]:
    """(the values of one nvidia-smi query, "" for one it did not give; why it did not answer, in its own words, or
    None)."""
    while True:
        q = run(["nvidia-smi", "--query-gpu=" + GPU_FIELDS + (GPU_MORE_FIELDS if GPU_QUERY["more"] else ""),
                 "--format=csv,noheader,nounits"])
        if not answered(q) and GPU_QUERY["more"] and "not a valid field" in q:
            GPU_QUERY["more"] = False
            continue
        break
    said = q.strip().splitlines()[0].strip() if q.strip() else ""
    if not answered(q):
        return [""] * 7, said[:160] or "no answer"
    return ([v.strip() for v in said.split(", ")] + [""] * 7)[:7], None


def nvidia_driver(said: str = "") -> str | None:
    """The NVIDIA driver's version: what nvidia-smi said, else the loaded module's own file."""
    if re.fullmatch(r"\d+(\.\d+)+", said or ""):
        return said
    try:
        txt = NVIDIA_MODULE_VERSION.read_text().strip()
    except OSError:
        return None
    return txt if re.fullmatch(r"\d+(\.\d+)+", txt) else None


def gpu_busy(now: float) -> tuple:
    """(unit, "loading" or "serving", since when) of the lane the GPU works for, (None, None, None) with none: loading
    from its weights on (a container that starts holds no CUDA context yet), serving once it answers."""
    with LIFE_LOCK:
        states = dict(LIFE.get("states") or {})
    unit, what = None, None
    for u in lc.ENGINE_UNITS:
        st = states.get(u)
        if st in lc.TRANSITIONAL and st not in ("starting", "stopping"):
            unit, what = u, "loading"
            break
        if st in ("ready", "degraded", "wedged"):
            unit, what = u, "serving"
    if (GPU_BUSY["unit"], GPU_BUSY["what"]) != (unit, what):
        GPU_BUSY.update(unit=unit, what=what, since=now if unit else None)
    return unit, what, GPU_BUSY["since"]


@guard
def collect_gpu():
    # GB10 traps (measured): memory.used/total report [N/A]; utilization.gpu can
    # freeze stale. Power draw, temperature and compute-apps are trustworthy.
    # The graphics clock rides the same query (the cap's panel says it), read as a whole number of MHz or
    # not at all: "[N/A]" or anything else is no reading, and power and temperature stay as they were.
    (power, temp, mhz, use, mask, version, top), smi = smi_query()
    # None when nvidia-smi did not answer: an empty list is a GPU with nothing on it, and the
    # page said "No process on the GPU" of a query that timed out (found 2026-10-02)
    apps = run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"])
    procs = [] if answered(apps) else None
    for line in apps.splitlines() if procs is not None else []:
        pid, memtxt = [x.strip() for x in line.split(",")][:2]
        name = ""
        try:
            name = Path(f"/proc/{pid}/comm").read_text().strip()
        except OSError:
            pass
        procs.append({"pid": int(pid), "mem": memtxt, "name": name})
    watts = _smi_num(power)
    use = int(use) if use.isascii() and use.isdigit() and int(use) <= 100 else None
    # The frozen reading (96 % for good at 17 W, the process that caused it gone, 2026-08-04): with no process on the
    # GPU and the power of one at rest, nothing uses it.
    if use and procs == [] and watts is not None and watts < GPU_REST_W:
        use = 0
    now, mhz, top = mono(), _smi_mhz(mhz), _smi_mhz(top)
    reasons = int(mask, 16) if re.fullmatch(r"0x[0-9a-fA-F]{1,16}", mask) else None
    GPU_READS.append({"t": now, "mhz": mhz, "max_mhz": top, "watts": watts, "use": use, "reasons": reasons})
    unit, what, since = gpu_busy(now)
    held = lc.gpu_held(list(GPU_READS), now, busy=what, since=since)
    resting = what != "loading" and (use or 0) <= lc.STILL_USE_PCT and (watts or 0.0) < GPU_REST_W
    return {"node_id": "local", "power_w": watts, "use_pct": use, "temp_c": _smi_num(temp), "procs": procs, "smi": smi,
            # what limits the clock, in words, and the clock held low while a lane loads or serves (lc.gpu_held)
            "driver": nvidia_driver(version), "kernel": os.uname().release, "max_mhz": top,
            "limits": None if reasons is None else lc.clock_limits(reasons, resting),
            "held": {**held, "unit": unit, "doing": what, "limits": lc.clock_reasons(held["reasons"])} if held else None,
            "clock": gpu_clock_state(mhz)}


@guard
def collect_units():
    out = {}
    for u in UNITS:
        raw = run(["systemctl", "show", u, "-p",
                   "ActiveState,SubState,UnitFileState,ExecMainStartTimestamp"])
        d = dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)
        out[u] = {"active": d.get("ActiveState", "?"),
                  "sub": d.get("SubState", "?"),
                  "enabled": d.get("UnitFileState", "?"),
                  "since": d.get("ExecMainStartTimestamp", "")}
    return {"node_id": "local", "units": out}


@guard
def collect_containers():
    # docker stats errors out wholesale if ANY named container is absent, so
    # ask for everything and filter (first real bug the cockpit caught itself).
    rows = {}
    fmt = "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}"
    for line in run(["docker", "stats", "--no-stream", "--format", fmt],
                    timeout=8).splitlines():
        name, cpu, memu = (line.split("|") + ["", ""])[:3]
        if name in CONTAINERS:
            rows[name] = {"cpu": cpu, "mem": memu}
    # which image each serving container actually runs: a lane can be started outside
    # systemd (by hand, or by an older unit), and then the tag is the only way to know
    # what is really serving (field case 2026-08-31).
    for line in run(["docker", "ps", "--format", "{{.Names}}|{{.Image}}|{{.Status}}"],
                    timeout=8).splitlines():
        name, image, status = (line.split("|") + ["", ""])[:3]
        if name in CONTAINERS:
            rows.setdefault(name, {}).update(image=image, status=status)
    return {"node_id": "local", "containers": rows}


MEM_FLOOR_GIB = float(os.environ.get("COCKPIT_MEM_FLOOR_GIB", "3.0"))
MEM_FLOOR = {"last_abort": None, "aborts": 0, "last_reason": "", "last_try": None, "last_via": None, "last_said": ""}
# The floor's pause between two stops; the proxy refuses new generations for as long after one (v1.40.3).
MEM_FLOOR_COOLDOWN_S = 60.0


def mem_available_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    except (OSError, ValueError):
        pass
    return None


# ── The Kolibri lane: vLLM on the text port ─────────────────────────────────────
# Its own facts, the way the image and the video lanes have theirs: vLLM has none of the
# routes the SGLang belts read (/v1/loads, /server_info, /flush_cache, /abort_request), its
# /health generates nothing, and its /metrics carries its load and its KV cache (all three
# open without the key, as on SGLang). Measured on the reference box, vLLM 0.29.0, 2026-10-14.
KOLIBRI_UNIT = "qwen38-kolibri.service"
KOLIBRI_UNIT_PATH = SYSTEMD_DIR / KOLIBRI_UNIT
KOLIBRI_READY_ENTER: dict = {}
_VLLM_GAUGE = re.compile(r"^(vllm:[a-z_]+)(\{[^}]*\})?\s+([-+0-9.eE]+)\s*$", re.M)


def kolibri_serving() -> bool:
    """True while the Kolibri lane holds the text port (from its boot to its stop)."""
    with LIFE_LOCK:
        return (LIFE.get("states") or {}).get(KOLIBRI_UNIT) in lc.BUSY_STATES


def vllm_answered(kind: str, err: Exception) -> bool:
    """True when an engine read failed because the engine has no SGLang route at all (a 404 on
    the current route and on the deprecated one): vLLM, the Kolibri lane, read before the
    lifecycle's first reading says it serves. A cockpit started while Kolibri served showed
    that 404 for 30 s and kept SGLang's deprecated routes until a connection failed (found in
    review, 2026-10-14): the route goes back to the current one, and the caller reads vLLM's
    own facts."""
    if isinstance(err, urllib.error.HTTPError) and err.code == 404:
        ENGINE_ROUTES[kind] = CURRENT_ROUTES[kind]
        return True
    return False


# What the Kolibri lane's vLLM has no route for, refused here as the page refuses it (base.js,
# KOLIBRI_CANNOT): a caller other than the page got the engine's 404, or the fit tool's "no
# engine to read" (found in review, 2026-10-14). Abort all is none of them since v1.40.3: the proxy
# stops what goes through it on vLLM and llama.cpp too, as the memory floor's stop does, and the
# refusal outlived it by a month (found 2026-11-30).
KOLIBRI_CANNOT = {
    "flush_cache": "The Kolibri-1 lane has no cache flush route: vLLM evicts its prefix cache by itself.",
    "fit_opencode": "The Kolibri-1 lane's opencode limits are its own, set when it is loaded: there is nothing to fit to its pool.",
}


def vllm_metrics_facts(text: str) -> dict:
    """What the cockpit reads off vLLM's /metrics: requests running and waiting, the share of
    the KV cache in use, and the cache's size in tokens (cache_config_info's label). And four
    counters for a prompt being computed (lc.prompt_progress): the tokens generated, which stand
    still while it is, the tokens of every prompt admitted, which the prefix cache counts at its
    admission, and the requests finished (every reason, an abort included) and preempted, which
    say whether a jump of the prompts admitted is one request's."""
    out = {"running": 0, "waiting": 0, "usage": 0.0, "pool": 0, "spec_accepted": 0.0, "spec_drafts": 0.0,
           "gen": None, "queries": None, "finished": None, "preempted": None}
    for name, labels, value in _VLLM_GAUGE.findall(text or ""):
        try:
            v = float(value)
        except ValueError:
            continue
        if name == "vllm:num_requests_running":
            out["running"] += int(v)
        elif name == "vllm:num_requests_waiting":
            out["waiting"] += int(v)
        elif name == "vllm:kv_cache_usage_perc":
            out["usage"] = v
        elif name == "vllm:cache_config_info":
            m = re.search(r'kv_cache_size_tokens="(\d+)"', labels or "")
            out["pool"] = int(m.group(1)) if m else 0
        # a drafter's counters (the Nemotron lane's LiLiCorr; Kolibri has none, both stay 0)
        elif name == "vllm:spec_decode_num_accepted_tokens_total":
            out["spec_accepted"] += v
        elif name == "vllm:spec_decode_num_drafts_total":
            out["spec_drafts"] += v
        elif name == "vllm:generation_tokens_total":
            out["gen"] = (out["gen"] or 0.0) + v
        elif name == "vllm:prefix_cache_queries_total":
            out["queries"] = (out["queries"] or 0.0) + v
        elif name == "vllm:request_success_total":
            out["finished"] = (out["finished"] or 0.0) + v
        elif name == "vllm:num_preemptions_total":
            out["preempted"] = (out["preempted"] or 0.0) + v
    return out


def kolibri_load(timeout: float = 3.0):
    """The Kolibri lane's load in the /get_load shape the rest of the cockpit reads."""
    with urllib.request.urlopen(ENGINE_BASE + "/metrics", timeout=timeout) as r:
        f = vllm_metrics_facts(r.read(2_000_000).decode("utf-8", "replace"))
    used = int(f["usage"] * f["pool"])
    return [{"dp_rank": 0, "num_reqs": f["running"] + f["waiting"], "num_waiting_reqs": f["waiting"],
             "num_tokens": f["pool"], "num_used_tokens": used, "num_pending_tokens": f["pool"] - used,
             "gen_tokens": f["gen"], "prefix_queries": f["queries"], "finished": f["finished"],
             "preemptions": f["preempted"]}]


def kolibri_healthy() -> bool:
    """vLLM's own /health: 200 once its API is up, refused while it loads. It generates
    nothing, unlike SGLang's, so it is asked at every tick of the lifecycle."""
    try:
        urllib.request.urlopen(ENGINE_BASE + "/health", timeout=3).read()
        return True
    except Exception:  # noqa: BLE001 (no answer is the answer)
        return False


CONTAINER_ID: dict = {}        # container -> its id, as docker last gave it: its cgroup is named by it
LOG_LINE: dict = {}            # unit -> (the last line its log says something in, when this cockpit first saw it last)


def container_id(cont: str) -> str:
    """The running container's id, "" when none runs under that name."""
    CONTAINER_ID[cont] = (run(["docker", "ps", "-q", "-f", f"name=^{cont}$"]).split() or [""])[0]
    return CONTAINER_ID[cont]


def note_line(unit: str, lines: list) -> None:
    line = lc.last_log_line(lines)
    if line and line != (LOG_LINE.get(unit) or ("",))[0]:
        LOG_LINE[unit] = (line, mono())


def boot_kept(unit: str, life: str, lines: list, parse) -> dict:
    """The stage a boot reached, kept for its activation: a lane's log is read by its last 300 lines, and what it
    prints under its compile, or the cockpit's own /health lines, push every milestone out of them, so the parse read no
    stage and the lane went back to "starting" (13 boots of the Bolt lane, the last on 2026-11-23, and the image lane's
    warm-up). What the log proves wins; a new activation starts from what its own log says."""
    note_line(unit, lines)
    boot = parse(lines)
    if boot["stage"] is not None:
        BOOT_SEEN[unit] = (life, boot)
        return boot
    seen = BOOT_SEEN.get(unit)
    return seen[1] if seen and seen[0] == life and life not in ("", "0") else boot


def _kolibri_log() -> list[str]:
    """The lane's container log: a new container at every start, so it is this boot's."""
    return run(["docker", "logs", "--tail", "300", "qwen38-kolibri"], timeout=6, merge_err=True).splitlines()


def kolibri_engine_state(unit: str, *, active: str, sub: str, prev_state: str | None,
                         enter_key: str) -> tuple:
    """(state, boot, running) for the Kolibri lane, from its own facts, with the image lane's
    hysteresis: once it served in this activation, one slow probe keeps it ready and three in
    a row make it degraded. None of the SGLang belts apply (pool guard, canary, autoheal,
    zombie): they read routes and log lines vLLM does not have."""
    running = bool(container_id("qwen38-kolibri"))
    healthy = running and kolibri_healthy()
    UNHEALTHY_TICKS[unit] = 0 if healthy else UNHEALTHY_TICKS.get(unit, 0) + 1
    served_here = KOLIBRI_READY_ENTER.get(unit) == enter_key and enter_key != "0"
    boot = {"stage": None, "fired_up": False, "done": []}
    if running and not healthy:
        if served_here:
            boot = {"stage": "warming-up", "fired_up": True, "done": list(lc.KOLIBRI_STAGES)}
            healthy = UNHEALTHY_TICKS[unit] < 3
        else:
            boot = boot_kept(unit, enter_key, _kolibri_log(), lc.parse_kolibri_boot_log)
    st = lc.derive_state(unit_active=active, unit_sub=sub, container_running=running,
                         healthy=healthy, boot=boot)
    if st["state"] == "degraded" and prev_state not in ("ready", "degraded"):
        st["state"] = "warming-up"
    if st["state"] == "ready":
        KOLIBRI_READY_ENTER[unit] = enter_key
    return st, boot, running


# ── The Nemotron lanes: vLLM on the text port, as the Kolibri lane ──────────────
# The same engine (a vLLM nightly, with b12x), so the same routes, the same /metrics and the same
# boot lines (lifecycle.parse_nemotron_boot_log); and a drafter, whose acceptance its /metrics
# counts, which the Traffic view shows as it shows the Qwen lanes' (measured 2026-10-15). Two lanes
# of that family: Bolt (nemotron) and Super VL (nemotron-super), each its own unit and container,
# one image for the two (install-nemotron-super.sh says why).
NEMOTRON_UNIT = "qwen38-nemotron.service"
NEMOTRON_UNIT_PATH = SYSTEMD_DIR / NEMOTRON_UNIT
NEMOTRON_SUPER_UNIT = "qwen38-nemotron-super.service"
NEMOTRON_SUPER_UNIT_PATH = SYSTEMD_DIR / NEMOTRON_SUPER_UNIT
# The Qwen3.8 Flash-Next FP4-Local lane (v1.37) runs vLLM with b12x too, NVIDIA's FP4 build of the flash model
# on the community image its model card names: the same routes, the same /metrics, the same engine
# panel, an MTP head counted as a drafter is. It is the family's third lane, in the same table: its
# boot alone reads otherwise (lifecycle.parse_flash_local_boot_log), and its name in a sentence.
FLASH_LOCAL_UNIT = "qwen38-flash-local.service"
FLASH_LOCAL_UNIT_PATH = SYSTEMD_DIR / FLASH_LOCAL_UNIT
# The Ornith 1.5 122B lane (v1.38) runs on the Qwen3.8 Flash-Next FP4-Local lane's image, read by the same b12x
# loader, with an MTP head: the family's fourth lane, its boot read as FP4-Local's is (the same
# loader's lines, measured on the reference box, 2026-10-21), its name in a sentence its own.
ORNITH_UNIT = "qwen38-ornith-122b.service"
ORNITH_122B_UNIT_PATH = SYSTEMD_DIR / ORNITH_UNIT
# The Liquid AI LFM3 lane runs vLLM's own nightly image, without b12x: read as the family's lanes are (the same routes,
# the same /metrics, the same engine panel, its boot read from vLLM's own lines), from a table beside theirs
# (TABLE_LANES below), its name in a sentence and its refusals its own.
LFM3_UNIT = "qwen38-lfm3.service"
LFM3_UNIT_PATH = SYSTEMD_DIR / LFM3_UNIT
# each lane's container, lane, served model and precision, by unit: the one table of the family
# (Bolt's experts in IQ2_XXS, its Mamba layers NVFP4, the rest Q8_0; Super VL in NVFP4; FP4-Local's
# experts and n-gram table in NVFP4, its other layers in MXFP8; Ornith's experts in NVFP4, its
# projections in FP8)
NEMOTRON_LANES = {NEMOTRON_UNIT: ("qwen38-nemotron", "nemotron", "nemotron-3.5-bolt", "iq2_xxs"),
                  NEMOTRON_SUPER_UNIT: ("qwen38-nemotron-super", "nemotron-super", "nemotron-3.5-super-vl", "nvfp4"),
                  FLASH_LOCAL_UNIT: ("qwen38-flash-local", "flash-local", "qwen3.8-flash-next-fp4", "nvfp4"),
                  ORNITH_UNIT: ("qwen38-ornith-122b", "ornith-122b", "ornith-1.5-122b", "nvfp4")}
# the lane in a sentence, and what its engine drafts with
B12X_LANE_NAME = {NEMOTRON_UNIT: "the Nemotron 3.5 Bolt lane", NEMOTRON_SUPER_UNIT: "the Nemotron 3.5 Super VL lane",
                  FLASH_LOCAL_UNIT: "the Qwen3.8 Flash-Next FP4-Local lane", ORNITH_UNIT: "the Ornith 1.5 122B lane"}
B12X_SPEC = {NEMOTRON_UNIT: "LiLiCorr (DFlash)", NEMOTRON_SUPER_UNIT: "LiLiCorr (DFlash)", FLASH_LOCAL_UNIT: "MTP",
             ORNITH_UNIT: "MTP"}
# The vLLM lanes read from a table, the family's and the Liquid AI LFM3 lane's (no drafter), and the name of each in a
# sentence: what the functions below (nemotron_*, b12x_*) read, whichever of them serves.
TABLE_LANES = {**NEMOTRON_LANES, LFM3_UNIT: ("qwen38-lfm3", "lfm3", "lfm3-1.7b", "nvfp4")}
TABLE_LANE_NAME = {**B12X_LANE_NAME, LFM3_UNIT: "the Liquid AI LFM3 lane"}
NEMOTRON_READY_ENTER: dict = {}


def nemotron_unit_path(unit: str) -> Path:
    """A lane of the family's unit file, read where the module says it is now (tests move it)."""
    if unit == FLASH_LOCAL_UNIT:
        return FLASH_LOCAL_UNIT_PATH
    if unit == ORNITH_UNIT:
        return ORNITH_122B_UNIT_PATH
    if unit == LFM3_UNIT:
        return LFM3_UNIT_PATH
    return NEMOTRON_SUPER_UNIT_PATH if unit == NEMOTRON_SUPER_UNIT else NEMOTRON_UNIT_PATH


def b12x_serving_unit() -> str | None:
    """The unit of the family, or the Liquid AI LFM3 lane's (TABLE_LANES), that holds the text port now (from its boot
    to its stop), or None."""
    with LIFE_LOCK:
        states = LIFE.get("states") or {}
        return next((u for u in TABLE_LANES if states.get(u) in lc.BUSY_STATES), None)


def b12x_lane_name() -> str:
    """The lane of the table that serves, in a sentence ("the lane" when none serves any more)."""
    return TABLE_LANE_NAME.get(b12x_serving_unit(), "the lane")


NEMOTRON_CANNOT = {
    "flush_cache": "The Nemotron 3.5 Bolt lane has no cache flush route: vLLM evicts its prefix cache by itself.",
    "fit_opencode": "The Nemotron 3.5 Bolt lane's opencode limits are its own, set when it is loaded: there is nothing to fit to its pool.",
}
# the same two on the Nemotron 3.5 Super VL lane, in its own name
NEMOTRON_SUPER_CANNOT = {
    "flush_cache": "The Nemotron 3.5 Super VL lane has no cache flush route: vLLM evicts its prefix cache by itself.",
    "fit_opencode": "The Nemotron 3.5 Super VL lane's opencode limits are its own, set when it is loaded: there is nothing to fit to its pool.",
}
# the same two on the Qwen3.8 Flash-Next FP4-Local lane, in its own name
FLASH_LOCAL_CANNOT = {
    "flush_cache": "The Qwen3.8 Flash-Next FP4-Local lane has no cache flush route: vLLM evicts its prefix cache by itself.",
    "fit_opencode": "The Qwen3.8 Flash-Next FP4-Local lane's opencode limits are its own, set when it is loaded: its window decides them, not its pool.",
}
# and on the Ornith lane, in its own name
ORNITH_CANNOT = {
    "flush_cache": "The Ornith 1.5 122B lane has no cache flush route: vLLM evicts its prefix cache by itself.",
    "fit_opencode": "The Ornith 1.5 122B lane's opencode limits are its own, set when it is loaded: its window decides them, not its pool.",
}
# and on the Liquid AI LFM3 lane, in its own name
LFM3_CANNOT = {
    "flush_cache": "The Liquid AI LFM3 lane has no cache flush route: vLLM evicts its prefix cache by itself.",
    "fit_opencode": "The Liquid AI LFM3 lane's opencode limits are its own, set when it is loaded: its window decides them, not its pool.",
}


# the two of each lane of the family, by its unit
B12X_CANNOT = {NEMOTRON_UNIT: NEMOTRON_CANNOT, NEMOTRON_SUPER_UNIT: NEMOTRON_SUPER_CANNOT,
               FLASH_LOCAL_UNIT: FLASH_LOCAL_CANNOT, ORNITH_UNIT: ORNITH_CANNOT}


def b12x_cannot(name: str) -> str | None:
    """Why an action is refused while a lane of the table serves, in that lane's name, or None."""
    return {**B12X_CANNOT, LFM3_UNIT: LFM3_CANNOT}.get(b12x_serving_unit(), {}).get(name)
# (time, accepted draft tokens, drafts) of the last minute's reads: the acceptance over a window
# long enough to hold a few hundred drafts, and idle when no draft came in it
_SPEC_READS: deque = deque(maxlen=240)
SPEC_WINDOW_S = 20.0


def nemotron_serving() -> bool:
    """True while a lane of the table (TABLE_LANES) holds the text port (from its boot to its stop). Which one, the
    engine says (nemotron_engine_info)."""
    with LIFE_LOCK:
        states = LIFE.get("states") or {}
        return any(states.get(u) in lc.BUSY_STATES for u in TABLE_LANES)


def spec_accept_len(accepted: float, drafts: float, now: float) -> float | None:
    """The drafter's mean acceptance length over the last SPEC_WINDOW_S: 1 + accepted draft
    tokens per draft, as vLLM counts them; None when no draft came in that window."""
    _SPEC_READS.append((now, accepted, drafts))
    old = next((r for r in _SPEC_READS if now - r[0] <= SPEC_WINDOW_S), None)
    if not old or drafts <= old[2] or accepted < old[1]:
        return None
    return 1.0 + (accepted - old[1]) / (drafts - old[2])


def nemotron_load(timeout: float = 3.0):
    """The Nemotron lane's load in the /get_load shape, with its drafter's acceptance."""
    with urllib.request.urlopen(ENGINE_BASE + "/metrics", timeout=timeout) as r:
        f = vllm_metrics_facts(r.read(2_000_000).decode("utf-8", "replace"))
    used = int(f["usage"] * f["pool"])
    return [{"dp_rank": 0, "num_reqs": f["running"] + f["waiting"], "num_waiting_reqs": f["waiting"],
             "num_tokens": f["pool"], "num_used_tokens": used, "num_pending_tokens": f["pool"] - used,
             "accept_len": spec_accept_len(f["spec_accepted"], f["spec_drafts"], time.time()),
             "gen_tokens": f["gen"], "prefix_queries": f["queries"], "finished": f["finished"],
             "preemptions": f["preempted"]}]


def _nemotron_log(container: str = "qwen38-nemotron") -> list[str]:
    """The lane's container log: a new container at every start, so it is this boot's."""
    return run(["docker", "logs", "--tail", "300", container], timeout=6, merge_err=True).splitlines()


def nemotron_engine_state(unit: str, *, active: str, sub: str, prev_state: str | None,
                          enter_key: str) -> tuple:
    """(state, boot, running) for a Nemotron lane, from its own facts, as the Kolibri lane's."""
    container = TABLE_LANES[unit][0]
    running = bool(container_id(container))
    healthy = running and kolibri_healthy()          # vLLM's /health, on the same port
    UNHEALTHY_TICKS[unit] = 0 if healthy else UNHEALTHY_TICKS.get(unit, 0) + 1
    served_here = NEMOTRON_READY_ENTER.get(unit) == enter_key and enter_key != "0"
    boot = {"stage": None, "fired_up": False, "done": []}
    if running and not healthy:
        if served_here:
            boot = {"stage": "warming-up", "fired_up": True, "done": list(lc.NEMOTRON_STAGES)}
            healthy = UNHEALTHY_TICKS[unit] < 3
        else:
            parse = (lc.parse_flash_local_boot_log if unit in (FLASH_LOCAL_UNIT, ORNITH_UNIT) else
                     (lambda lines: lc.parse_nemotron_boot_log(lines, lc.LFM3_MARKERS if unit == LFM3_UNIT else None)))
            boot = boot_kept(unit, enter_key, _nemotron_log(container), parse)
    st = lc.derive_state(unit_active=active, unit_sub=sub, container_running=running,
                         healthy=healthy, boot=boot)
    if st["state"] == "degraded" and prev_state not in ("ready", "degraded"):
        st["state"] = "warming-up"
    if st["state"] == "ready":
        NEMOTRON_READY_ENTER[unit] = enter_key
    return st, boot, running


def sglang_abort_all(timeout: float) -> None:
    """SGLang's abort_all, straight to the engine: raises when it does not answer 2xx."""
    req = urllib.request.Request(ENGINE_BASE + "/abort_request", method="POST",
                                 data=json.dumps({"abort_all": True}).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {api_key()}"})
    urllib.request.urlopen(req, timeout=timeout).read()


def engine_abort_all(timeout: float = 8.0, why: str = "", floor: bool = True) -> dict:
    """Stop every generation in flight: through the keepalive proxy first (v1.40.3, proxy v6.47),
    which cuts each client's connection instead of letting it end, and stops each generation the
    way its engine has, vLLM's too. SGLang ends an aborted generation as a finished one (end_turn on
    /v1/messages), so a stop sent to it straight handed every client the part generated so far as
    its whole answer: Claude Code kept a compaction summary cut in the middle of a word (the
    reference box, 2026-10-25). After the memory floor's stop the proxy also refuses new generations
    for the floor's pause, and while memory stays under the floor; an operator's Abort all holds
    nothing back. A proxy that does not take the stop (older, down, not on this machine's loopback)
    leaves the way of before: SGLang's abort_all, straight to the engine. A proxy that took it but
    whose abort_all did not go on an SGLang lane (the engine slow to answer it) has the cockpit send
    its own, as before v1.40.3: a generation sent to the engine straight (bench.sh, needle.sh, an eval)
    is no relay's to cut (code review, 2026-10-26). A stop that stopped nothing raises, so the floor
    never claims an abort it could not make (review, 2026-10-14). Returns what was done."""
    body = {"why": why or ("memory floor" if floor else "Abort all, from the cockpit"),
            "kind": "floor" if floor else "operator"}
    if floor:
        body.update(floor_gib=MEM_FLOOR_GIB, hold_s=MEM_FLOOR_COOLDOWN_S)
    req = urllib.request.Request(PROXY_BASE + "/proxy/stop", method="POST", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {api_key()}"})
    t0 = time.monotonic()
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=timeout, **PROXY_TLS).read() or b"{}")
        done = {"via": "proxy", "stopped": int(out.get("stopped") or 0), "abort_all": bool(out.get("abort_all")),
                "finishing": int(out.get("finishing") or 0)}
    except Exception as e:  # noqa: BLE001 (the way of before follows, and says why)
        done, missed = None, f"the proxy did not take the stop ({type(e).__name__}: {str(e)[:80]})"
    if done is not None:
        if done["abort_all"]:
            return done
        # answers relayed whole, left to go out, are no generation a stop cuts: said, and never counted as stopped. A
        # stop that found only those said "no generation ran through the proxy" and no word of them (the 7th review of
        # v1.43.0, 2026-11-04)
        left = f" ({done['finishing']} finished answer(s) left to go out whole)" if done["finishing"] else ""
        if kolibri_serving() or nemotron_serving() or llamacpp_serving():
            if done["stopped"]:
                return done
            if llamacpp_serving():
                raise RuntimeError(f"no generation ran through the proxy{left}, and {llamacpp_lane_name()}'s llama.cpp has "
                                   "no route that aborts one sent to it straight (stopping the lane stops them)")
            lane = "the Kolibri-1 lane" if kolibri_serving() else b12x_lane_name()
            raise RuntimeError(f"no generation ran through the proxy{left}, and {lane}'s vLLM has no route that "
                               "aborts one sent to it straight (stopping the lane stops them)")
        try:
            sglang_abort_all(max(2.0, timeout - (time.monotonic() - t0)))
            return {**done, "abort_all": True, "abort_all_by": "cockpit"}
        except Exception as e:  # noqa: BLE001 (said, and raised when nothing at all was stopped)
            missed = f"SGLang's abort_all failed ({type(e).__name__}: {str(e)[:80]})"
        if not done["stopped"]:
            raise RuntimeError(f"no generation ran through the proxy{left}, and {missed}")
        return {**done, "missed": missed}
    if kolibri_serving():
        raise RuntimeError("the Kolibri-1 lane's vLLM has no route that aborts its generations "
                           f"(stopping the lane stops them), and {missed}")
    if nemotron_serving():
        raise RuntimeError(f"{b12x_lane_name()}'s vLLM has no route that aborts its generations "
                           f"(stopping the lane stops them), and {missed}")
    if llamacpp_serving():
        raise RuntimeError(f"{llamacpp_lane_name()}'s llama.cpp has no route that aborts its generations "
                           f"(stopping the lane stops them), and {missed}")
    sglang_abort_all(timeout)
    return {"via": "engine", "stopped": None, "missed": missed}


def floor_said(done: dict) -> str:
    """What the memory floor's stop through the proxy did, as its event says it: no more than that.
    The proxy holds new generations back only after a stop that cut one."""
    n, by = done.get("stopped") or 0, " (sent by the cockpit, the proxy's did not go)" if done.get("abort_all_by") else ""
    if n and done.get("abort_all"):
        said = (f"every generation stopped through the proxy ({n} cut, their clients retry, the others "
                f"ended by SGLang's abort_all{by}), and new ones wait for memory")
    elif n:
        said = (f"{n} generation(s) stopped through the proxy (cut, their clients retry), and new ones wait "
                "for memory")
    else:
        said = f"no generation ran through the proxy, and SGLang's abort_all ended the others{by}"
    if done.get("finishing"):
        said += f"; {done['finishing']} finished answer(s) left to go out whole"
    return said + (f" ({done['missed']})" if done.get("missed") else "")


# ── The llama.cpp lanes: llama-server on the text port ──────────────────────────────────────
# The Qwen3.8 Flash-Next Unsloth GGUF lane (v1.48), llama.cpp's own server: none of the routes the SGLang belts read
# (/v1/loads, /server_info, /flush_cache, /abort_request). Its /health generates nothing and answers 503 while the model
# loads, 200 after; every other route asks the box's key, /metrics, /props and /v1/models among them (read in its
# server-http.cpp, b12291), so the cockpit sends it the key it reads the other routes with. Its counters are llamacpp:*,
# the requests it serves and defers and its draft's among them; no gauge of its KV cache, whose size is its window.
FLASH_UNSLOTH_UNIT = "qwen38-flash-unsloth.service"
FLASH_UNSLOTH_UNIT_PATH = SYSTEMD_DIR / FLASH_UNSLOTH_UNIT
# each lane's container, lane and served model, by unit: the family's one table
LLAMACPP_LANES = {FLASH_UNSLOTH_UNIT: ("qwen38-flash-unsloth", "flash-unsloth", "qwen3.8-flash-next-unsloth")}
# each lane's targets and the precision each serves, by the folder of its repository that holds the GGUF its engine
# loads (its unit's -m, its /props model_path): Unsloth's dynamic GGUF UD-Q4_K_XL and UD-IQ3_XXS, the n-gram table of
# both in IQ4_NL (v1.49), as install-flash-unsloth.sh pins their parts (FLASH_UNSLOTH_PART1, FLASH_UNSLOTH_IQ3_PART1)
LLAMACPP_TARGETS = {FLASH_UNSLOTH_UNIT: {"UD-Q4_K_XL": ("flash-unsloth", "ud-q4_k_xl"),
                                         "UD-IQ3_XXS": ("flash-unsloth-iq3", "ud-iq3_xxs")}}
# the lane in a sentence, and the draft model its engine loads (-md)
LLAMACPP_LANE_NAME = {FLASH_UNSLOTH_UNIT: "the Qwen3.8 Flash-Next Unsloth GGUF lane"}
LLAMACPP_SPEC = {FLASH_UNSLOTH_UNIT: "DFlash2"}


def llamacpp_window(text: str) -> int | None:
    """The window one request of a llama.cpp unit gets: the -c of its engine, which its requests at once share with -kvu
    (one request may take it whole), or which holds a window for each of its -np requests without it (lanes.sh's
    llamacpp_window, the same rule). Read in the unit's lines, its comments left out; None with no -c."""
    cmd = " ".join(ln for ln in (text or "").splitlines() if not ln.lstrip().startswith("#"))
    c, np_ = re.search(r" -c (\d+)", cmd), re.search(r" -np (\d+)", cmd)
    if not c:
        return None
    window = int(c.group(1))
    if np_ and int(np_.group(1)) > 1 and not re.search(r"(?<!\S)-kvu(?!\S)", cmd):
        window //= int(np_.group(1))
    return window


def llamacpp_target(unit, path) -> tuple:
    """(target, precision) of a llama.cpp lane for the path of the GGUF its engine loads, by the folder of its
    repository the GGUF is in (LLAMACPP_TARGETS); (None, None) for a path of no target's: a unit edited by hand."""
    for folder, said in LLAMACPP_TARGETS.get(unit, {}).items():
        if f"/{folder}/" in str(path or ""):
            return said
    return None, None


def llamacpp_spec_algorithm(unit, text: str) -> str | None:
    """What a llama.cpp lane drafts with, as its unit's --spec-type says it (a comma-separated list of llama.cpp's
    types, common/speculative.cpp): its n-gram lookup (ngram-*) and the draft model it loads, "n-grams + DFlash2" for
    the Unsloth GGUF lane's ngram-mod,draft-dflash (2026-11-12); None when it drafts with nothing."""
    m = re.search(r"--spec-type\s+(\S+)", text or "")
    types = [x for x in (m.group(1).split(",") if m else []) if x and x != "none"]
    said = (["n-grams"] if any(x.startswith("ngram-") for x in types) else [])
    if any(x.startswith("draft-") for x in types):
        said.append(LLAMACPP_SPEC.get(unit) or "a draft model")
    return " + ".join(said) or None
LLAMACPP_READY_ENTER: dict = {}
_LLAMACPP_SAMPLE = re.compile(r"^(llamacpp:[a-z_]+)(\{[^}]*\})?\s+(\S+)\s*$", re.M)
# What a llama.cpp lane has no route for, refused here as the page refuses it (base.js, FLASH_UNSLOTH_CANNOT).
FLASH_UNSLOTH_CANNOT = {
    "flush_cache": "The Qwen3.8 Flash-Next Unsloth GGUF lane has no cache flush route: llama.cpp keeps and evicts its prompt cache by itself.",
    "fit_opencode": "The Qwen3.8 Flash-Next Unsloth GGUF lane's opencode limits are its own, set when it is loaded: its window decides them, not its pool.",
}
# the two of each llama.cpp lane, by its unit
LLAMACPP_CANNOT = {FLASH_UNSLOTH_UNIT: FLASH_UNSLOTH_CANNOT}
# The text lanes on another engine than SGLang, vLLM's and llama.cpp's: with lc.TEXT_UNITS, every text lane, as the
# image and video views ask which one holds the GPU (llm_lane). One tuple, named for its family, where two copies of
# it were written inline (tests/test_lane_lists_whole.py holds it to that family, v1.48).
OTHER_TEXT_UNITS = (KOLIBRI_UNIT, NEMOTRON_UNIT, NEMOTRON_SUPER_UNIT, FLASH_LOCAL_UNIT, ORNITH_UNIT, FLASH_UNSLOTH_UNIT,
                    LFM3_UNIT)


def llamacpp_serving_unit() -> str | None:
    """The llama.cpp lane that holds the text port now (from its boot to its stop), or None."""
    with LIFE_LOCK:
        states = LIFE.get("states") or {}
        return next((u for u in LLAMACPP_LANES if states.get(u) in lc.BUSY_STATES), None)


def llamacpp_serving() -> bool:
    """True while a llama.cpp lane holds the text port."""
    return llamacpp_serving_unit() is not None


def llamacpp_lane_name() -> str:
    """The llama.cpp lane that serves, in a sentence ("the lane" when none serves any more)."""
    return LLAMACPP_LANE_NAME.get(llamacpp_serving_unit(), "the lane")


def llamacpp_cannot(name: str) -> str | None:
    """Why an action is refused while a llama.cpp lane serves, in that lane's name, or None."""
    return LLAMACPP_CANNOT.get(llamacpp_serving_unit(), {}).get(name)


def llamacpp_metrics_text(timeout: float) -> str:
    """llama-server's /metrics page, read with the key it asks there."""
    req = urllib.request.Request(ENGINE_BASE + "/metrics", headers={"Authorization": f"Bearer {api_key()}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(2_000_000).decode("utf-8", "replace")


def llamacpp_metrics_facts(text: str) -> dict:
    """What the cockpit reads off llama-server's /metrics: the requests it serves and defers, its draft's verification
    steps and the draft tokens it accepted, and the tokens it generated (each answer's, counted when it is done)."""
    out = {"running": 0, "waiting": 0, "spec_accepted": 0.0, "spec_drafts": 0.0, "gen": None}
    for name, _labels, value in _LLAMACPP_SAMPLE.findall(text or ""):
        try:
            v = float(value)
        except ValueError:
            continue
        if v != v or v in (float("inf"), float("-inf")):
            continue
        if name == "llamacpp:requests_processing":
            out["running"] = int(v)
        elif name == "llamacpp:requests_deferred":
            out["waiting"] = int(v)
        elif name == "llamacpp:spec_decode_num_accepted_tokens_total":
            out["spec_accepted"] = v
        elif name == "llamacpp:spec_decode_num_drafts_total":
            out["spec_drafts"] = v
        elif name == "llamacpp:tokens_predicted_total":
            out["gen"] = v
    return out


def llamacpp_load(timeout: float = 3.0):
    """A llama.cpp lane's load in the /get_load shape the rest of the cockpit reads, with its draft's acceptance. No
    pool and no prompt progress: llama-server publishes neither (no KV cache gauge, no count of the prompts admitted)."""
    f = llamacpp_metrics_facts(llamacpp_metrics_text(timeout))
    return [{"dp_rank": 0, "num_reqs": f["running"] + f["waiting"], "num_waiting_reqs": f["waiting"],
             "num_tokens": 0, "num_used_tokens": 0, "num_pending_tokens": 0,
             "accept_len": spec_accept_len(f["spec_accepted"], f["spec_drafts"], time.time()),
             "gen_tokens": f["gen"], "prefix_queries": None, "finished": None, "preemptions": None}]


def _llamacpp_log(container: str) -> list[str]:
    """The lane's container log: a new container at every start, so it is this boot's."""
    return run(["docker", "logs", "--tail", "300", container], timeout=6, merge_err=True).splitlines()


def llamacpp_engine_state(unit: str, *, active: str, sub: str, prev_state: str | None,
                          enter_key: str) -> tuple:
    """(state, boot, running) for a llama.cpp lane, from its own facts, as the Kolibri lane's: its container, its /health
    (open, generating nothing, 503 until the model is loaded), and its boot read in its log while it is not healthy."""
    container = LLAMACPP_LANES[unit][0]
    running = bool(container_id(container))
    healthy = running and kolibri_healthy()          # its /health, on the same port, asks no key
    UNHEALTHY_TICKS[unit] = 0 if healthy else UNHEALTHY_TICKS.get(unit, 0) + 1
    served_here = LLAMACPP_READY_ENTER.get(unit) == enter_key and enter_key != "0"
    boot = {"stage": None, "fired_up": False, "done": []}
    if running and not healthy:
        if served_here:
            boot = {"stage": "warming-up", "fired_up": True, "done": list(lc.LLAMACPP_STAGES)}
            healthy = UNHEALTHY_TICKS[unit] < 3
        else:
            boot = boot_kept(unit, enter_key, _llamacpp_log(container), lc.parse_llamacpp_boot_log)
    st = lc.derive_state(unit_active=active, unit_sub=sub, container_running=running,
                         healthy=healthy, boot=boot)
    if st["state"] == "degraded" and prev_state not in ("ready", "degraded"):
        st["state"] = "warming-up"
    if st["state"] == "ready":
        LLAMACPP_READY_ENTER[unit] = enter_key
    return st, boot, running


# ── The NVIDIA Nemotron Transcribe lane: llama-server on a port of its own ──────────────────────────────────────
# NVIDIA's speech recognizer (v1.51), the same llama.cpp image as the Unsloth GGUF lane's, which answers
# /v1/audio/transcriptions and /v1/realtime on its own port (30036 by default, its unit's --port), not on the text port:
# the proxy and the SGLang belts never meet it. Its /health asks no key (llama.cpp's server-http.cpp), 503 while its
# model loads, 200 after, and it is followed on that and its container, as the llama.cpp text lane is.
TRANSCRIBE_UNIT = "qwen38-transcribe.service"
TRANSCRIBE_UNIT_PATH = SYSTEMD_DIR / TRANSCRIBE_UNIT
TRANSCRIBE_CONTAINER = "qwen38-transcribe"

# ── The lanes beside every lane, on the CPU: embeddings and Clipstral ───────────────────────────────────────────
# Perplexity's pplx-embed-v1-0.6b (v1.60, texts) and Mistral's Multimodal Embed 1B (v1.60, texts and images), served by this
# repo's pplx-server.py and clipstral-server.py in the 27B lane's image: each on a port of its own (30028 and 30030, its
# unit's --port) and on 127.0.0.1 alone, with no key: the keepalive proxy relays /v1/embeddings to them while they serve, with the box's key as on
# every client route. They hold no GPU and run beside whichever lane serves, like the speech lane: nothing stops for
# them, and their Load (prepare, then enable and start) stops nothing either.
EMBED_UNIT = "qwen38-embed.service"
EMBED_UNIT_PATH = SYSTEMD_DIR / EMBED_UNIT
CLIPSTRAL_UNIT = "qwen38-clipstral.service"
CLIPSTRAL_UNIT_PATH = SYSTEMD_DIR / CLIPSTRAL_UNIT
# The OvisOCR3 lane (v1.62) is the third: documents read on the GPU, with a share of the memory its unit fixes, behind this repo's
# ocr-server.py on 30032 (its front: the port its unit names after ocr-server.py), the engine beside it on 30034.
OCR_UNIT = "qwen38-ocr.service"
OCR_UNIT_PATH = SYSTEMD_DIR / OCR_UNIT
BESIDE_LANES = {"embeddings": EMBED_UNIT, "clipstral": CLIPSTRAL_UNIT, "ocr": OCR_UNIT}   # by the target their Load names
BESIDE_PORTS = {EMBED_UNIT: 30028, CLIPSTRAL_UNIT: 30030, OCR_UNIT: 30032}               # where a unit that says none listens


def beside_path(unit: str) -> Path:
    """Where a lane beside's unit is, read when it is asked (the tests move it)."""
    return {EMBED_UNIT: EMBED_UNIT_PATH, CLIPSTRAL_UNIT: CLIPSTRAL_UNIT_PATH}.get(unit, OCR_UNIT_PATH)


def embed_unit_model(text: str):
    """The repository a lane beside serves, read from its unit: --model-id names its snapshot by its path
    in the cache the unit mounts (/root/.cache/huggingface/hub/models--<owner>--<name>/snapshots/<rev>), whose folder its
    server reads (the TEI of v1.60.0 fetched a repository id from the Hub at every start: the review of v1.60.0), or, for the
    OCR lane's front, on the host, in the cache itself."""
    m = re.search(r"--model-id\s+\S*?/hub/models--([^/\s]+)/snapshots/[0-9a-f]{40}\b", text)
    return m.group(1).replace("--", "/", 1) if m else None


def embed_unit_files(text: str) -> list:
    """The files a lane beside's unit checks before its engine starts, where it checks them: the head of its
    ExecStart names the snapshot on the host and each file of it the engine reads (snap="..."; for f in ...; do
    [ -f "$snap/$f" ]), and its start stops at 78 without any of them. [] for a unit that checks none."""
    m = re.search(r'snap="([^"]+)"; for f in ([^;]+); do \[ -f "\$snap/\$f" \]', text)
    return [Path(m.group(1)) / f for f in m.group(2).split()] if m else []


def embed_port(unit: str = EMBED_UNIT) -> int:
    """A lane beside's port, as its unit says it (its engine's --port: EMBED_PORT, CLIPSTRAL_PORT; the OCR lane's front's, after
    ocr-server.py, where its engine has a --port of its own)."""
    try:
        text = beside_path(unit).read_text(errors="replace")
    except OSError:
        return BESIDE_PORTS[unit]
    if unit == OCR_UNIT:
        return ocr_view.unit_port(text, BESIDE_PORTS[unit])
    m = re.search(r"--port\s+(\d+)", text)
    return int(m.group(1)) if m else BESIDE_PORTS[unit]


def embed_healthy(unit: str = EMBED_UNIT) -> bool:
    """The engine's own /health on the lane's port, on 127.0.0.1 where its unit binds it: it answers once the model is
    loaded, and asks no key."""
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{embed_port(unit)}/health", timeout=3).read()
        return True
    except Exception:  # noqa: BLE001 (no answer is the answer)
        return False


def transcribe_serving() -> bool:
    """True while the NVIDIA Nemotron Transcribe lane holds the GPU (from its boot to its stop): it
    serves no text, so the text port is closed and no text action has an engine to talk to."""
    with LIFE_LOCK:
        return (LIFE.get("states") or {}).get(TRANSCRIBE_UNIT) in lc.BUSY_STATES
# The Liquid AI LFM2.5 24B-A2B lane: SGLang on the 27B lane's image, on the text port behind the proxy, so a text unit
# of lc.TEXT_UNITS with every SGLang belt (the canary, the pool guard, the autoheal), its facts read as the 27B's are.
LFM25_UNIT = "qwen38-lfm25.service"
LFM25_UNIT_PATH = SYSTEMD_DIR / LFM25_UNIT
# The Inkling 2 Mini lane: SGLang on the image its cookbook gives the model, on the text port behind the proxy, a text
# unit of lc.TEXT_UNITS as the LFM2.5 lane's, with every SGLang belt.
INKLING_UNIT = "qwen38-inkling.service"
INKLING_UNIT_PATH = SYSTEMD_DIR / INKLING_UNIT
# The Qwen4 35B-A3B lane: SGLang on the image its cookbook gives Qwen4, on the text port behind the proxy, a text unit of
# lc.TEXT_UNITS as the Inkling 2 Mini lane's, with every SGLang belt.
QWEN4_35B_UNIT = "qwen38-qwen4-35b.service"
QWEN4_35B_UNIT_PATH = SYSTEMD_DIR / QWEN4_35B_UNIT


def transcribe_flag(flag: str, fallback: str) -> str:
    """What the installed unit passes for flag (its last word on the engine's lines, its comments left out), fallback
    when it says nothing."""
    try:
        text = TRANSCRIBE_UNIT_PATH.read_text(errors="replace")
    except OSError:
        return fallback
    found = re.findall(rf"(?<!\S){re.escape(flag)}\s+([^\s'\\]+)", "\n".join(
        ln for ln in text.splitlines() if not ln.lstrip().startswith("#")))
    return found[-1] if found else fallback


def transcribe_port() -> int:
    """The NVIDIA Nemotron Transcribe lane's port, as its unit says it (install-transcribe.sh, TRANSCRIBE_PORT)."""
    try:
        return int(transcribe_flag("--port", "30036"))
    except ValueError:
        return 30036


def transcribe_base() -> str:
    """Where the NVIDIA Nemotron Transcribe lane answers: its unit's bind and port."""
    host = transcribe_flag("--host", "127.0.0.1")
    return os.environ.get("COCKPIT_TRANSCRIBE", f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{transcribe_port()}")


def transcribe_healthy() -> bool:
    """llama-server's own /health on the lane's port: it generates nothing, and asks no key."""
    try:
        urllib.request.urlopen(transcribe_base() + "/health", timeout=3).read()
        return True
    except Exception:  # noqa: BLE001 (no answer is the answer)
        return False


def transcribe_engine_state(unit: str, *, active: str, sub: str, prev_state: str | None,
                            enter_key: str) -> tuple:
    """(state, boot, running) for the NVIDIA Nemotron Transcribe lane, from its own facts, as llamacpp_engine_state
    reads the llama.cpp text lane's: its container, its /health on its own port, and its boot read in its log while it
    is not healthy (the same llama-server, the same milestones)."""
    running = bool(container_id(TRANSCRIBE_CONTAINER))
    healthy = running and transcribe_healthy()
    UNHEALTHY_TICKS[unit] = 0 if healthy else UNHEALTHY_TICKS.get(unit, 0) + 1
    served_here = LLAMACPP_READY_ENTER.get(unit) == enter_key and enter_key != "0"
    boot = {"stage": None, "fired_up": False, "done": []}
    if running and not healthy:
        if served_here:
            boot = {"stage": "warming-up", "fired_up": True, "done": list(lc.LLAMACPP_STAGES)}
            healthy = UNHEALTHY_TICKS[unit] < 3
        else:
            boot = boot_kept(unit, enter_key, _llamacpp_log(TRANSCRIBE_CONTAINER), lc.parse_llamacpp_boot_log)
    st = lc.derive_state(unit_active=active, unit_sub=sub, container_running=running,
                         healthy=healthy, boot=boot)
    if st["state"] == "degraded" and prev_state not in ("ready", "degraded"):
        st["state"] = "warming-up"
    if st["state"] == "ready":
        LLAMACPP_READY_ENTER[unit] = enter_key
    return st, boot, running


# ── the Transcription tab's relay: one audio file to the lane, with the box's key ──────────────────
# The browser never talks to the lane and never holds its key: it posts the file as a base64 data
# URL to /api/transcribe, and this process relays it to /v1/audio/transcriptions on the lane's port
# with the key read from the config file, as the engine lanes' own clients do (docs/transcribe-lane.md).
# The lane reads WAV, MP3 and FLAC (llama.cpp b12316, tools/mtmd/mtmd-helper.cpp is_audio_file sniffs
# RIFF/WAVE, ID3 or a MPEG sync word, fLaC, and decodes with miniaudio), so no conversion happens here:
# the page records its microphone as WAV because a browser's MediaRecorder gives webm or ogg, which
# the lane refuses. Its answer at that revision is {"type": "transcript.text.done", "text": ...,
# "usage": ...} (server-task.cpp to_json_oaicompat_asr): no segments, no timestamps, and any
# response_format but "json" is refused, so there is no .srt to download.
# The cap is on the DECODED file and on the body before it is read: 64 MB of audio, which at the
# 32 kB/s the page records (WAV, 16 kHz, mono, 16 bits) is 33 minutes, and this process runs on the
# unified memory it shares with the lane, so a bigger body is refused before it is buffered (the same
# reason the other routes cap theirs: 256 MiB sent to one route took this process from 22 to 281 MiB,
# 2026-09-24). Past it, cut or convert the file first (ffmpeg -i meeting.m4a -ar 16000 -ac 1 meeting.wav).
TRANSCRIBE_MAX_AUDIO = 64 * 1024 * 1024
# base64 of that plus the fields: 4/3 of 64 MiB is about 85.4 MB, the cap leaves room for them
TRANSCRIBE_MAX_POST = 90 * 1024 * 1024
# The lane serves one transcription at a time (its unit passes no -np, docs/transcribe-lane.md), and
# two at once are what the image lane's lock refuses: same shape here.
TRANSCRIBE_LOCK = threading.Lock()
# 33 minutes of audio transcribed at the measured real time factor 0.096 takes about 3.5 min; the
# timeout is the image lane's, with room to spare.
TRANSCRIBE_TIMEOUT = 1800.0
# The language is a two or three letter code, or empty for the auto detect: llama-server puts it in
# its prompt as "(language: %s)" (server-chat.cpp convert_transcriptions_to_chatcmpl), so anything
# else is refused here rather than sent as a prompt.
TRANSCRIBE_LANGUAGE_RE = re.compile(r"[a-z]{2,3}")
# The MIME types the lane really reads, the same list the page has (TR_MIME_OK in transcribe.js):
# wav, mp3 and flac, as llama.cpp b12316 sniffs them (RIFF/WAVE, ID3 or a MPEG sync word, fLaC).
# The data URL's MIME is copied into the multipart part's Content-Type header on its way to the
# lane, so it is checked against this whitelist, never passed through: a CRLF in it would inject
# whole headers into the request the lane receives.
TRANSCRIBE_MIME_OK = frozenset((
    "audio/wav", "audio/x-wav", "audio/wave", "audio/mpeg", "audio/mp3",
    "audio/flac", "audio/x-flac", "application/flac", "application/x-flac",
))


SPEECH_UNIT_PATH = SYSTEMD_DIR / SPEECH_UNIT
SPEECH_LAUNCHER = CONFIG_DIR / "launch-speech.sh"


def speech_flags(*flags: str) -> dict:
    """What the speech lane's launcher passes for each of these flags, its last word (the recognizer's --host and
    --port come first in it, the routes' own after them: install-speech.sh's launcher_flag). The launcher is read
    once for all of them; a flag it does not pass, or a launcher that cannot be read, is absent from the answer."""
    try:
        text = SPEECH_LAUNCHER.read_text(errors="replace")
    except OSError:
        return {}
    text = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    out = {}
    for flag in flags:
        found = re.findall(rf"(?<!\S){re.escape(flag)}\s+([^\s'\\]+)", text)
        if found:
            out[flag] = found[-1]
    return out


@guard
def collect_speech():
    """5 s tier: the speech lane as the Lanes view's Speech card reads it. Its unit's state from systemd, and
    what its launcher serves (the routes' port and address, the recognizer, the default voice). The lane has no
    key and listens on loopback unless its installer was told otherwise: the address is shown as it is."""
    out = {"unit": SPEECH_UNIT, "installed": SPEECH_UNIT_PATH.exists(), "active": "inactive",
           "boot": False, "port": 30024, "host": "127.0.0.1", "recognizer": "", "voice": ""}
    if not out["installed"]:
        return out
    raw = run(["systemctl", "show", SPEECH_UNIT, "-p", "ActiveState,UnitFileState"])
    d = dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)
    out.update(active=d.get("ActiveState", "?"), boot=d.get("UnitFileState") == "enabled")
    said = speech_flags("--port", "--host", "--asr-name", "--default-voice")
    try:
        out["port"] = int(said.get("--port", "30024"))
    except ValueError:
        pass
    out.update(host=said.get("--host", "127.0.0.1"), recognizer=said.get("--asr-name", ""),
               voice=said.get("--default-voice", ""))
    return out


# ── the OCR view's relay (ocr_view.py): a document to the OCR lane's front on loopback, its pages streamed back ──
# A document relayed holds its body here while the lane reads it (up to ocr_view.MAX_POST, and the copy sent): two at once at most,
# from every browser together; a third is refused before its body is read, and its page asks again a little later
OCR_SLOTS = threading.BoundedSemaphore(2)


def ocr_port() -> int:
    return embed_port(OCR_UNIT)


def ocr_status() -> dict:
    """What the OCR view reads: the lane's state, its port, and the model it serves with its modes, asked of the lane itself."""
    out = {"unit": OCR_UNIT, "installed": OCR_UNIT_PATH.exists(), "port": ocr_port(), "state": "not installed",
           "available": False, "model": "", "modes": []}
    if not out["installed"]:
        return out
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
    out["state"] = states.get(OCR_UNIT) or "unknown"
    out["available"] = out["state"] in ("ready", "degraded")
    if out["available"]:
        out.update(ocr_view.lane_models(out["port"]))
    return out


def transcribe_status() -> dict:
    """What the Transcription tab's lane card reads: the lane's own facts, as the Lanes view's card."""
    out = {"unit": TRANSCRIBE_UNIT, "installed": TRANSCRIBE_UNIT_PATH.exists(),
           "port": transcribe_port(), "host": transcribe_flag("--host", "127.0.0.1"),
           "state": "not installed", "available": False,
           # the page reads this to say another transcription is running on the lane
           "busy": TRANSCRIBE_LOCK.locked()}
    if not out["installed"]:
        return out
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
    out["state"] = states.get(TRANSCRIBE_UNIT) or "unknown"
    out["available"] = out["state"] in ("ready", "degraded")
    return out


def _transcribe_filename(name) -> str:
    """The browser's file name for the multipart's Content-Disposition: a name with a quote or a
    newline would break that header, so it is reduced to plain characters here."""
    if not isinstance(name, str):
        return "audio.wav"
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", name)[-100:].strip("._")
    return clean or "audio.wav"


def transcribe_call(payload: dict) -> tuple[int, dict]:
    """One transcription, relayed to the lane on its port with the box's key. This process is the
    gate: the route checked the session and the CSRF token before the body was read, and the body's
    cap was checked before that."""
    # The lock comes first, before the base64 is decoded or the multipart built: a second request is
    # refused at once, and never holds the decoded audio (up to 64 MB) plus the body (up to about
    # 90 MB) on the unified memory this process shares with the lane.
    if not TRANSCRIBE_LOCK.acquire(blocking=False):
        return 409, {"error": "this lane transcribes one file at a time, and one is already running. "
                              "Wait for it to finish."}
    try:
        ref = payload.get("audio")
        if not isinstance(ref, str) or not ref.startswith("data:"):
            return 400, {"error": "audio must be a base64 data URL of an audio file (data:audio/wav;base64,...)"}
        head, _, b64 = ref.partition(",")
        if ";base64" not in head or not b64:
            return 400, {"error": "the audio data URL must carry base64 after its comma"}
        mime = head[len("data:"):].split(";", 1)[0].strip().lower()
        if mime not in TRANSCRIBE_MIME_OK:
            return 400, {"error": f"the lane reads wav, mp3 and flac only, not {mime!r}; convert the file "
                                  "first (ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav)"}
        try:
            raw = base64.b64decode(b64, validate=True)
        except Exception:                           # noqa: BLE001
            return 400, {"error": "the audio data URL is not valid base64"}
        if not raw:
            return 400, {"error": "the audio file is empty"}
        if len(raw) > TRANSCRIBE_MAX_AUDIO:
            return 400, {"error": f"the audio file is {len(raw)} bytes ({len(raw) / 2 ** 20:.1f} MiB) and the cap is "
                                  f"{TRANSCRIBE_MAX_AUDIO} bytes ({TRANSCRIBE_MAX_AUDIO / 2 ** 20:.0f} MiB, about 33 minutes "
                                  "at the 16 kHz mono the page records); cut it or convert it first, "
                                  "the lane reads wav, mp3 and flac"}
        language = payload.get("language", "")
        if language is None:
            language = ""
        if not isinstance(language, str) or (language and not TRANSCRIBE_LANGUAGE_RE.fullmatch(language)):
            return 400, {"error": "language is a two or three letter code (fr, en, ...), or empty to detect it"}
        filename = _transcribe_filename(payload.get("filename"))
        # Only these fields reach the lane: response_format json is the only one it accepts at b12316
        # (anything else is refused by its own server), and the browser chooses nothing else.
        fields = {"response_format": "json"}
        if language:
            fields["language"] = language
        boundary = "----cockpit" + secrets.token_hex(16)
        out = bytearray()
        for k, v in fields.items():
            out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").encode()
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
                f"Content-Type: {mime}\r\n\r\n").encode()
        out += raw + b"\r\n"
        out += f"--{boundary}--\r\n".encode()
        body = bytes(out)
        # The key goes in this header only: never in the URL (it would land in logs), never in a form
        # field (the test asserts it is in neither).
        key = api_key()
        req = urllib.request.Request(transcribe_base() + "/v1/audio/transcriptions", body,
                                     {"Content-Type": f"multipart/form-data; boundary={boundary}",
                                      "Authorization": f"Bearer {key}"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=TRANSCRIBE_TIMEOUT) as r:
                answer = json.loads(r.read().decode())
            return 200, {"text": answer.get("text", ""), "usage": answer.get("usage"),
                         "seconds": round(time.time() - t0, 2)}
        except urllib.error.HTTPError as e:
            raw_err = e.read()
            try:
                detail = json.loads(raw_err.decode())
            except Exception:                       # noqa: BLE001
                detail = raw_err[:400].decode("utf-8", "replace")
            if e.code == 401:
                # The lane answers 401 when its key is not this box's (its key file changed while
                # it runs). The page reads any 401 as an expired session and sends the user to the
                # login, so the relay dresses it as a lane error that says what happened.
                return 502, {"error": "the transcribe lane refused this box's key (401): its key file "
                                      "changed while it runs, restart it (Load NVIDIA Nemotron Transcribe "
                                      "from the Lanes view, or ./switch-model.sh transcribe)",
                             "seconds": round(time.time() - t0, 2)}
            return e.code, {"refused": detail, "seconds": round(time.time() - t0, 2)}
        except Exception as e:                      # noqa: BLE001 (isolated route)
            return 502, {"error": f"the transcribe lane did not answer ({type(e).__name__}). Load NVIDIA "
                                  f"Nemotron Transcribe from the Lanes view to start it (or "
                                  f"./switch-model.sh transcribe)",
                         "seconds": round(time.time() - t0, 2)}
    finally:
        TRANSCRIBE_LOCK.release()


def llamacpp_engine_info(models: list | None = None):
    """The engine panel's facts for a llama.cpp lane, in the names SGLang's /server_info gives them: what it serves and
    the window of a request (/v1/models, /props), its version (/props build_info, as engines.py's reports has it), the
    requests it serves at once (/props total_slots), and from its unit what the engine does not publish: the context it
    allocates (its -c, its pool), its KV cache's type and its draft. models: /v1/models when the caller has just read it."""
    if models is None:
        models = http_json(ENGINE_BASE + "/v1/models", timeout=10).get("data") or [{}]
    props = http_json(ENGINE_BASE + "/props", timeout=10) or {}
    served = str(models[0].get("id") or "")
    unit = next((u for u, lane in LLAMACPP_LANES.items() if lane[2] == served), None)
    meta = models[0].get("meta") if isinstance(models[0].get("meta"), dict) else {}
    window = (props.get("default_generation_settings") or {}).get("n_ctx") or meta.get("n_ctx")
    text = ""
    if unit == FLASH_UNSLOTH_UNIT:
        try:
            # the unit's lines, its comments left out: its header comment says "-m naming", and the whole-file
            # reads below would take that -m for the engine's (lanes.sh and conformity.py strip them too)
            text = "\n".join(ln for ln in FLASH_UNSLOTH_UNIT_PATH.read_text(errors="replace").splitlines()
                             if not ln.lstrip().startswith("#"))
        except OSError:
            text = ""
    ctx, kv, draft = (re.search(r" -c (\d+)", text), re.search(r" -ctk (\S+)", text),
                      re.search(r"--spec-draft-n-max (\d+)", text))
    # which of its targets the engine serves, from the GGUF it loaded (its /props model_path): the unit names what its
    # NEXT start loads, which a switch rewrites. Its unit's -m when the engine does not say it.
    loaded = props.get("model_path") if isinstance(props.get("model_path"), str) else None
    if loaded is None and unit:
        m = re.search(r"\s-m\s+(\S+)", text)
        loaded = m.group(1) if m else None
    target, precision = llamacpp_target(unit, loaded)
    slim = {"model_path": unit_target(unit).get("model") if unit else None,
            "served_model_name": served or None,
            "context_length": window,
            "max_total_num_tokens": int(ctx.group(1)) if ctx else None,
            "max_running_requests": props.get("total_slots"),
            # llama.cpp's own type when the unit names none
            "kv_cache_dtype": kv.group(1) if kv else ("f16" if text else None),
            "quantization": precision,
            "speculative_algorithm": llamacpp_spec_algorithm(unit, text) if unit else None,
            "speculative_num_draft_tokens": int(draft.group(1)) if draft else None,
            "version": props.get("build_info") or None}
    return {"node_id": "local", "info": slim,
            "prompt_ceiling_tokens": proxy_prompt_ceiling(served or None, int(window or 0)),
            "served_target": target}


HEALTH = {"ts": 0.0, "ok": False}
HEALTH_RECHECK_S = float(os.environ.get("COCKPIT_HEALTH_RECHECK_S", "30"))


PROMPT_STATE: dict = {}       # the reads lc.prompt_progress needs, between two ticks


@guard
def collect_engine_fast():
    try:
        # the Kolibri and Nemotron lanes' vLLM answers none of SGLang's load routes (404, twice a second)
        load = (kolibri_load(timeout=3) if kolibri_serving() else nemotron_load(timeout=3) if nemotron_serving()
                else llamacpp_load(timeout=3) if llamacpp_serving() else engine_load(timeout=3))
    except Exception as e:  # noqa: BLE001
        load = None
        if vllm_answered("load", e):
            try:
                load = kolibri_load(timeout=3)
            except Exception:  # noqa: BLE001
                load = None
    now = time.time()
    num_reqs, waiting = 0, 0
    try:
        row = (load or [{}])[0]
        num_reqs = int(row.get("num_reqs", 0))
        waiting = int(row.get("num_waiting_reqs", 0))
    except (TypeError, ValueError, AttributeError, IndexError):
        pass
    if load is None:
        # no HTTP layer at all (stopped, crashed, restarting): unhealthy within the second
        HEALTH["ok"], HEALTH["ts"] = False, now
    elif num_reqs + waiting > 0:
        # It answers AND it is working: that is liveness, proven without asking it to
        # generate anything. Measured 30/08: on a busy engine GET /health queues behind
        # the running request and times out every single time, which made the cockpit
        # call a serving engine "starting" and blank its own identity panel.
        HEALTH["ok"], HEALTH["ts"] = True, now
    elif now - HEALTH["ts"] >= (HEALTH_RECHECK_S if HEALTH["ok"] else 2.0):
        # In these SGLang builds GET /health is /health_generate: it runs a one-token
        # generation whenever the engine is idle (2,394 generations in the last hour of the
        # 30/08 instance at 1 Hz, and the 01:15 GPU fault happened inside one of them),
        # unless SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0, which the units of this repo
        # pass since v1.40.1: it then answers from the server's state (503 while it starts).
        # So it is only asked when the engine has nothing to do: every 2 s until it answers
        # 200, then every 30 s; the 90 s canary remains the probe that tells a wedged
        # scheduler from a healthy one.
        try:
            urllib.request.urlopen(ENGINE_BASE + "/health", timeout=4).read()
            HEALTH["ok"] = True
        except Exception:  # noqa: BLE001
            HEALTH["ok"] = False
        HEALTH["ts"] = now
    healthy = HEALTH["ok"]
    avail = mem_available_gib()
    abort, reason = lc.decide_mem_floor(avail_gib=avail, floor_gib=MEM_FLOOR_GIB, num_reqs=num_reqs,
                                        last_abort_ts=MEM_FLOOR["last_try"], now=time.time(),
                                        cooldown_s=MEM_FLOOR_COOLDOWN_S)
    if abort:
        # The cooldown runs from the attempt; the count and the time the page shows ("every
        # generation was aborted N ago") from an abort that was made. On the Kolibri lane, which
        # has no abort route, they were counted anyway and the page said so while nothing
        # stopped (found in review, 2026-10-14).
        MEM_FLOOR["last_try"] = time.time()
        MEM_FLOOR["last_reason"] = reason
        # A dry run shows the belt acting, as it shows every other: said and audited, not sent.
        # It raised instead, and the floor's decision was a failed audit line with no event
        # (found in review, 2026-09-24).
        try:
            done = None if DRY_RUN else engine_abort_all(why=reason)
            MEM_FLOOR["last_abort"] = MEM_FLOOR["last_try"]
            MEM_FLOOR["aborts"] += 1
            MEM_FLOOR["last_via"] = (done or {}).get("via")
            audit({"kind": "mem_floor", "avail_gib": avail, "num_reqs": num_reqs, "ok": True,
                   **({"dry_run": True} if DRY_RUN else {"via": done.get("via"), "stopped": done.get("stopped")})})
            if DRY_RUN:
                said = "dry run: no abort sent"
            elif done.get("via") == "proxy":
                said = floor_said(done)
            else:
                said = f"every generation aborted at the engine ({done.get('missed')})"
            MEM_FLOOR["last_said"] = said           # the banner says what was done, no more
            add_event("mem_floor", f"memory floor: {reason}; {said}")
        except Exception as e:  # noqa: BLE001
            # the whole cause: the proxy's or the lane's reason came past the 80 characters it was cut at
            audit({"kind": "mem_floor", "avail_gib": avail, "num_reqs": num_reqs, "ok": False, "err": str(e)[:240]})
            add_event("mem_floor", f"memory floor: {reason}; abort failed: {str(e)[:240]}")
    # a prompt being computed: how far it has got, and a floor of the time left (issue #61)
    lc.prompt_read(PROMPT_STATE, now, (load or [None])[0])
    # the cockpit's own canary is a real request to the engine (a two-token generation every
    # 90 s) and num_reqs carries it while it runs: say when one is in flight, so the page takes
    # it out of the engine's count and the Traffic view never names the cockpit as a direct
    # client (review 2026-11-19, D2). A begin older than a minute is a lost end, not a flight
    # (its request gives up at 25 s).
    with METRICS_LOCK:
        canary_inflight = METRICS.inflight is not None and now - METRICS.inflight < 60
    return {"node_id": "local", "load": load, "healthy": healthy, "canary_inflight": canary_inflight,
            "prompt": lc.prompt_progress(PROMPT_STATE, now),
            "speed": engine_speed(load, now),
            "mem_floor": {"gib": MEM_FLOOR_GIB, "avail_gib": avail, "aborts": MEM_FLOOR["aborts"],
                          "last_abort": MEM_FLOOR["last_abort"], "via": MEM_FLOOR["last_via"],
                          "said": MEM_FLOOR["last_said"]}}


# Tokens per second the Traffic view's speed tiles show (engine_metrics.Rate): read at the 1 s tier,
# smoothed over a 10 s window, None while no text engine serves
SPEED = em.Rate(10.0)
SPEED_LOCK = threading.Lock()


def engine_speed(load, now: float):
    """{"prefill", "decode", "cached"} tokens per second of the serving text engine, or None when
    none serves or its counters could not be read."""
    key = serving_text_key(lc.TEXT_UNITS + VLLM_UNITS) if load is not None else None
    read = engine_metrics_read(timeout=2.0) if key else None
    with SPEED_LOCK:
        if read is None:
            SPEED.clear()
            return None
        return SPEED.add(now, key, read[0]["prompt"], read[0]["generated"], read[0]["cached"])


KERNEL_LAST = {"count": None}
# when the kernel logged each refusal and each Xid of the last hour: what a start's own are counted from
KERNEL_SEEN: dict = {"refused": [], "xid": []}
_XID = re.compile(r"NVRM: Xid \([^)]*\): (.{1,160})")


def _kernel_at(line: str) -> float | None:
    """When a kernel line was written (journalctl -o short-iso, with the zone), None when it does not say."""
    try:
        return datetime.datetime.strptime(line.split(None, 1)[0], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except (ValueError, IndexError):
        return None


@guard
def collect_kernel():
    """GPU driver allocation refusals (NVRM NV_ERR_NO_MEMORY) in the kernel log, last
    hour: measured 29/08 to precede the livelock edge (prefill of a 150k+ prompt at
    fraction 0.81). Read-only via the sudoers line for journalctl -k."""
    out = run(["sudo", "-n", "/usr/bin/journalctl", "-k", "--since", "-1h", "--no-pager", "-o", "short-iso"], timeout=8)
    # A read that did not answer is no reading, not a quiet hour: it read "0", and it became
    # the baseline the next read is measured against, so every refusal of the hour came back
    # as new after one journalctl that timed out (found 2026-10-02)
    if not answered(out):
        return {"node_id": "local", "nvrm_oom_1h": None, "nvrm_last": None}
    lines = [ln for ln in out.splitlines() if "NV_ERR_NO_MEMORY" in ln]
    last = lines[-1].split()[0] if lines else None
    xids = [(_kernel_at(ln), m.group(1)) for ln in out.splitlines() for m in [_XID.search(ln)] if m]
    KERNEL_SEEN.update(refused=[t for t in map(_kernel_at, lines) if t], xid=[(t, x) for t, x in xids if t])
    count = len(lines)
    # New lines, not a bigger count: over a window that slides, as many old refusals left
    # it as new ones came in and the count stood still, with the event unsaid (found in
    # review, 2026-09-24). The lines seen last time are what "new" is measured against.
    seen = KERNEL_LAST.get("lines")
    if KERNEL_LAST["count"] is not None and seen is not None:
        fresh = [ln for ln in lines if ln not in seen]
        if fresh:
            add_event("kernel", f"GPU driver refused {len(fresh)} allocation(s): memory edge during a prefill")
    KERNEL_LAST["count"] = count
    KERNEL_LAST["lines"] = set(lines)
    return {"node_id": "local", "nvrm_oom_1h": count, "nvrm_last": last, "xid_1h": len(xids),
            "xid_last": xids[-1][1] if xids else None}


@guard
def collect_engine_info():
    if kolibri_serving():
        return kolibri_engine_info()
    if nemotron_serving():
        return nemotron_engine_info()
    if llamacpp_serving():
        return llamacpp_engine_info()
    # 10 s, not 6: SGLang's event loop stalls under a long prefill and a late answer is
    # far better than none (measured 30/08: three timeouts in a row at 6 s while the same
    # endpoint answered in 0.19 s between two requests).
    try:
        info = engine_server_info(timeout=10)
    except Exception as e:  # noqa: BLE001
        if vllm_answered("info", e):
            return vllm_engine_info()
        raise
    kept = ("model_path", "served_model_name", "revision", "quantization",
            "context_length", "mem_fraction_static", "max_running_requests",
            "chunked_prefill_size", "speculative_algorithm",
            "speculative_num_steps", "speculative_num_draft_tokens",
            "attention_backend", "decode_attention_backend",
            "prefill_attention_backend", "mamba_radix_cache_strategy",
            "ple_offload_embedding", "version", "max_total_num_tokens",
            "kv_cache_dtype", "port")
    slim = {k: info.get(k) for k in kept}
    for f in MASKED_FIELDS:
        slim.pop(f, None)
    # SGLang leaves context_length empty in /server_info when the unit sets no --context-length and the model's config
    # gives the window (the Qwen4 35B-A3B lane): its /v1/models says it (max_model_len). Without it the page kept its
    # default, 262,144, and said "One prompt, at most: about 262K tokens" for a lane that takes 1,048,576 (seen on the
    # reference box after v1.62.0, 2026-12-04). Asked only then, and a refusal leaves it unknown, as before.
    if not slim.get("context_length"):
        try:
            slim["context_length"] = (http_json(ENGINE_BASE + "/v1/models", timeout=5).get("data") or [{}])[0].get("max_model_len") or None
        except Exception:  # noqa: BLE001 (one route that fails must not darken the panel)
            pass
    # Which switch target these weights are: the selector must show what is serving,
    # not the first option in the list. Derived from the registry pins, so a new pin
    # is a new target with no extra table to keep in step.
    served_target = None
    for var, repo in rg.PIN_MODELS.items():
        if repo == slim.get("model_path") and var in VAR2TARGET:
            served_target = VAR2TARGET[var]
            break
    # the one-prompt ceiling the proxy applies to the model that serves (proxy_prompt_ceiling)
    ceiling = proxy_prompt_ceiling(slim.get("served_model_name"), int(slim.get("context_length") or 0))
    return {"node_id": "local", "info": slim, "prompt_ceiling_tokens": ceiling,
            "served_target": served_target}


def kolibri_engine_info(models: list | None = None):
    """The engine panel's facts for the Kolibri lane, in the names SGLang's /server_info
    gives them: what it serves (/v1/models), its KV cache and memory share (/metrics), and
    its version (/version). models: /v1/models when the caller has just read it."""
    if models is None:
        models = http_json(ENGINE_BASE + "/v1/models", timeout=10).get("data") or [{}]
    with urllib.request.urlopen(ENGINE_BASE + "/metrics", timeout=10) as r:
        text = r.read(2_000_000).decode("utf-8", "replace")
    facts = vllm_metrics_facts(text)
    cfg = re.search(r"^vllm:cache_config_info\{([^}]*)\}", text, re.M)
    labels = dict(re.findall(r'(\w+)="([^"]*)"', cfg.group(1))) if cfg else {}
    version = (http_json(ENGINE_BASE + "/version", timeout=5) or {}).get("version")
    # what the engine serves, from its own answer: the unit names what its NEXT start loads
    root = models[0].get("root") or ""
    target = ("kolibri-nvfp4" if "NVFP4" in root.upper() else "kolibri") if root else None
    slim = {"model_path": models[0].get("root"), "served_model_name": models[0].get("id"),
            "context_length": models[0].get("max_model_len"),
            "max_total_num_tokens": facts["pool"] or None,
            "kv_cache_dtype": labels.get("cache_dtype"),
            "mem_fraction_static": float(labels["gpu_memory_utilization"]) if labels.get("gpu_memory_utilization") else None,
            "quantization": "nvfp4" if target == "kolibri-nvfp4" else "fp8" if target else None,
            "version": f"vLLM {version}" if version else None}
    return {"node_id": "local", "info": slim, "prompt_ceiling_tokens": 0, "served_target": target}


def nemotron_unit_serving(models: list) -> str | None:
    """The unit of the table (TABLE_LANES) whose model the engine serves (its /v1/models): the name exactly, never a
    guess (a name of no lane is no lane's)."""
    served = str((models or [{}])[0].get("id") or "")
    return next((u for u, lane in TABLE_LANES.items() if lane[2] == served), None)


def nemotron_engine_info(models: list | None = None):
    """The engine panel's facts for a Nemotron lane, read as the Kolibri lane's are: which one, by
    the model its engine serves; its precision and its unit's draft length, that lane's. models: the
    engine's /v1/models when the caller has just read it (read once, not twice: review, 2026-10-16)."""
    if models is None:
        models = http_json(ENGINE_BASE + "/v1/models", timeout=10).get("data") or [{}]
    unit = nemotron_unit_serving(models)
    with urllib.request.urlopen(ENGINE_BASE + "/metrics", timeout=10) as r:
        text = r.read(2_000_000).decode("utf-8", "replace")
    facts = vllm_metrics_facts(text)
    cfg = re.search(r"^vllm:cache_config_info\{([^}]*)\}", text, re.M)
    labels = dict(re.findall(r'(\w+)="([^"]*)"', cfg.group(1))) if cfg else {}
    version = (http_json(ENGINE_BASE + "/version", timeout=5) or {}).get("version")
    root = models[0].get("root") or ""
    target = TABLE_LANES[unit][1] if unit and root else None
    speculative = B12X_SPEC.get(unit)
    draft_tokens_re = r"--speculative-config\.num_speculative_tokens (\d+)"
    if unit == FLASH_LOCAL_UNIT and target:
        # the lane's second target names its DFlash2 drafter in the unit's speculative config,
        # in the same dotted flags the first gives the card's MTP head: the target's name and
        # its drafter's method read off the unit, the draft length off the one flag both use
        ft = unit_target(unit).get("target")
        if ft == "flash-local-dflash2":
            target, speculative = ft, "DFlash2"
        elif ft:
            target = ft
    slim = {"model_path": models[0].get("root"), "served_model_name": models[0].get("id"),
            "context_length": models[0].get("max_model_len"),
            "max_total_num_tokens": facts["pool"] or None,
            "kv_cache_dtype": labels.get("cache_dtype"),
            "mem_fraction_static": float(labels["gpu_memory_utilization"]) if labels.get("gpu_memory_utilization") else None,
            "quantization": TABLE_LANES[unit][3] if target else None,
            "speculative_algorithm": speculative if target else None,
            # its draft length, from the unit that started it (the engine does not publish it)
            "speculative_num_draft_tokens": _unit_int(nemotron_unit_path(unit), draft_tokens_re) if target else None,
            "version": f"vLLM {version}" if version else None}
    # the one-prompt ceiling the proxy applies to it, read as for the SGLang lanes: the Flash
    # FP4-Local lane gets the flash lane's (proxy v6.43), and 0 read there instead said that no
    # ceiling held while the proxy refused prompts past 250,000 (found in review, 2026-10-19)
    return {"node_id": "local", "info": slim, "prompt_ceiling_tokens": proxy_prompt_ceiling(slim.get("served_model_name"), int(slim.get("context_length") or 0)),
            "served_target": target}


def proxy_prompt_ceiling(served, window: int = 0) -> int:
    """The one-prompt ceiling the proxy applies to the model that serves, as deployed in the
    keepalive unit (0 = pool share only): the fit tool's own reading of it, so the two cannot
    disagree (the flash lane's ceiling follows that lane since proxy v6.25)."""
    env = run(["systemctl", "show", "qwen38-keepalive.service", "-p", "Environment"], timeout=5)
    try:
        return _oc_fit().ceiling_from_env(env or "", served, window)
    except Exception:  # noqa: BLE001 (a missing fit tool must not darken the panel)
        m = re.search(r"(?<![A-Z_])PROMPT_CEILING_TOKENS=(\d+)", env or "")
        return int(m.group(1)) if m else 0


def _unit_int(path: Path, pattern: str) -> int | None:
    """An integer a unit's text gives, or None."""
    try:
        m = re.search(pattern, path.read_text(errors="replace"))
    except OSError:
        return None
    return int(m.group(1)) if m else None


def vllm_engine_info():
    """A vLLM engine's facts read before the lifecycle says which lane it is: by the name it
    serves, a Nemotron lane's or else the Kolibri lane's."""
    models = http_json(ENGINE_BASE + "/v1/models", timeout=10).get("data") or [{}]
    return nemotron_engine_info(models) if nemotron_unit_serving(models) else kolibri_engine_info(models)


CANARY: dict = {"fails": 0, "last_ok": None, "last_err": "", "latency": None}
# Off by default, deliberately. This repo spends a README section on the ways a
# GB10 box freezes, so an engine restarting itself is never something an install
# should decide for the operator: arm it with COCKPIT_AUTOHEAL=1 once you know
# what a wedge looks like on your box.
AUTOHEAL = os.environ.get("COCKPIT_AUTOHEAL", "0") == "1"
AUTOHEAL_COOLDOWN = 1800.0
AUTOHEAL_GRACE = float(os.environ.get("COCKPIT_AUTOHEAL_GRACE", "0"))   # seconds to leave a wedged engine up for forensics
WEDGED_SINCE: dict = {}
READY_SINCE: dict = {}          # per unit: when this activation first reached ready
WEDGE_MIN_READY_S = float(os.environ.get("COCKPIT_WEDGE_MIN_READY_S", "180"))
LAST_HEAL: dict = {"ts": 0.0}
# An engine whose server lives on without its scheduler (lifecycle.zombie_plan) is restarted,
# unlike a wedge: there is nothing to judge, the scheduler is gone, and the start guard
# (engine-preflight.sh) keeps the restart off memory still held. COCKPIT_ZOMBIE_RESTART=0
# leaves it to the operator.
ZOMBIE_RESTART = os.environ.get("COCKPIT_ZOMBIE_RESTART", "1") == "1"
ZOMBIE_AFTER_S = 120.0
ZOMBIE_COOLDOWN_S = 1800.0
ZOMBIE_SINCE: dict = {}
LAST_ZOMBIE_RESTART: dict = {}
# A crash while serving goes through the same 15 s between two attempts as a boot that keeps
# dying, and both read "keeps crashing, it dies during startup" (seen 2026-10-01 after one
# crash of a serving engine). Per unit: it was serving when it went down this time.
CRASHED_SERVING: dict = {}
LAST_PROGRESS: dict = {"ts": None}
UNHEALTHY_TICKS: dict = {}     # per unit: consecutive ticks with health down
IMAGE_READY_ENTER: dict = {}   # image lane: the activation (enter timestamp) it served in
IMAGE_INVOCATION: dict = {}    # image lane: its current systemd invocation, whose journal is its own
VIDEO_READY_ENTER: dict = {}   # video lane: the activation (enter timestamp) it served in
VIDEO_INVOCATION: dict = {}    # video lane: its current systemd invocation, whose journal is its own
BOOT_SEEN: dict = {}           # every lane but the video one: (activation, last boot parse that had evidence)
BOOT_HEAD_READ: dict = {}      # text lanes: the activation whose first minutes were read once
POOL_GUARD = os.environ.get("COCKPIT_POOL_GUARD", "1") == "1"
POOL_GUARD_THRESHOLD = float(os.environ.get("COCKPIT_POOL_GUARD_THRESHOLD", "0.6"))
LAST_USAGE: dict = {"value": 0.0, "mamba": 0.0, "ts": 0.0}   # pool usage from the engine's own log lines
MAMBA_GUARD_THRESHOLD = float(os.environ.get("COCKPIT_MAMBA_GUARD_THRESHOLD", "0.5"))
IDLE_SINCE: dict = {"ts": None}
LAST_FLUSH: dict = {"ts": 0.0}
# The guard says what it did and what it cost, once per streak: it used to write one
# event per attempt, and a scheduler busy with a prefill made it retry every 38 s
# (20 identical "flush failed: timed out" lines in the 30/08 journal).
POOL_GUARD_STATE: dict = {"flushes": 0, "last": None, "fails": 0, "last_err": "", "last_fail": None}
PROGRESS_RE = re.compile(r"(Prefill|Decode) batch")
USAGE_RE = re.compile(r"token usage: ([\d.]+)")
MAMBA_RE = re.compile(r"mamba usage: ([\d.]+)")
# This cockpit's own GET /health: in these builds it runs a one-token generation
# (input_ids=[0], max_new_tokens=1), which the scheduler logs like any prefill, on an engine
# started before v1.40.1 turned that generation off (SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0). It is
# not a client. Counted as one, every 30 s, it kept the canary waiting for a quiet
# minute that never came (0 canaries in the reference box's audit log, 334 probe
# lines in 3 h, 2026-09-24), and it wrote its idle 0.00 over the last real pool
# reading the pool guard acts on. A client never sends a one-token prompt with
# nothing cached and nothing else running: the chat template alone is longer. The
# decode line the scheduler writes every 40 steps still lands on a probe now and
# then (about every 20 min on the 27B lane), and it is left as activity: its content
# cannot tell it from a client's (two real generations on 2026-09-23 also read
# "#full token: 0"), and all it costs is one skipped canary.
PROBE_LINE_RE = re.compile(r"Prefill batch[^,]*, #new-seq: 1, #new-token: 1, #cached-token: 0, "
                           r".*#running-req: 0,")


@guard
def collect_canary():
    """A real 2-token generation, only when an engine claims ready and no job
    runs: the only probe that tells a wedged scheduler from a healthy one."""
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
    ready = [u for u in lc.TEXT_UNITS if states.get(u) in ("ready", "wedged")]
    with STATE_LOCK:
        load = ((STATE.get("engine_fast") or {}).get("data", {}).get("load") or [{}])[0]
    busy = int(load.get("num_reqs") or 0) + int(load.get("num_waiting_reqs") or 0) > 0
    # a request seen in the last 60 s means a client is active: stay out of its way
    recent = LAST_PROGRESS["ts"] and time.time() - LAST_PROGRESS["ts"] < 60
    # a dry-run instance exists to exercise the UI: it must not make the real engine
    # generate anything, not even two tokens (a second cockpit shares the same box).
    # The reason travels with the skip: the page printed "engine busy" for all five, next
    # to the last success however old, with no text engine at all.
    if not ready and states.get(KOLIBRI_UNIT) in ("ready", "degraded"):
        # vLLM refuses the probe's model name, and its own /health already answers for it
        return {"node_id": "local", **CANARY, "skipped": True,
                "why": "the Kolibri-1 lane is checked by vLLM's own /health, not by a generation"}
    b12x = next((u for u in TABLE_LANES if states.get(u) in ("ready", "degraded")), None)
    if not ready and b12x:
        return {"node_id": "local", **CANARY, "skipped": True,
                "why": f"{TABLE_LANE_NAME[b12x]} is checked by vLLM's own /health, not by a generation"}
    llama = next((u for u in LLAMACPP_LANES if states.get(u) in ("ready", "degraded")), None)
    if not ready and llama:
        return {"node_id": "local", **CANARY, "skipped": True,
                "why": f"{LLAMACPP_LANE_NAME[llama]} is checked by llama.cpp's own /health, not by a generation"}
    why = ("this cockpit is a dry run" if DRY_RUN else "no text engine is ready" if not ready
           else "an action is running" if JOB_LOCK.locked() else "requests are running" if busy
           else "a client was active in the last minute" if recent else "")
    if not why:
        # the load above is the fast collector's last read, seconds old: a client that started
        # since then had the probe queue behind it and time out, a failure the wedge rule counts
        # (2026-10-11 00:23, behind an 80,000-token prefill). The engine is asked again right
        # before the probe; a read that fails leaves the probe to find out, as before.
        try:
            if any(int(r.get("num_reqs") or 0) > 0 for r in engine_load(timeout=3.0) or []):
                why = "requests are running"
        except Exception:  # noqa: BLE001 (an engine that will not answer is the probe's to judge)
            pass
    if why:
        # never queue a probe behind a user's request: a scheduler at its cap would make
        # the probe wait for it, and the canary would read a busy engine as a wedged one
        return {"node_id": "local", **CANARY, "skipped": True, "why": why}
    body = json.dumps({"model": "canary", "max_tokens": 2, "temperature": 0,
                       "messages": [{"role": "user", "content": "Say OK"}],
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(ENGINE_BASE + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json",
                                  "Authorization": f"Bearer {api_key()}"})
    # the engine counts this request like a client's: its counters read on either side of
    # it are how the metrics windows take it out (engine_metrics.py), and the window drops any
    # read of its own that ran while this was in flight; the fast collector says the same to
    # the page (canary_inflight), so the Traffic view's engine count takes it out too
    key = serving_text_key()
    if key:
        with METRICS_LOCK:
            METRICS.canary_begins(time.time())
    ok, before = False, None
    try:
        before = (engine_metrics_read() or (None,))[0] if key else None
        t0 = time.time()
        try:
            urllib.request.urlopen(req, timeout=25).read()
            CANARY.update(fails=0, last_ok=time.time(), last_err="",
                          latency=round(time.time() - t0, 2))
            ok = True
        except Exception as e:  # noqa: BLE001
            CANARY["fails"] += 1
            CANARY["last_err"] = f"{type(e).__name__}: {str(e)[:80]}"
            if CANARY["fails"] == 1:
                add_event("canary", f"generation probe failed: {CANARY['last_err']}")
    finally:
        if key:
            # a canary that failed may still be counted once it ends: no difference is its own
            after = (engine_metrics_read() or (None,))[0] if ok else None
            with METRICS_LOCK:
                METRICS.canary(time.time(), key, before, after)
    return {"node_id": "local", **CANARY, "skipped": False}


# The engine's own counters over the last 5 minutes (engine_metrics.py): the Traffic view's
# cache reuse, prefill and decode speeds, queueing, first token, tokens per second, idleness
# and aborts, plus its peaks of the levels it showed at the reads.
METRICS = em.Window(300.0)
METRICS_LOCK = threading.Lock()


def engine_metrics_read(timeout: float = 4.0):
    """One read of the serving engine's counters and the levels it showed with them, or
    None: no engine, no answer in time, or a page of no engine's. With the key: llama.cpp asks
    it on /metrics (v1.48), and SGLang and the vLLM lanes' middleware, which exempt /metrics
    from it, read past it."""
    try:
        req = urllib.request.Request(ENGINE_BASE + "/metrics", headers={"Authorization": f"Bearer {api_key()}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = r.read(4_000_000).decode("utf-8", "replace")
        counters = em.parse(text)
        return None if counters is None else (counters, em.parse_gauges(text))
    except Exception:  # noqa: BLE001 (a missing read is a gap in the window, never an error)
        return None


def serving_text_key(units=None):
    """(unit, its start) of the text engine serving now among `units` (the SGLang lanes, the
    canary's, by default), or None. The counters are one engine's: they start again from zero
    with every start of it."""
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
        enter = dict(LIFE.get("enter", {}))
    for unit in lc.TEXT_UNITS if units is None else units:
        if states.get(unit) in ("ready", "degraded", "wedged"):
            return (unit, enter.get(unit))
    return None


def _not_json(what):
    raise ValueError(f"{what} is not JSON")


def _finite_float(text):
    v = float(text)
    if v != v or v in (float("inf"), float("-inf")):
        raise ValueError(f"{text[:20]} is out of range")
    return v


PAIR_SENT_KEYS = ("affinity", "balance", "failover", "too_long", "rescued")   # the proxy's PAIR_SPREAD_WHYS


@guard
def collect_pair():
    """5 s tier, a thread of its own: the other boxes of this box's pair (docs/pair.md), each summed up by its own
    proxy and read through this box's proxy over the pair's TLS (decision 975); no box on a box alone. Each box's
    reading is its own: one that does not answer is said on its row, the others still read."""
    try:
        conf = json.loads((CONFIG_DIR / "pair.json").read_text())
        peers = conf.get("peers") if isinstance(conf, dict) else None
    except (OSError, ValueError):
        peers = None
    names = [p["name"] for p in (peers or []) if isinstance(p, dict) and isinstance(p.get("name"), str)
             and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}", p["name"])]
    boxes = {}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),   # this machine's proxy, straight
                                         urllib.request.HTTPSHandler(**PROXY_TLS))
    for name in names[:4]:
        req = urllib.request.Request(f"{PROXY_BASE}/proxy/pair/{name}/state",
                                     headers={"Authorization": f"Bearer {api_key()}"})
        try:
            with opener.open(req, timeout=8) as r:
                # no NaN or Infinity: json.dumps(STATE) would write them, and every view of this cockpit froze on
                # a frame the browser cannot parse (found in review, 2026-11-03)
                state = json.loads(r.read(1 << 20), parse_constant=_not_json, parse_float=_finite_float)
            boxes[name] = {"state": state if isinstance(state, dict) else {}}
        except urllib.error.HTTPError as e:
            msg, sent = "", None
            try:
                doc = json.loads(e.read(1 << 16))
                msg = doc.get("error", {}).get("message", "")
                sent = doc.get("sent")
            except Exception:  # noqa: BLE001 (its status says enough)
                pass
            boxes[name] = {"error": str(msg or f"HTTP {e.code}").removeprefix("keepalive-proxy: ")[:300]}
            if isinstance(sent, dict):
                # what this box sent it of a model both serve, and served while it does not answer: the tile still
                # says it (found in review, 2026-11-03); counts alone
                boxes[name]["sent"] = {k: v for k, v in sent.items() if k in PAIR_SENT_KEYS and isinstance(v, int)
                                       and not isinstance(v, bool) and 0 <= v < 1 << 53}
        except Exception as e:  # noqa: BLE001 (said on its row)
            boxes[name] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return {"node_id": "local", "boxes": boxes}


@guard
def collect_engine_metrics():
    """5 s tier: the serving engine's counters over the last 5 minutes."""
    # the vLLM lanes' too: engine_metrics.py reads their names, and a key taken among the SGLang
    # lanes alone never asked them for a page (found in review, 2026-10-20)
    key = serving_text_key(lc.TEXT_UNITS + VLLM_UNITS + tuple(LLAMACPP_LANES))
    if key is None:
        return {"node_id": "local", "lane": None}
    started = time.time()
    read = engine_metrics_read()
    now = time.time()
    with METRICS_LOCK:
        if read is not None:
            METRICS.add(now, key, read[0], started, gauges=read[1])
        stats = METRICS.stats(now) if METRICS.key == key else {"watched_s": 0.0, "requests": None}
    return {"node_id": "local", "lane": key[0], "read": read is not None, **stats}


DECODE_RE = re.compile(
    r"#running-req: (\d+).*?token usage: ([\d.]+).*?accept len: ([\d.]+)")


@guard
def collect_decode_telemetry():
    """Parse the newest scheduler lines from the serving container's log."""
    active = None
    for c in SGL_TEXT_CONTAINERS:
        if run(["docker", "ps", "-q", "-f", f"name=^{c}$"]).strip():
            active = c
            break
    if not active:
        return {"node_id": "local", "lane": None}
    tail = run(["docker", "logs", "--since", "30s", active], timeout=6,
               merge_err=True)[-8000:]
    last = None
    for line in tail.splitlines():
        if PROBE_LINE_RE.search(line):
            continue
        if PROGRESS_RE.search(line):
            LAST_PROGRESS["ts"] = time.time()
        um = USAGE_RE.search(line)
        if um:
            LAST_USAGE.update(value=float(um.group(1)), ts=time.time())
        mm = MAMBA_RE.search(line)
        if mm:
            LAST_USAGE["mamba"] = float(mm.group(1))
        m = DECODE_RE.search(line)
        if m:
            last = {"running": int(m.group(1)),
                    "token_usage": float(m.group(2)),
                    "accept_len": float(m.group(3))}
    return {"node_id": "local", "lane": active, "decode": last,
            "usage": {"tokens": LAST_USAGE["value"], "mamba": LAST_USAGE["mamba"],
                      "age": round(time.time() - LAST_USAGE["ts"], 1) if LAST_USAGE["ts"] else None}}


@guard
def collect_experts():
    """The routing counter's header, for the Experts view's rail entry, caption and readouts: whether
    the serving engine writes one, how old its last write is, and the model's shape. The counts
    themselves go to the view alone, by its own poll of /api/experts while it is open: 98 KB a
    second for 48 layers x 512 experts, which the stream must not carry to every tab."""
    out = ex.read_header(EXPERTS_FILE)
    # a counter whose writer is gone (the engine stopped, the file stays in /dev/shm) is not live
    out["live"] = bool(out.get("present")) and out.get("age", 1e9) < 5.0
    if not out.get("present"):
        # no counter yet: the view draws the layers as the checkpoint describes them, unlit
        out["shape"] = flash_local_shape()
    return out


_SHAPE_CACHE: dict = {}


def flash_local_shape():
    """The flash-local checkpoint's shape for the Experts view before any counter writes (experts.shape):
    the model the lane's unit serves, its config.json in the cache the unit mounts, and the drafter
    the unit's flags name. Read once per config file and unit text; None without the unit or the
    checkpoint on this box."""
    try:
        text = FLASH_LOCAL_UNIT_PATH.read_text(errors="replace")
        m = re.search(r"vllm serve (\S+)", text)
        if not m:
            return None
        snap = served_snapshot(text, m.group(1))[1]
        if snap is None:
            return None
        cfg_path = snap / "config.json"
        key = (str(cfg_path), cfg_path.stat().st_mtime, hash(text))
        if _SHAPE_CACHE.get("key") != key:
            _SHAPE_CACHE["shape"] = ex.shape(json.loads(cfg_path.read_text()), text)
            _SHAPE_CACHE["key"] = key
        return _SHAPE_CACHE["shape"]
    except (OSError, ValueError):
        return None


FEED_CARRY: list[dict] = []        # requests in flight at the last read, for the next one
FEED_BOOTED = [False]


@guard
def collect_feed():
    """Last requests seen by the keepalive proxy: client, path, size, outcome, guard detail,
    and every older request still in flight. The 800 newest journal lines are read every
    5 s (4,000 cost 0.7 s on the reference box); what was in flight at the last read is
    carried into the next, so a long generation stays counted after its start leaves the
    window. The first read goes back to the proxy's start: a cockpit restarted under a long
    generation saw it nowhere until it ended."""
    argv = ["journalctl", "-u", "qwen38-keepalive.service", "-n", "800", "--no-pager", "-o", "short-iso"]
    timeout = 6
    if not FEED_BOOTED[0]:
        since = run(["systemctl", "show", "qwen38-keepalive.service", "-p", "ActiveEnterTimestamp",
                     "--value", "--timestamp=unix"]).strip()
        if re.fullmatch(r"@\d+", since):
            argv = ["journalctl", "-u", "qwen38-keepalive.service", "--since", since, "-n", "20000",
                    "--no-pager", "-o", "short-iso"]
            timeout = 15
    raw = run(argv, timeout=timeout)
    FEED_BOOTED[0] = FEED_BOOTED[0] or answered(raw)      # a read that timed out is tried again
    rows = lc.feed_ages(lc.parse_feed(raw, carry=FEED_CARRY), time.time())
    FEED_CARRY[:] = [dict(r) for r in rows if r["outcome"] == "in flight"]
    return {"node_id": "local", "rows": lc.mark_probes(rows, "/v1/systemone", len(SYSTEMONE_PROBE_BODY))}


@guard
def collect_transcribe():
    """5 s tier: the NVIDIA Nemotron Transcribe lane's requests in flight, read off its own port's
    /metrics with the box's key in the header, which is read here and never sent to the page: only
    the counts and the port go out. The proxy relays the text port alone, so the Traffic view's
    table cannot show these; the page says them beside the table while the lane serves. A read that
    failed is said as one, and no count is invented for it."""
    if not transcribe_serving():
        return {"node_id": "local", "serving": False}
    port = transcribe_port()
    try:
        req = urllib.request.Request(transcribe_base() + "/metrics",
                                     headers={"Authorization": f"Bearer {api_key()}"})
        with urllib.request.urlopen(req, timeout=4) as r:
            f = llamacpp_metrics_facts(r.read(2_000_000).decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        # the status only, under "why": an "error" key would make the page treat the whole source
        # as failed and skip its handler; and an exception's text never goes out anyway, the key
        # is in the header this sent, which no error names
        return {"node_id": "local", "serving": True, "port": port, "read": False, "why": f"HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001 (no answer is the answer)
        return {"node_id": "local", "serving": True, "port": port, "read": False, "why": type(e).__name__}
    return {"node_id": "local", "serving": True, "port": port, "read": True,
            "running": f["running"], "waiting": f["waiting"]}


ZOMBIE_WINDOW = "10m"          # one window per sample: no overlap, no double count


@guard
def collect_guard():
    """The zombie guard, both sides of the wire.

    A client that gives up leaves the engine decoding unless the proxy names the
    request and aborts it in time, or reads the abandoned answer to its end. The
    engine's flood lines are the only proof of a real leak, the proxy's journal
    says what was done about it, and the engine's own environment says whether an
    abort can be addressed at all: SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES is off
    by default upstream, and without it a request lost during prefill has no name
    the engine would recognise. See CHANGELOG v1.8.4 and sglang#35255."""
    active = None
    for c in SGL_TEXT_CONTAINERS:
        if run(["docker", "ps", "-q", "-f", f"name=^{c}$"]).strip():
            active = c
            break
    zombies = lc.parse_zombies("")
    override = None
    if active:
        tail = run(["docker", "logs", "--since", ZOMBIE_WINDOW, active], timeout=10,
                   merge_err=True)
        zombies = lc.parse_zombies(tail)
        env = run(["docker", "inspect", active, "--format",
                   "{{range .Config.Env}}{{println .}}{{end}}"], timeout=6)
        override = ("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES=1" in env) if answered(env) else None
    # The banner is only printed at startup, so the version needs the whole
    # journal of the unit, not the window the counters are read over. ONE line:
    # journalctl with -g returns its matches NEWEST FIRST (plain -n is
    # chronological), so a listing read last-wins reports the OLDEST banner. It
    # did: a box running v6.13 was reported as v6.12, the version it had booted
    # nine hours earlier. -n 1 is the newest match and needs no ordering
    # assumption at all.
    banner = run(["journalctl", "-u", "qwen38-keepalive.service", "-n", "1",
                  "--no-pager", "-o", "cat", "-g", lc.GUARD_BANNER_GREP], timeout=6)
    counters = run(["journalctl", "-u", "qwen38-keepalive.service",
                    "--since", f"-{ZOMBIE_WINDOW.replace('m', 'min')}",
                    "--no-pager", "-o", "cat"], timeout=6)
    g = lc.parse_guard(counters)
    g["version"] = lc.parse_guard(banner)["version"] or g["version"]
    g["predates_abort"] = lc.version_before(g["version"], "6.14")   # the page's warning
    state, verdict = lc.guard_verdict(zombies, g, override)
    return {"node_id": "local", "lane": active, "window": ZOMBIE_WINDOW,
            "zombies": zombies, "guard": g, "override": override,
            "state": state, "verdict": verdict, "tool_targets": tool_targets_seen(),
            "resent": TOOL_TARGETS["resent"]}


# The proxy's role 8 (v6.48): the tool calls that named a host of Cohere's report over the last
# day, for the banner that says so (docs/agents-and-network.md). Read every TOOL_TARGETS_EVERY
# seconds rather than at each tick of the guard: a week of the reference box's proxy journal,
# 22,656 lines, took 0.47 s to scan (2026-10-28).
TOOL_TARGETS_EVERY = 300.0
TOOL_TARGETS = {"at": 0.0, "raw": "", "seen": {"count": 0, "last": None},
                "raw_resent": "", "resent": {"count": 0, "last": None}}


def tool_targets_seen() -> dict:
    now = time.time()
    if now - TOOL_TARGETS["at"] < TOOL_TARGETS_EVERY:
        return TOOL_TARGETS["seen"]
    # the whole day, not -g: journalctl -g ends 1 when nothing matches, as a read that failed does,
    # and without it 0 says the day was read, lines or none (a journal vacuumed after a line kept a
    # banner up a day, found in review). A read that failed (a timeout) counts the last good one
    # again, over the day as it stands now.
    raw = run(["journalctl", "-u", "qwen38-keepalive.service", "--since", "-24h", "--no-pager",
               "-o", "short-unix"], timeout=6)
    if answered(raw):
        TOOL_TARGETS["raw"] = "\n".join(ln for ln in raw.splitlines() if " TOOL TARGET " in ln)
        # the proxy's role 9 (v6.49, issue #61) from the same read of the day
        TOOL_TARGETS["raw_resent"] = "\n".join(ln for ln in raw.splitlines() if " RESENT the prompt " in ln)
    seen = lc.parse_tool_targets(TOOL_TARGETS["raw"], since=now - 86400)
    TOOL_TARGETS.update(at=now, seen=seen, resent=lc.parse_resent(TOOL_TARGETS["raw_resent"], since=now - 86400))
    return seen


def fit_verdict(ctx: int, outp: int, usable: int, prompt_cap: int, window: int = 0) -> dict:
    """Do these declared limits fit, and if not, which pair failed?

    Three independent constraints: the prompt alone must pass the proxy, which
    also applies the lane's absolute ceiling; the request that reaches the engine
    (opencode's compaction point plus one worst step, plus the answer it asks for)
    must fit the engine's window, which SGLang checks as input + max_tokens; and
    prompt plus answer must fit the pool.

    `asked` and `limit` are the pair that failed, because that is the pair the
    banner shows. Showing the worst case against the pool while the reason was
    the proxy's ceiling printed "730,000 asked, 827,968 servable" under a
    headline saying the ask was too large: two numbers that say the opposite of
    the sentence above them, which is how a true warning reads as a false alarm
    (seen on the box 2026-09-19).
    """
    if ctx > prompt_cap:
        return {"ok": False, "why": "the prompt alone exceeds what the proxy relays",
                "asked": ctx, "limit": prompt_cap}
    if window:
        reach = ctx + _oc_fit().step_margin(outp) + outp
        if reach > window:
            return {"ok": False, "why": "the prompt at opencode's compaction point plus the answer "
                                        "exceeds the engine's window",
                    "asked": reach, "limit": window}
    if ctx + outp > usable:
        return {"ok": False, "why": "prompt plus answer exceeds the pool",
                "asked": ctx + outp, "limit": usable}
    return {"ok": True, "why": "", "asked": ctx + outp, "limit": usable}


# Fit opencode's limits once the serving engine has booted, when the ones declared do not
# fit its pool (maybe_autofit). COCKPIT_AUTOFIT=0 leaves it to the Settings tab's button.
AUTOFIT = os.environ.get("COCKPIT_AUTOFIT", "1") == "1"
AUTOFIT_DONE: dict = {}          # text unit -> the activation its limits were fitted in
_OC_FIT: dict = {}               # oc-fit-limits.py, loaded once for its fit() formula


def _oc_fit():
    """oc-fit-limits.py itself, for its fit() formula, its step margin and its lane pair, so
    the check below and the tool that writes the numbers cannot disagree about what fits."""
    if "mod" not in _OC_FIT:
        spec = importlib.util.spec_from_file_location("oc_fit_limits", REPO_DIR / "oc-fit-limits.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.CONFIG_DIR = CONFIG_DIR          # the lane pair is read from this box's launcher
        _OC_FIT["mod"] = mod
    return _OC_FIT["mod"]


AUTOFIT_RAISES = "left alone: the fit would raise a declared limit"


def autofit_pair(fit: dict, ceiling: int) -> tuple[int, int] | str:
    """The pair maybe_autofit would write for this pool, or why it would write none: the
    formula could not be loaded, or the fit would raise a declared limit."""
    try:
        mod = _oc_fit()
        window = int(fit.get("window") or 0)
        # the tool's own rule (cap_for), the one its Settings button applies: the pair as a ceiling on a native window, and on
        # any window for a lane that keeps its answer budget (the Inkling 2 Mini lane, code review of v1.59.0, 2026-11-24)
        cap = mod.cap_for(fit.get("served") or "", window)
        ctx, outp = mod.fit(int(fit["pool"]), int(ceiling or 0), window, cap)
    except Exception:                               # noqa: BLE001 (the button still works)
        return "the fit formula could not be loaded"
    if ctx <= 0 or outp <= 0 or ctx > int(fit["context"]) or outp > int(fit["output"]):
        return AUTOFIT_RAISES
    return ctx, outp


def maybe_autofit(fit: dict | None, states: dict, ceiling: int) -> str:
    """Fit opencode's limits to the pool of the engine that has just booted, when the ones
    declared do not fit it, through the same action as the Settings tab's button.

    A switch writes the target's nominal pair, because the pool is only known once the
    engine is up, and on the 1M lanes that pair's worst case (923,863: the 680,000
    compaction point, one agent step of 43,863 and 200,000 of output) is above every pool
    measured (832,993 to 922,094 over sixteen 27B boots). install.sh fits after its own boot;
    nothing did after a switch and a Start from this page, so every switch left the Agent
    tab asking for more than the pool, under a warning that told the operator to press a
    button (reference box, 2026-09-23, after a switch to the uncensored target).

    Only when the declared limits do not fit, never when the fit would raise one of them
    (a number somebody set lower stays theirs), once per activation of the serving unit,
    and as a job, so it shows in the job strip and in the audit log like the button.
    While that job runs it answers "fitting", and while the engine still boots "waiting for the
    engine", for a fit it will make: the page shows both as a note, not as the warning a person
    has to act on."""
    if not AUTOFIT or not fit or fit.get("ok"):
        return "not needed"
    unit = next((u for u in lc.TEXT_UNITS if states.get(u) == "ready"), None)
    if not unit:
        # the engine reports its pool while it warms up, before its health check answers, and
        # the fit waits for ready: the page warned for those seconds anyway, up to the 30 s of
        # this collector's tier (second GX10, 2026-10-22). Only for the pool of the 27B or the
        # flash lane, the ones this fit is for: during a switch the pool read can still be the
        # last lane's for one tier. And only for a fit it will make: a pair it leaves alone got
        # the note while the engine booted, and the warning back once it was ready (found in
        # review, 2026-10-22).
        if fit.get("served") in ("qwen3.8-27b", "qwen3.8-flash-next") \
                and any(states.get(u) in lc.TRANSITIONAL - {"stopping"} for u in lc.TEXT_UNITS) \
                and isinstance(autofit_pair(fit, ceiling), tuple):
            return "waiting for the engine"
        return "no text engine is ready"
    with LIFE_LOCK:
        enter = (LIFE.get("enter") or {}).get(unit)
    if not enter or enter == "0":
        return "already handled in this activation"
    if AUTOFIT_DONE.get(unit) == enter:
        # the job is still lowering the numbers: for those seconds the page warned that a
        # session would break and named the button, after every Load of the 27B (second
        # GX10, 2026-10-22)
        with JOBS_MUTEX:
            jobs = list(JOBS.values())
        if any(j.action == "fit_opencode" and j.status == "running" for j in jobs):
            return "fitting"
        return "already handled in this activation"
    pair = autofit_pair(fit, ceiling)
    if pair == AUTOFIT_RAISES:
        AUTOFIT_DONE[unit] = enter
    if isinstance(pair, str):
        return pair
    ctx, outp = pair
    code, _ = start_action("fit_opencode", {}, origin="autofit")
    if code != 202:
        return f"not started yet ({code}): another job runs, the next tick tries again"
    AUTOFIT_DONE[unit] = enter
    add_event("guard", f"opencode limits fitted to the {int(fit['pool']):,}-token pool this boot got: "
                       f"{ctx:,} + {outp:,}, where they asked for {int(fit['worst']):,}; "
                       f"the Agent view's server restarts to read them")
    return "started"


_OCM: dict = {}


def jsonc_load(text: str):
    """A config as opencode reads it, comments and trailing commas allowed: with json.loads a
    commented config read as unreadable, and an unreadable one as empty ("none", "not
    declared") on the Settings tab (found in review, 2026-09-24). The parser is oc-merge-limits',
    the one the installer edits these files with."""
    if "load" not in _OCM:
        try:
            spec = importlib.util.spec_from_file_location("ocm_for_cockpit", REPO_DIR / "oc-merge-limits.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _OCM["load"] = mod.load
        except Exception:                               # noqa: BLE001 (an older checkout)
            _OCM["load"] = json.loads
    return _OCM["load"](text)


@guard
def collect_opencode():
    """What the installer and the switch act on: the --no-opencode marker, the config
    opencode really reads (default model, per-lane limits), the launcher and its cap."""
    off = CONFIG_DIR / "opencode.off"
    real = Path.home() / ".config/opencode/opencode.json"
    art = CONFIG_DIR / "opencode.json"
    launcher = Path.home() / ".local/bin/oc"
    out = {"node_id": "local", "enabled": not off.exists(),
           "off_note": off.read_text(errors="replace").strip()[:100] if off.exists() else None,
           "launcher": {"present": launcher.exists(), "ours": False, "cap": None, "major": None},
           "real": {"present": real.exists(), "default": None, "limits": {}},
           "artifact": {"present": art.exists(), "default": None}}
    if launcher.exists():
        txt = launcher.read_text(errors="replace")
        out["launcher"]["ours"] = "dgx-spark-qwen38" in txt
        m = re.search(r"OUTPUT_TOKEN_MAX[^0-9]*?(\d{4,7})", txt)
        out["launcher"]["cap"] = int(m.group(1)) if m else None
        # OpenCode 2's launcher (the default since v1.56.0) lifts no cap and says so: the page read "output cap ?"
        out["launcher"]["major"] = 2 if "starts OpenCode 2" in txt else 1
    # the .jsonc beside it wins over it, key by key, as opencode merges them (oc-merge-limits.py, shadow)
    for key, path in (("real", real), ("real", real.with_suffix(".jsonc")), ("artifact", art)):
        if not path.exists():
            continue
        try:
            cfg = jsonc_load(path.read_text())
        except (ValueError, OSError) as e:  # noqa: PERF203
            out[key]["error"] = str(e)[:80]
            continue
        if not isinstance(cfg, dict):
            out[key]["error"] = f"not a JSON object but a {type(cfg).__name__}"
            continue
        out[key]["default"] = cfg.get("model") or out[key]["default"]
        if key == "real":
            for prov, pv in (cfg.get("provider") or {}).items():
                if prov not in ("qwen38", "flashnext", "kolibri", "nemotron", "nemotron-super", "flash-local", "ornith-122b",
                                "flash-unsloth", "lfm25", "lfm3", "inkling", "qwen4-35b"):
                    continue
                for mid, mv in (pv.get("models") or {}).items():
                    lim = mv.get("limit") or {}
                    out["real"]["limits"][f"{prov}/{mid}"] = {"context": lim.get("context"), "output": lim.get("output")}
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
    ok, why = lc.opencode_default_follows(out["real"]["default"], states)
    out["follows"] = ok
    out["why"] = why
    # Do the declared limits fit the pool the engine actually booted with? A limit
    # larger than the pool does not fail early: the conversation grows until the
    # proxy refuses a prompt mid-session.
    with STATE_LOCK:
        info = ((STATE.get("engine_info") or {}).get("data") or {}).get("info") or {}
    pool = int(info.get("max_total_num_tokens") or 0)
    served = info.get("served_model_name") or ""
    out["fit"] = None
    if pool and served:
        prov = {"qwen3.8-27b": "qwen38", "qwen3.8-flash-next": "flashnext", "kolibri-1": "kolibri",
                "nemotron-3.5-bolt": "nemotron", "nemotron-3.5-super-vl": "nemotron-super",
                "qwen3.8-flash-next-fp4": "flash-local", "ornith-1.5-122b": "ornith-122b",
                "qwen3.8-flash-next-unsloth": "flash-unsloth", "lfm2.5-24b-a2b": "lfm25",
                "lfm3-1.7b": "lfm3", "inkling-2-mini": "inkling", "qwen4-35b-a3b": "qwen4-35b"}.get(served)
        lim = (out["real"]["limits"] or {}).get(f"{prov}/{served}") if prov else None
        if lim and lim.get("context"):
            ctx, outp = int(lim["context"]), int(lim.get("output") or 0)
            usable = int(pool * USABLE_FRAC)
            # two independent constraints: the prompt alone must pass the proxy (which
            # also applies the lane's absolute ceiling), and prompt plus answer must fit
            # the pool. The flash lane fails only the first, the FP8 lane only the second.
            ceiling = ((STATE.get("engine_info") or {}).get("data") or {}).get("prompt_ceiling_tokens") or 0
            prompt_cap = min(usable, ceiling) if ceiling else usable
            window = int(info.get("context_length") or 0)
            verdict = fit_verdict(ctx, outp, usable, prompt_cap, window)
            out["fit"] = {"pool": pool, "worst": ctx + outp, "usable": usable, "served": served,
                          "prompt_cap": prompt_cap, "window": window, "context": ctx, "output": outp,
                          **verdict}
            out["fit"]["autofit"] = maybe_autofit(out["fit"], states, ceiling)
    return out



# ── Agent tab: opencode web behind the cockpit session ───────────────────────
AGENT_ENV_FILE = CONFIG_DIR / "opencode-web.env"
# The unit install-agent.sh writes. COCKPIT_AGENT_UNIT_PATH points a test's cockpit at a unit of its own,
# as COCKPIT_AGENT_UPSTREAM does its server: the bench run on a box read that box's real unit, and its
# permission line, instead of the one it had started (agent-bench.mjs, 2026-10-23).
AGENT_UNIT_PATH = Path(os.environ.get("COCKPIT_AGENT_UNIT_PATH") or SYSTEMD_DIR / AGENT_UNIT)
AGENT_LISTENERS: list = []      # the relay's, one per address, the configured one last (agent_relay_thread)
# The relay of this very process, as it names itself to the page that asks (ar.PROBE_PATH): on a computer with a tunnel
# to two boxes, or a program of its own on the port, what answers there can be another one.
RELAY_ID = secrets.token_hex(8)
AGENT_BINARY: dict = {"key": None, "version": None}


def cookie_authed(cookie_header: str | None) -> bool:
    # every "cockpit" value counts: a browser can hold a stale one beside the fresh one
    return any(check_token(v, "sess") for v in ar.cookie_values(cookie_header, "cockpit"))


def magic_authed(headers) -> bool:
    """True when the request carries the reverse proxy's secret header (proxy.md).
    Off unless COCKPIT_MAGIC_SECRET is set; constant-time compare; a missing header
    compares against the secret rather than short-circuiting on it being absent."""
    if not MAGIC_SECRET:
        return False
    got = (headers.get(MAGIC_HEADER) or "").encode("utf-8", "replace")
    return hmac.compare_digest(got, MAGIC_SECRET.encode())


# Where browsers reached this cockpit, as they named it (Host), from requests whose session was valid and no other: a
# tunnel or a proxy can show it on another port, and the relay lets the cockpit's own pages alone frame it and ask who
# it is. A page another program serves on the same host name is never answered from here, so its port never gets in.
SEEN_AT: dict = {}
SEEN_AT_MAX = 32
SEEN_AT_LOCK = threading.Lock()
SEEN_AT_RE = re.compile(r"(?:[a-z0-9._-]{1,253}|\[[0-9a-f:.]{2,45}\])(?::\d{1,5})?")


def saw_at(host_header: str | None) -> None:
    at = (host_header or "").strip().lower()
    if not SEEN_AT_RE.fullmatch(at):
        return
    with SEEN_AT_LOCK:
        SEEN_AT.pop(at, None)
        SEEN_AT[at] = True                              # the newest last, the oldest goes first
        while len(SEEN_AT) > SEEN_AT_MAX:
            del SEEN_AT[next(iter(SEEN_AT))]


def seen_at() -> list[str]:
    with SEEN_AT_LOCK:
        return list(SEEN_AT)


def agent_config() -> "ar.RelayConfig":
    return ar.RelayConfig(upstream=ar.split_upstream(AGENT_UPSTREAM),
                          credentials=lambda: ar.read_credentials(AGENT_ENV_FILE),
                          is_authed=cookie_authed, cockpit_port=PORT,
                          magic=(MAGIC_HEADER, MAGIC_SECRET) if MAGIC_SECRET else None,
                          cockpit_public=PUBLIC_URL or None,
                          ident=RELAY_ID, seen_at=seen_at)


def relay_state() -> dict:
    """The relay as the Agent panel reads it: each address it listens on with a state of its own, and whether any
    answers. bind is the configured address, the loopback while that one is not there."""
    rows = [dict(ln.state) for ln in AGENT_LISTENERS]
    up = [r["addr"] for r in rows if r["listening"]]
    return {"id": RELAY_ID, "port": AGENT_PORT, "listeners": rows, "listening": bool(up),
            "public_url": AGENT_PUBLIC_URL or None,
            "bind": up[-1] if up else None, "error": next((r["error"] for r in reversed(rows) if r["error"]), None)}


def relay_sources(host_header: str | None) -> list[str]:
    """Where a page opened at this host may look for the relay, as agentUrls() of agent.js does: the relay's own port,
    and the port after the page's when a tunnel or a proxy moved the cockpit to another, as 30091 comes after 30090.
    Always on the host name the browser used, which the session cookie is kept for; http or, behind a proxy that speaks
    TLS, https as the page itself."""
    at = (host_header or "").strip().lower()
    if not SEEN_AT_RE.fullmatch(at):
        at = ar.LOOPBACK                                # no host a browser sends: nothing of it goes in a header
    m = re.search(r":(\d{1,5})$", at)
    pages = [int(m.group(1))] if m else [80, 443]
    ports = [AGENT_PORT] + [p + 1 for p in pages if p != PORT and p < 65535 and p + 1 != AGENT_PORT]
    return [f"{scheme}://{ar.host_name(at)}:{p}" for p in ports for scheme in ("http", "https")]


def agent_binary_version() -> str | None:
    """The version of the opencode binary the unit points at, re-read only when the
    file changes: `opencode upgrade` replaces the file, the running server keeps the
    old code until a restart, and the panel should say so."""
    try:
        exec_line = next(ln for ln in AGENT_UNIT_PATH.read_text().splitlines() if ln.startswith("ExecStart="))
        binary = Path(exec_line.split("=", 1)[1].split()[0])
        key = (str(binary), binary.stat().st_mtime_ns)
    except (OSError, StopIteration, IndexError):
        return None
    if AGENT_BINARY["key"] != key:
        out = run([str(binary), "--version"], timeout=15).strip().splitlines()
        raw = (out[-1].strip() if out else None) or None
        # OpenCode 2 prints "opencode v2.3.0" where 1.x prints the number alone (measured
        # 2026-11-14): compared raw, the panel would say "restart to serve it" forever.
        m = re.search(r"\d+\.\d+\.\d+", raw or "")
        AGENT_BINARY.update(key=key, version=m.group(0) if m else raw)
    return AGENT_BINARY["version"]


_OC_PIN_CACHE: dict = {}


def opencode_pinned(binary_version: str | None = None) -> str | None:
    """The opencode version install.sh pins, of the OpenCode this box runs: 1.x is pinned
    by OPENCODE_VERSION, OpenCode 2 by OPENCODE2_VERSION (both are GitHub release assets,
    digested the same way). The binary answers when the panel can see it; the choice marker
    from install.sh answers otherwise ("1" or "2" since v1.56.0); when neither speaks, the
    default pin is the 2.x one, because since v1.56.0 a plain ./install.sh installs it
    (decision 1546). The page and the installer must never name two versions of the same
    thing."""
    major = "2" if (binary_version or "").split(".")[0] == "2" else None
    if major is None:
        try:
            first = (CONFIG_DIR / "opencode.major").read_text().splitlines()[0].strip()
            major = first if first in ("1", "2") else "2"
        except (OSError, IndexError):
            major = "2"
    var = "OPENCODE2_VERSION" if major == "2" else "OPENCODE_VERSION"
    path = REPO_DIR / "install.sh"
    try:
        key = (path.stat().st_mtime_ns, major)
    except OSError:
        return None
    if _OC_PIN_CACHE.get("key") != key:
        m = re.search(r'^%s="\$\{%s:-([0-9.]+)\}"' % (var, var),
                      path.read_text(errors="replace"), re.M)
        _OC_PIN_CACHE.update(key=key, version=m.group(1) if m else None)
    return _OC_PIN_CACHE.get("version")


def opencode_major_choice() -> str | None:
    """The OpenCode major this box CHOSE, from install.sh's marker ("1" or "2"), None without one. A box
    marked 1 (./install.sh --opencode 1) stays on OpenCode 1 at every update while every other box serves
    OpenCode 2, the default since v1.56.0: the page says it, in an orange banner (decision 1564)."""
    try:
        first = (CONFIG_DIR / "opencode.major").read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    return first if first in ("1", "2") else None


def _ocm_module():
    if "mod" not in _OCM:
        try:
            spec = importlib.util.spec_from_file_location("ocm_for_cockpit", REPO_DIR / "oc-merge-limits.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _OCM["mod"] = mod
        except Exception:                               # noqa: BLE001 (an older checkout)
            _OCM["mod"] = None
    return _OCM["mod"]


@guard
def collect_agent():
    out = {"node_id": "local", "enabled": AGENT_PORT > 0, "relay": relay_state(),
           # for the commands the view gives to whoever cannot reach the relay from where they are
           "cockpit": {"bind": BIND, "port": PORT, "user": BOX_USER, "host": socket.gethostname()},
           "upstream": AGENT_UPSTREAM, "unit": None, "server": None, "binary": None,
           "credentials": AGENT_ENV_FILE.is_file(), "unit_installed": AGENT_UNIT_PATH.is_file(),
           "pinned": opencode_pinned(), "major_choice": opencode_major_choice()}
    if AGENT_PORT <= 0:
        # Not installed: is it because this box has no opencode at all? That changes what
        # to run (install.sh installs the pinned one; install-agent.sh only wires it up).
        # This service's own PATH may lack ~/.opencode/bin, which is where install.sh puts it.
        home_bin = Path.home() / ".opencode" / "bin" / "opencode"
        out["opencode_found"] = shutil.which("opencode") or (str(home_bin) if home_bin.is_file() else None)
        return out
    raw = run(["systemctl", "show", AGENT_UNIT, "-p", "ActiveState,SubState,UnitFileState,ExecMainStartTimestamp"])
    d = dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)
    out["unit"] = {"active": d.get("ActiveState", "?"), "sub": d.get("SubState", "?"),
                   "enabled": d.get("UnitFileState", "?"), "since": d.get("ExecMainStartTimestamp", "")}
    cfg = agent_config()
    out["server"] = ar.health(cfg)
    out["binary"] = agent_binary_version()
    out["pinned"] = opencode_pinned(out["server"].get("version") or out["binary"])
    # permission mode: what the unit file says (applies at the next start) and what
    # the running server actually serves; they differ until a restart. 1.x takes its
    # approvals in OPENCODE_PERMISSION, OpenCode 2 ignores that variable entirely and
    # reads the merged content (measured 2026-11-14); either line means AGENT_AUTO.
    try:
        out["auto"] = any(ln.startswith("Environment=") and ("OPENCODE_PERMISSION=" in ln
                          or "OPENCODE_CONFIG_CONTENT=" in ln)
                          for ln in AGENT_UNIT_PATH.read_text().splitlines())
    except OSError:
        out["auto"] = None
    if out["server"].get("healthy"):
        v = out["server"].get("version") or ""
        mod = _ocm_module()
        deny = list(mod.deny_probes()) if mod is not None else None   # one table with the installer (review 7)
        if v.split(".")[0] == "2":
            # /config answers the HTML page on 2.x (a 200 that is not JSON), and its
            # effective rules are the documents /api/config lists, last match wins;
            # guard_ok says our exfiltration denies still deny (relay helper)
            docs = ar.upstream_json(cfg, "/api/config")
            st = ar.config_docs_auto_state(docs, deny) if isinstance(docs, list) else None
            out["auto_live"] = st.get("auto") if st else None
            out["guard_ok"] = st.get("deny_ok") if st else None
        else:
            served = ar.upstream_json(cfg, "/config")
            out["auto_live"] = ar.permission_is_auto(served.get("permission")) if isinstance(served, dict) else None
    else:
        out["auto_live"] = None
    return out


def say(line: str) -> None:
    """One journal line in one write: print makes two, and those of two threads run together."""
    print(line + "\n", end="", flush=True)


def agent_relay_thread():
    """The relay's listeners, each on its own: the box's loopback at once, the configured address as soon as it exists
    (tailscale may come up after the cockpit at boot) and wherever it moves to, for the life of the process."""
    cfg = agent_config()
    AGENT_LISTENERS[:] = [ar.Listener(lambda addr, port: ar.serve(cfg, addr, port), AGENT_PORT,
                                      lambda spec=spec: ar.resolve_bind(spec),
                                      f"no address for {spec!r} yet (is tailscale up?)")
                          for spec in ar.listen_on(AGENT_BIND.strip() or ar.LOOPBACK)]
    say(f"agent relay -> {AGENT_UPSTREAM} (cockpit session required, opencode stays on loopback)")
    ar.keep_listening(AGENT_LISTENERS, lambda line: say(f"agent relay: {line}"))

# ---- "there is a newer release" ---------------------------------------------------
# The release check existed before this: /api/upstream compared the installed tag against
# the newest published one, and printed the answer in a line of the Library tab that only
# appears after someone presses a button. Nobody presses a button to discover news they
# do not know exists, so an install could sit versions behind a fix without one sign of
# it. This collector asks the same question on a slow tier and hands the answer to the
# banner strip, where the cockpit already says the things you did not go looking for.
#
# It is an outbound request the operator did not type, which this project otherwise does
# not make, so: once every six hours, to GitHub's public releases endpoint, carrying
# nothing but the cockpit's version in a User-Agent; COCKPIT_UPDATE_CHECK=0 turns it off
# and the cockpit then says nothing about releases at all. SECURITY.md states both.
UPDATE_CHECK = os.environ.get("COCKPIT_UPDATE_CHECK", "1") != "0"
_RELEASE = {"latest": None, "ts": 0.0, "fails": 0, "answered": False}


def _semver(tag):
    """(1, 15, 2) from "v1.15.2", or None from anything else. Compared as numbers because
    a string compare puts v1.9.0 after v1.15.0, and this box is often ahead of the newest
    published tag: a plain inequality would nag about an update that does not exist."""
    m = re.match(r"^v?(\d+)\.(\d+)(?:\.(\d+))?$", (tag or "").strip())
    return tuple(int(p or 0) for p in m.groups()) if m else None


def _newer(there, installed) -> bool:
    """Whether release `there` is strictly newer than `installed`, by number. "before vX", a box
    no run of vX or later recorded, is older than vX and everything after it, and says nothing
    against an older release (it may be that very one)."""
    t = _semver(there)
    if not t:
        return False
    if isinstance(installed, str) and installed.startswith("before "):
        b = _semver(installed[len("before "):])
        return bool(b and t >= b)
    h = _semver(installed)
    return bool(h and t > h)


# ---- "an update changed what the serving engine runs" -------------------------------
# An update rewrites a lane's unit (its serving command), a script the unit runs or the image
# it names, and leaves the engine that serves running, as the installers mean to: a box keeps
# answering through an update. What the update brought then applies at that lane's next start,
# and only a NOTE line of the installer's output said so (found 2026-10-16: the prefix cache
# settings v1.35.0 gives Bolt's unit waited for a restart nobody was told about).
# engine-inputs.py, the rule the installers go by, says whether the engine that serves started
# after every input it reads was written; the banner strip and the lane's Load say what is owed.
UNIT_DIR = Path(os.environ.get("COCKPIT_UNIT_DIR") or SYSTEMD_DIR)
_ENGINE_INPUTS: dict = {}
# The vLLM lanes read one file their unit does not name, the auth middleware they mount from a
# folder (vllm-lane.sh's LANE_FILES): without it here, an update of it got its NOTE from the
# installer and nothing from the cockpit (found in review, 2026-10-16). Their start guard is in
# that list too and stays out here, as engine-inputs.py has it: it runs before the engine and is
# no input of it, so a new guard restarts nothing (docs/engine-restarts.md).
VLLM_UNITS = ("qwen38-kolibri.service", "qwen38-nemotron.service", "qwen38-nemotron-super.service",
              "qwen38-flash-local.service", "qwen38-ornith-122b.service", "qwen38-lfm3.service")
VLLM_LANE_FILES = ("vllm-auth/vllm_engine_auth.py",)
# Each systemctl or docker call engine-inputs.py makes for this collector: a docker that no
# longer answers held the whole 30 s tier with it, every panel of that tier frozen exactly
# when the cockpit is the way to see what is wrong (found in review, 2026-10-16).
ENGINE_INPUTS_TIMEOUT_S = 5.0


def _engine_inputs():
    if "mod" not in _ENGINE_INPUTS:
        spec = importlib.util.spec_from_file_location("engine_inputs_for_cockpit", REPO_DIR / "engine-inputs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ENGINE_INPUTS["mod"] = mod
    return _ENGINE_INPUTS["mod"]


def _owed_reason(unit: str, why: str) -> str | None:
    """What a "no:" of engine-inputs.py says, in words for the page, or None when it says
    nothing an update did (a unit that is not active, a lane with no container to compare)."""
    m = re.match(r"^no: (.+) changed after \S+ started$", why)
    if m:
        f = Path(m.group(1))
        if f.name == unit or f.parent.name.endswith(".service.d"):
            return "Its unit changed (what it runs and how)"
        return f"{f.name} changed (a file it reads when it starts)"
    if why.startswith("no: container ") and "runs another image" in why:
        return "Its image changed"
    return None


def stale_engines() -> dict:
    """{unit: reason} for each engine that serves while an update changed what it starts with.
    Empty when nothing is owed, or when engine-inputs.py cannot be read: a box without it says
    nothing rather than fail."""
    try:
        ei = _engine_inputs()
    except Exception:  # noqa: BLE001
        return {}
    out, hf = {}, str(Path.home() / ".cache/huggingface")
    for unit in UNITS:
        path = UNIT_DIR / unit
        if unit == "qwen38-keepalive.service" or not path.is_file():
            continue
        extra = [str(CONFIG_DIR / f) for f in VLLM_LANE_FILES] if unit in VLLM_UNITS else []
        # The Flash FP4-Local lane's DFlash2 capture plugin, which its unit mounts read-only at
        # /opt/df2-plugin and puts on the engine's PYTHONPATH when it serves the lane's
        # flash-local-dflash2 target: the engine reads it at its start, so a change of any file
        # of its copy owes a restart, counted the way the lane's key middleware is (no copy where
        # the target has not been installed, and nothing to count then).
        if unit == "qwen38-flash-local.service":
            plugin = CONFIG_DIR / "flash-local-dflash2"
            extra += sorted(str(f) for f in plugin.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
        try:
            reason = _owed_reason(unit, ei.running(str(path), str(CONFIG_DIR), hf, [],
                                                   extra=extra, timeout=ENGINE_INPUTS_TIMEOUT_S))
        except subprocess.TimeoutExpired:
            break  # systemd or docker did not answer in time: nothing more is claimed this round
        except Exception:  # noqa: BLE001
            continue
        if reason:
            out[unit] = reason
    return out


def refresh_owed():
    """stale_engines() into the update tier's last answer now, the rest of that answer as it
    was. After a restart or a switch the tier's answer was up to 30 s old: the engine just
    restarted still read as owed one, and its card offered the restart again over the boot it
    had started (found in review, 2026-10-17)."""
    owed = stale_engines()
    with STATE_LOCK:
        cur = (STATE.get("update") or {}).get("data")
        if not isinstance(cur, dict):
            return
        cur = dict(cur)
        if owed:
            cur["stale_engines"] = owed
        else:
            cur.pop("stale_engines", None)
        STATE["update"] = {"data": cur, "ts": time.time()}


# This box against what its clone recommends (v1.36.0, 2026-10-17): conformity.py's plan for the
# text lane the box serves from, with nothing set on a command line, so the same list the next
# ./install.sh prints before its first step. Read again only once a file it reads has changed:
# the units of the two text lanes, of the proxy and of the Kolibri, image, video and Unsloth GGUF
# lanes, the flash launcher, installed.json, the API key (whose date is the age of a box with no
# record), the clone's install.sh, the installers conformity.py reads (its SIDE) and CHANGELOG.md.
_CONFORM_CACHE: dict = {}


def _mtime_ns(path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def conformity_state():
    """{release, lane, items} or None when conformity.py cannot say (never a failed panel).
    items: [{group (moves, yours, site), knob, value, recommended, why, old}]."""
    try:
        mod = _conformity()
        rec = mod.load_record(CONFIG_DIR)[0]
        lane = (rec or {}).get("lane")
        if lane not in ("27b", "flash"):
            try:
                noted = (CONFIG_DIR / "text-lane").read_text().strip()
            except OSError:
                noted = ""
            lane = "flash" if noted == "qwen38-flash.service" else "27b"
        files = ([UNIT_DIR / n for n in ("qwen38-sglang.service", "qwen38-flash.service", "qwen38-keepalive.service",
                                         "qwen38-kolibri.service", "qwen38-image.service", "qwen38-video.service",
                                         # conformity.py's observe reads the Unsloth GGUF lane's unit (v1.49): its mtime
                                         # is part of what the plan depends on, so it busts the cache too
                                         "qwen38-flash-unsloth.service")]
                 + [CONFIG_DIR / n for n in ("launch-flash.sh", "installed.json", "api-key", "text-lane")]
                 # the installers conformity.py reads (its SIDE): a list of them here missed the Unsloth GGUF lane's,
                 # whose default and two targets observe reads (second review of v1.49.0)
                 + [REPO_DIR / n for n in sorted({"install.sh", "CHANGELOG.md"}
                                                 | {script for script, _ in mod.SIDE.values()})])
        key = (lane,) + tuple(_mtime_ns(f) for f in files)
        if _CONFORM_CACHE.get("key") != key:
            items = mod.plan(CONFIG_DIR, lane, {}, repo_dir=REPO_DIR, units_dir=UNIT_DIR)
            _CONFORM_CACHE.update(key=key, value={"release": mod.clone_release(REPO_DIR), "lane": lane, "items": items})
        return _CONFORM_CACHE["value"]
    except Exception:  # noqa: BLE001 (what cannot be read is not said, never a failed panel)
        return None


@guard
def collect_update():
    """{installed, clone, behind_clone, latest, behind, install_running, stale_code, stale_engines,
    conformity}.
    Every field past the first three is optional: a box with no network, or one that opted out,
    reports what it knows and claims nothing else."""
    out = release_state()
    running = install_running()
    if running:
        out["install_running"] = running
    stale = code_is_stale()
    if stale:
        out["stale_code"] = stale
    owed = stale_engines()
    if owed:
        out["stale_engines"] = owed
    conform = conformity_state()
    if conform is not None:
        out["conformity"] = conform
    if not UPDATE_CHECK:
        out["checked"] = False
        return out
    now = time.time()
    # A failing check backs off instead of retrying every tier: an offline box should not
    # spend a request every thirty seconds learning it is still offline. It backs off from
    # ONE MINUTE, not from an hour, because of where the first failure actually happens:
    # this unit starts in the same second network-online.target does (measured on the
    # reference box, 2026-09-22), so the very first probe of a fresh boot is the one most
    # likely to find no route, and an hour-scale first step left a box that had just
    # rebooted unable to learn about an update for two hours. A minute, then two, four,
    # eight, up to six hours.
    # An answer is a success whatever its tag says: a release tagged outside semver left
    # the check neither answered nor failed, so it asked again every minute, the whole of
    # GitHub's anonymous budget of 60 an hour (found in review, 2026-09-24).
    age = 21600.0 if _RELEASE["answered"] else min(60.0 * 2 ** max(0, _RELEASE["fails"] - 1), 21600.0)
    if now - _RELEASE["ts"] >= age:
        _RELEASE["ts"] = now
        try:
            j = _get_json("https://api.github.com/repos/hasso5703/alzeo/releases/latest", timeout=8.0)
            tag = (j.get("tag_name") or "").strip()
            _RELEASE.update(answered=True, fails=0)
            if _semver(tag):
                _RELEASE["latest"] = tag
        except Exception:  # noqa: BLE001 (an update check must never be a failure mode)
            _RELEASE["fails"] += 1
    out["latest"] = _RELEASE["latest"]
    # Strictly newer, never merely different: this repo is developed on a box that runs it,
    # and that box is regularly ahead of the newest tag.
    out["behind"] = _newer(_RELEASE["latest"], out["installed"])
    return out


@guard
def collect_repo():
    def g(*args):
        return run(["git", "-C", str(REPO_DIR), *args]).strip()
    # keepalive proxy: version of the deployed file and whether it is the repo's copy
    proxy = {"version": None, "same_as_repo": None}
    try:
        deployed = (CONFIG_DIR / "keepalive-proxy.py").read_bytes()
        # the first line of its history, the latest, wherever it sits: read in the first 4,000 bytes, it was past them
        # since v1.40.7, and Lanes and Settings said "unknown" (found in review, 2026-11-03). Without one, the version
        # its docstring names on its first line, which lagged the history in a few early releases
        m = (re.search(rb"\nv(\d+\.\d+):", deployed)
             or re.search(rb'"""Keepalive proxy[^\n]*?\(v(\d+\.\d+)\)', deployed[:800]))
        proxy["version"] = "v" + m.group(1).decode() if m else None
        repo_copy = (REPO_DIR / "keepalive-proxy.py").read_bytes()
        proxy["same_as_repo"] = hashlib.sha256(deployed).hexdigest() == hashlib.sha256(repo_copy).hexdigest()
    except OSError:
        pass
    # ONE git status for both facts. run() swallows a timeout into "", so two
    # calls can disagree on a loaded box and the panel would then call a
    # modified tree clean, which is the sentence this split exists to make true.
    porcelain = run(["git", "-C", str(REPO_DIR), "status", "--porcelain"])
    ok = answered(porcelain)
    status = porcelain.splitlines()
    return {"node_id": "local",
            "head": g("log", "-1", "--format=%h %s"),
            "branch": g("branch", "--show-current"),
            "tag": g("describe", "--tags", "--abbrev=0"),
            # Tracked changes and untracked files are two different facts, and
            # only the first one means the served code diverges from the repo.
            # --porcelain counts both, so a stray screenshot dropped in the
            # checkout used to report the working tree as modified (seen
            # 2026-09-17 with a downloaded .png).
            "dirty": any(not l.startswith("??") for l in status if l) if ok else None,
            "untracked": sum(1 for l in status if l.startswith("??")) if ok else None,
            "proxy": proxy}


def _guard_failed(err: str):
    """One event per failure streak, then silence: the next line is the recovery."""
    POOL_GUARD_STATE["fails"] += 1
    POOL_GUARD_STATE["last_err"] = err
    POOL_GUARD_STATE["last_fail"] = time.time()
    if POOL_GUARD_STATE["fails"] == 1:
        add_event("guard", f"pool guard: could not flush the prefix cache ({err}); "
                           f"backing off, it will try again when the engine is quiet")


VAR2TARGET = {"STOCK_REV": "stock", "UNC_REV": "uncensored", "FP8_REV": "fp8",
              "UNCFP8_REV": "uncensored-fp8", "ARETE_REV": "arete", "DAISYROSE_REV": "daisyrose", "FLASH_REV": "flash",
              "FLASH_NVDA_REV": "flash-nvda", "FLASH_UNC_REV": "flash-uncensored", "LFM25_REV": "lfm25",
              "INKLING_REV": "inkling", "QWEN4_35B_REV": "qwen4-35b"}
UNIT_PATHS = {"qwen38-sglang.service": SYSTEMD_DIR / "qwen38-sglang.service",
              "qwen38-flash.service": CONFIG_DIR / "launch-flash.sh",
              "qwen38-lfm25.service": LFM25_UNIT_PATH,
              "qwen38-inkling.service": INKLING_UNIT_PATH,
              "qwen38-qwen4-35b.service": QWEN4_35B_UNIT_PATH}
UNIT_TARGET_CACHE: dict = {}


def unit_target(unit: str) -> dict:
    """{model, target} the unit is configured for, from its own file. Cached on mtime."""
    if unit == "qwen38-image.service":
        # the model is read from the unit, so a lane installed with IMAGE_MODEL= reports
        # what it really serves; the Turbo is its own target (./switch-model.sh image-turbo)
        model = _image_unit_flag("--model-path", "Qwen/Qwen-Image-2.1") \
            if IMAGE_UNIT_PATH.exists() else None
        target = ("image-turbo" if model == IMAGE_TURBO_MODEL else "image") if model else None
        return {"model": model, "target": target}
    if unit == IMAGE_H3_UNIT:
        # one checkpoint, one target, read from the unit as the image lane's
        model = hf_repo_of(_image_unit_flag("--model-path", "MiniMaxAI/MiniMax-H3-Image", IMAGE_H3_UNIT_PATH)) \
            if IMAGE_H3_UNIT_PATH.exists() else None
        return {"model": model, "target": "image-h3" if model else None}
    if unit == KOLIBRI_UNIT:
        # two checkpoints of one lane, named in its unit as <repo> --revision <sha>
        try:
            text = KOLIBRI_UNIT_PATH.read_text(errors="replace")
        except OSError:
            return {"model": None, "target": None}
        m = re.search(r"(\S+) --revision [0-9a-f]{40}", text)
        model = m.group(1) if m else None
        target = ("kolibri-nvfp4" if model and "NVFP4" in model.upper() else "kolibri") if model else None
        return {"model": model, "target": target}
    if unit == FLASH_LOCAL_UNIT:
        # two targets of one lane: the flash-local-dflash2 one names the DFlash2 drafter in its
        # speculative config, the checkpoint in its vllm serve line, as the other b12x lanes
        try:
            text = FLASH_LOCAL_UNIT_PATH.read_text(errors="replace")
        except OSError:
            return {"model": None, "target": None}
        m = re.search(r"vllm serve (\S+) --revision [0-9a-f]{40}", text)
        model = m.group(1) if m else None
        dflash = re.search(r"--speculative-config\.method dflash\b", text)
        target = ("flash-local-dflash2" if dflash else "flash-local") if model else None
        return {"model": model, "target": target}
    if unit in TABLE_LANES:
        # one checkpoint for each lane, named in its unit as <repo> --revision <sha>
        try:
            text = nemotron_unit_path(unit).read_text(errors="replace")
        except OSError:
            return {"model": None, "target": None}
        m = re.search(r"(\S+) --revision [0-9a-f]{40}", text)
        model = m.group(1) if m else None
        return {"model": model, "target": TABLE_LANES[unit][1] if model else None}
    if unit in LLAMACPP_LANES:
        # its checkpoint, named in its unit by the path of its first GGUF part in the cache's snapshot (llama-server
        # takes files, not a repository and a revision): the repository its folder names, and the target the folder
        # of that repository names (two quantizations of one repository, v1.49)
        try:
            text = FLASH_UNSLOTH_UNIT_PATH.read_text(errors="replace")
        except OSError:
            return {"model": None, "target": None}
        m = re.search(r"\s-m\s+(/root/\.cache/huggingface/hub/models--([^/\s]+)/snapshots/[0-9a-f]{40}/\S*)", text)
        model = m.group(2).replace("--", "/") if m else None
        return {"model": model, "target": llamacpp_target(unit, m.group(1))[0] if m else None}
    if unit == TRANSCRIBE_UNIT:
        # one checkpoint, one target: the repository of the GGUF its engine's -m names in the cache's snapshot
        try:
            text = TRANSCRIBE_UNIT_PATH.read_text(errors="replace")
        except OSError:
            return {"model": None, "target": None}
        m = re.search(r"\s-m\s+/root/\.cache/huggingface/hub/models--([^/\s]+)/snapshots/[0-9a-f]{40}/\S*", text)
        model = m.group(1).replace("--", "/") if m else None
        return {"model": model, "target": "transcribe" if model else None}
    if unit in BESIDE_LANES.values():
        # one checkpoint, one target: the repository whose snapshot its engine's --model-id names
        # (the unit is this lane's only record, like the speech lane's)
        try:
            text = beside_path(unit).read_text(errors="replace")
        except OSError:
            return {"model": None, "target": None}
        model = embed_unit_model(text)
        return {"model": model, "target": next(t for t, u in BESIDE_LANES.items() if u == unit) if model else None}
    if unit == "qwen38-video.service":
        # one checkpoint, one target, same rule as the image lane
        model = _video_unit_flag("--model-path", "MiniMaxAI/MiniMax-H3") \
            if VIDEO_UNIT_PATH.exists() else None
        return {"model": model, "target": "video" if model else None}
    path = UNIT_PATHS.get(unit)
    if not path:
        return {"model": None, "target": None}
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {"model": None, "target": None}
    hit = UNIT_TARGET_CACHE.get(unit)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return {"model": None, "target": None}
    m = re.search(r"--model-path\s+(\S+)", text)
    model = m.group(1) if m else None
    target = None
    for var, repo in rg.PIN_MODELS.items():
        if repo == model and var in VAR2TARGET:
            target = VAR2TARGET[var]
            break
    out = {"model": model, "target": target}
    UNIT_TARGET_CACHE[unit] = (mtime, out)
    return out


def containers_now() -> dict:
    with STATE_LOCK:
        return ((STATE.get("containers") or {}).get("data") or {}).get("containers") or {}


def monotonic_now() -> float:
    return float(Path("/proc/uptime").read_text().split()[0])


# The boot a text lane is expected to take when this box has recorded none of its own
# (the reference box's medians, as the page's READY_DEFAULT), and the grace after it
# during which "fired up but not answering" still reads as the warm-up it usually is.
# The Liquid AI LFM2.5 24B-A2B lane's, its one boot measured (286 s on 2026-11-14), until the box records its own; the
# Inkling 2 Mini lane's, the middle of its five starts rounded up (median 179 s, 127 to 226 s on 2026-12-01); the Qwen4
# 35B-A3B lane's, the middle of its five starts with its DFlash2 draft rounded up (median 571 s, 549 to 583 s on
# 2026-12-04, in a container of the bench's own with the unit's flags).
TEXT_BOOT_DEFAULT_S = {"qwen38-sglang.service": 540.0, "qwen38-flash.service": 780.0,
                       "qwen38-lfm25.service": 290.0, "qwen38-inkling.service": 180.0,
                       "qwen38-qwen4-35b.service": 580.0}
WARMUP_GRACE_S = 300.0
# How long the other sampler tiers wait for the first health sample (start_samplers): the
# engine is asked /v1/loads then, when idle, /health, 3 s and 4 s at most.
FIRST_HEALTH_WAIT_S = 10.0


def preflight_said(unit: str, invocation: str):
    """What the start guards last wrote in this run of the unit (engine-preflight.sh, and the
    flash launcher's question to the GPU): its journal, not the container's log, as while the
    guard waits there is no container. None when they said nothing. Read without -n: journalctl
    255 prints the lines -g finds newest first once -n is given too, and the guard's first word
    was taken for its last (a flash lane that cannot start read "failed", 2026-10-19)."""
    if not invocation:
        return None
    return lc.parse_preflight(run(["journalctl", "-u", unit, f"_SYSTEMD_INVOCATION_ID={invocation}",
                                   "-o", "cat", "--no-pager", "-g", "preflight: "],
                                  timeout=5).splitlines())


def scheduler_alive(container: str):
    """True when the engine's container runs its scheduler, False when it runs without it,
    None when its process list cannot be read (then nothing is decided from it). docker top
    refuses a field list without the PID ("Couldn't find PID field in ps output"): asked for
    `comm` alone it never answered, and no zombie was ever seen (the reference box, a real
    one, 2026-10-01)."""
    out = run(["docker", "top", container, "-eo", "pid,comm"], timeout=6)
    rows = [ln.split(None, 1) for ln in str(out).splitlines()[1:]]
    names = [row[1].strip() for row in rows if len(row) == 2]
    if not getattr(out, "ok", True) or not names:
        return None
    return any(n.startswith("sglang::schedul") for n in names)


# Decision 1049 (2026-11-04): the restarts this cockpit makes to recover an engine (autoheal, zombie) are said to the
# proxy, which reads this file (keepalive-proxy.py, recovery_runs). Only run_job writes it, under JOB_LOCK, around the
# systemctl it runs (decision 1058)
RECOVERY_FILE = CONFIG_DIR / "recovery-restarts.json"


def _recovery_marks() -> dict:
    try:
        marks = json.loads(RECOVERY_FILE.read_text())
    except (OSError, ValueError):
        return {}
    return marks if isinstance(marks, dict) else {}


def _write_recovery_marks(marks: dict) -> None:
    # one writer (run_job, under JOB_LOCK): one temp file, then one rename, so the proxy reads a whole file or the one
    # before; removed when either fails, where names per thread piled up (the 6th and 7th reviews of v1.43.0)
    tmp = RECOVERY_FILE.with_name(RECOVERY_FILE.name + ".tmp")
    try:
        tmp.write_text(json.dumps(marks))
        os.replace(tmp, RECOVERY_FILE)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass


def mark_recovery(unit: str, invocation: str, why: str) -> None:
    """Say to the proxy, before the restart runs, that this cockpit restarts unit to recover its engine (the autoheal,
    the zombie restart), which run (its InvocationID) and when. The proxy then binds the request that may have wedged it
    (decision 1019) even when the restart loads a checkpoint an update or a switch staged ("next start loads"), which it
    took for the Load of that checkpoint, an order that binds nothing (decision 1041; the 4th review of v1.43.0,
    2026-11-04). The run named, a later Load of the same unit is never taken for this recovery, and the proxy takes no
    mark older than 10 minutes. Called by run_job alone. A file that cannot be written says nothing."""
    if not invocation:
        return
    marks = _recovery_marks()
    marks[unit] = {"invocation": invocation, "at": round(time.time(), 3), "why": why}
    _write_recovery_marks(marks)


def forget_recovery(unit: str, invocation: str) -> None:
    """The mark of a recovery whose restart failed (systemctl's exit code, a refused sudo, a timeout): left, it made a
    later Load of the same run a recovery, which binds what it ends (the 5th and 6th reviews of v1.43.0, 2026-11-04)."""
    marks = _recovery_marks()
    if (marks.get(unit) or {}).get("invocation") == invocation:
        del marks[unit]
        _write_recovery_marks(marks)


LAST_RUN: dict = {}           # unit -> its InvocationID at the lifecycle tick's last read (decision 1049)


def restart_due(unit: str, invocation: str) -> bool:
    """True while systemd has a restart of unit queued or running (its job reads "restart", then "start" once its stop is
    done: systemd's job.c patches it so), once its run is another than invocation, or when systemd does not answer: a
    systemctl that failed after PID 1 took the job (sd-bus's timeout under memory pressure) restarted it all the same, and
    its mark, removed, let that restart read as an order (the 7th review of v1.43.0, 2026-11-04). Its silence read as no
    restart removed the mark in that very case (the 8th review, 2026-11-05): kept, a mark counts only for a restart that
    leaves active, or changes the unit's state, within RECOVERY_START_S of it (keepalive-proxy.py)."""
    jobs = run(["systemctl", "list-jobs", "--no-legend", "--no-pager", unit])
    if not answered(jobs):
        return True
    if any(f[1:3] in ([unit, "restart"], [unit, "start"]) for f in (ln.split() for ln in jobs.splitlines())
           if len(f) >= 3):
        return True
    now = unit_invocation(unit)
    return now is None or (bool(now) and now != invocation)


def unit_invocation(unit: str) -> str | None:
    """The unit's run now, its InvocationID; "" when systemd says none, None when it does not answer."""
    raw = run(["systemctl", "show", unit, "-p", "InvocationID"])
    if not answered(raw):
        return None
    return dict(ln.split("=", 1) for ln in raw.splitlines() if "=" in ln).get("InvocationID", "")


_ON_DEMAND_LANES: dict = {}


def on_demand_lanes() -> dict:
    """The lanes a box holds only when it asked for them, by unit: lane_registry.py's list, each
    with its own installer (install.sh's two text lanes are every box's own). The registry is the
    one place that says what each lane is, so a lane added there is guarded in collect_lifecycle
    the day it is added, not the day a review finds its card on a box that lacks its unit (found
    in review, 2026-11-19: the LFM2.5 lane had no guard). Read once: none of it changes while the
    cockpit runs."""
    if "lanes" not in _ON_DEMAND_LANES:
        try:
            spec = importlib.util.spec_from_file_location("lane_registry_for_cockpit", REPO_DIR / "lane_registry.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _ON_DEMAND_LANES["lanes"] = {f["unit"]: lane for lane, f in mod.LANES.items()
                                         if f["installer"] != "install.sh"}
        except Exception:  # noqa: BLE001 (a registry that cannot be read guards nothing, never a dead panel)
            _ON_DEMAND_LANES["lanes"] = {}
    return _ON_DEMAND_LANES["lanes"]


def on_demand_unit_path(unit: str) -> Path:
    """The unit file of a lane installed on demand: the module's own constant for it when it has
    one (tests move those), the directory every unit lives in otherwise."""
    lane = on_demand_lanes().get(unit, "")
    named = globals().get(lane.replace("-", "_").upper() + "_UNIT_PATH") if lane else None
    return named if isinstance(named, Path) else SYSTEMD_DIR / unit


# ── A start, followed: what moves, what it leaves behind (the rules are lifecycle.py's) ─────────────────────
CGROUP_DIR = Path("/sys/fs/cgroup")
BOOT_WATCH: dict = {}          # unit -> the start it is in: its life, its first reads, lc.boot_watch's own
NOTED_READY: dict = {}         # unit -> the life whose ready the history already has
WATCHED_FROM_S = 15.0          # a start seen this soon after it began was watched from its beginning
# what a line of an engine's log may hold that is nobody else's: a key by its name, a Hugging Face token
_SECRETS = re.compile(r"""((?:api[-_]?key|token|secret|password)["']?\s*[=:]\s*["']?)[^\s"',)}]+|\bhf_[A-Za-z0-9]{20,}""", re.I)


def masked_line(line: str) -> str:
    key = api_key()
    if key:
        line = line.replace(key, "<masked>")
    return _SECRETS.sub(lambda m: (m.group(1) or "") + "<masked>", line)


def lane_cgroup(unit: str) -> Path | None:
    """The cgroup of what a lane runs: its container's, which docker names by the container's id, or its unit's for a lane
    that runs natively. None when it is not there (another cgroup driver, cgroup v1)."""
    cont = UNIT2CONT.get(unit)
    if cont is None:
        own = CGROUP_DIR / "system.slice" / unit
        return own if own.is_dir() else None
    cid = CONTAINER_ID.get(cont)
    if not cid or not cid.isalnum():
        return None
    return next((hit for pat in (f"system.slice/docker-{cid}*.scope", f"docker/{cid}*") for hit in CGROUP_DIR.glob(pat)), None)


def cgroup_reads(cg: Path | None) -> dict:
    """{read, written, own}: the bytes the lane read and wrote on disks and the memory it holds, None when unread."""
    out = {"read": None, "written": None, "own": None}
    if cg is None:
        return out
    try:
        stat = (cg / "io.stat").read_text()
        out.update({k: sum(int(x) for x in re.findall(rf"\b{f}=(\d+)", stat)) for k, f in (("read", "rbytes"), ("written", "wbytes"))})
    except OSError:
        pass
    try:
        out["own"] = int((cg / "memory.current").read_text())
    except (OSError, ValueError):
        pass
    return out


def checkpoint_bytes(unit: str) -> int | None:
    """The bytes of the weight files in the snapshot a lane's unit names, None for a lane that loads a part of its
    repository (the GGUF, video and H3-Image lanes) or a checkpoint that cannot be found."""
    what = unit_target(unit)
    if what.get("target") in ("video", "image-h3", "transcribe") or unit in LLAMACPP_LANES:
        return None
    try:
        text = (UNIT_PATHS.get(unit) or on_demand_unit_path(unit)).read_text(errors="replace")
        model = what.get("model")
        snap = served_snapshot(text, model)[1] if model and not model.startswith(("/", ".")) else None
        return sum(p.stat().st_size for p in snap.rglob("*.safetensors")) or None if snap else None
    except OSError:
        return None


def gpu_now(max_age: float = 15.0) -> dict:
    """The GPU panel's last read, {} when it is older than that."""
    with STATE_LOCK:
        wrap = STATE.get("gpu") or {}
    return (wrap.get("data") or {}) if time.time() - wrap.get("ts", 0.0) <= max_age else {}


def proc_mib(p: dict) -> int:
    m = re.match(r"(\d+) MiB", str(p.get("mem", "")))
    return int(m.group(1)) if m else 0


def foreign_procs(unit: str, cg: Path | None, procs: list) -> list[dict]:
    """The processes that hold 1 GiB of GPU memory or more and are not this lane's, told by their cgroup."""
    out = []
    for p in procs if cg is not None else []:
        try:
            path = Path(f"/proc/{p['pid']}/cgroup").read_text()
        except OSError:
            continue
        if proc_mib(p) >= 1024 and cg.name not in path:
            out.append({"name": p.get("name"), "pid": p["pid"], "bytes": proc_mib(p) * 2 ** 20})
    return out


def follow_start(unit: str, state: str, life: str, elapsed: float, usual: dict, history: dict, target, held: bool) -> dict:
    """One tick of a start the cockpit follows: what the page says of it (lc.boot_watch's level, and the facts)."""
    now, gpu = mono(), gpu_now()
    avail = mem_available_gib()
    avail = None if avail is None else int(avail * 2 ** 30)
    w = BOOT_WATCH.get(unit)
    if not w or w["life"] != life:
        seen = elapsed <= WATCHED_FROM_S
        w = BOOT_WATCH[unit] = {"life": life, "at": time.time() - elapsed, "t0": now - elapsed, "avail0": avail if seen else None, "said": False,
                                "line0": LOG_LINE.get(unit) if not seen else None, "target": target, "watch": {}, "cg": None}
    if w["cg"] is None or not w["cg"].is_dir():
        w["cg"] = lane_cgroup(unit)
    reads = cgroup_reads(w["cg"])
    line = LOG_LINE.get(unit)
    if line and line[1] < now - elapsed - 2:
        line = None                                  # another start's
    procs = gpu.get("procs")
    sample = {"t": now, "avail": avail, "line": line[0] if line else None, "use": gpu.get("use_pct"),
              "watts": gpu.get("power_w"), "gpu_mem": None if procs is None else sum(map(proc_mib, procs)) * 2 ** 20, **reads}
    clock = gpu.get("held") if (gpu.get("held") or {}).get("unit") == unit else None
    xids = [x for t, x in KERNEL_SEEN["xid"] if t >= w["at"]]
    out = lc.boot_watch(w["watch"], sample, state=state, elapsed=elapsed, usual=usual, fault=bool(clock or xids), held=held)
    if state in lc.STILL_STATES and "size" not in w:
        w["size"] = checkpoint_bytes(unit)
    last = lc.last_start(history, unit)
    say = {"level": out["level"], "still_s": out["still_s"], "line": masked_line(line[0]) if line else None,
           "line_age": round(now - line[1]) if line else None, "line_least": bool(line) and line == w["line0"],
           "taken": w["avail0"] - avail if None not in (w["avail0"], avail) else None,
           "took": (last or {}).get("took"), "read": reads["read"], "size": w.get("size"),
           "read_rate": out["rates"]["read"], "mem_rate": out["rates"]["memory"], "gpu_w": gpu.get("power_w"),
           "gpu_use": gpu.get("use_pct"), "causes": [], "todo": []}
    if out["level"] != "normal":
        disk = None
        if state in lc.STILL_STATES and w.get("size") and out["rates"]["read"] and 0 < reads["read"] < w["size"] \
                and out["rates"]["read"] < 20e6:
            disk = {"rate": out["rates"]["read"], "read": reads["read"], "size": w["size"]}
        facts = dict(held=clock, driver=gpu.get("driver") or nvidia_driver(), kernel=os.uname().release, last=last)
        say["causes"] = lc.boot_causes(**facts, smi=gpu.get("smi"), foreign=foreign_procs(unit, w["cg"], procs or []),
                                       xid={"n": len(xids), "last": xids[-1]} if xids else None,
                                       refused=sum(1 for t in KERNEL_SEEN["refused"] if t >= w["at"]), disk=disk)
        say["pace_s"] = lc.boot_pace(out["rates"], w.get("size")) if state in lc.STILL_STATES else None
        if out["level"] == "still":
            say["todo"] = lc.boot_todo(**facts)
            if not w["said"]:
                w["said"] = True
                add_event("boot", f"{unit.replace('.service', '')}: it barely moves while {lc.STATE_WORDS[state]}"
                          + (f"; {say['causes'][0]}" if say["causes"] else ""))
    return say


def note_ready(unit: str, life: str, history: dict, target, elapsed, watched: bool) -> dict:
    """A start that served, in the history once: when, under which driver and kernel, how long it took when this cockpit
    saw it begin, and what it took. The one that came with the box is in it too, which no cockpit saw begin."""
    if not life or NOTED_READY.get(unit) == life:
        return history
    NOTED_READY[unit] = life
    w, avail = BOOT_WATCH.get(unit) or {}, mem_available_gib()
    took = w["avail0"] - int(avail * 2 ** 30) if w.get("life") == life and w.get("avail0") and avail is not None else None
    history = lc.record_start(history, unit, {
        "run": life, "at": round(time.time() - (elapsed or 0.0)), "end": round(time.time(), 1), "s": round(elapsed, 1) if elapsed and watched else None,
        "target": target, "driver": gpu_now(60.0).get("driver") or nvidia_driver(), "kernel": os.uname().release,
        "took": took, "read": cgroup_reads(w.get("cg")).get("read") if w.get("life") == life else None})
    save_history(history)
    return history


def note_cut(unit: str, was: str, st: dict, history: dict) -> dict:
    """A start that ended before it was ready, in the history and the timeline: after how long, at which stage, under
    which driver. A crash loop's attempts count in the history and say themselves once in the timeline."""
    w = BOOT_WATCH.pop(unit, None)
    if not w:
        return history
    last = lc.last_cut(history, unit) or {}
    cut = {"run": w["life"], "at": round(w["at"]), "end": round(time.time(), 1), "s": round(mono() - w["t0"], 1), "stage": was,
           "target": w["target"],
           "how": "stopped" if st["state"] in ("stopping", "stopped") else "failed",
           "still": bool((w["watch"] or {}).get("still_at")), "driver": gpu_now(60.0).get("driver") or nvidia_driver(),
           "kernel": os.uname().release}
    history = lc.record_cut(history, unit, cut)
    save_history(history)
    looping = st.get("restarting") and last.get("stage") == was and cut["at"] - last.get("at", 0) < 600
    if not looping:
        add_event("boot", f"{unit.replace('.service', '')}: start {lc.cut_words(cut)}, before it was ready")
    return history


@guard
def collect_lifecycle():
    """Explicit per-engine state + progress + ETA + action gates (2s tier)."""
    with STATE_LOCK:
        healthy = bool((STATE.get("engine_fast") or {})
                       .get("data", {}).get("healthy"))
    history = load_history()
    engines = {}
    prev = dict(LIFE.get("states", {}))
    states = {}
    for unit in lc.ENGINE_UNITS + ("qwen38-keepalive.service", EMBED_UNIT, CLIPSTRAL_UNIT, OCR_UNIT):
        raw = run(["systemctl", "show", unit, "-p",
                   "ActiveState,SubState,ActiveEnterTimestampMonotonic,StateChangeTimestampMonotonic,"
                   "InvocationID,Result,NRestarts"])
        d = dict(ln.split("=", 1) for ln in raw.splitlines() if "=" in ln)
        if d.get("InvocationID"):
            # a recovery's job falls back on it (run_job): the last read that said one, a read that failed under memory
            # pressure, a wedged engine's very case, leaving it as it was
            LAST_RUN[unit] = d["InvocationID"]
        active = d.get("ActiveState", "?")
        if unit in BESIDE_LANES.values():
            # a lane beside every lane: no card until its unit is installed, then systemd's word
            # and its engine's own /health, with no boot to parse and no belt to feed. Its unit is active from the
            # docker run on, while the engine loads the model and the proxy answers 503: ready once /health
            # answers, starting until then; and failed when systemd says so (its preflight's 78), which read
            # "stopped" (code review of v1.60.0)
            if not beside_path(unit).exists():
                continue
            st = lc.derive_state(unit_active=active, unit_sub=d.get("SubState", "?"),
                                 container_running=active == "active",
                                 healthy=active == "active" and embed_healthy(unit), boot={"stage": None})
            states[unit] = st["state"]
            # why its unit's head refused it (its model, or the memory its start takes), said on its card
            if active == "failed":
                st = lc.preflight_flags(st, unit_sub=d.get("SubState", "?"),
                                        preflight=preflight_said(unit, d.get("InvocationID", "")))
            elapsed = None
            try:
                mono_us = int(d.get("ActiveEnterTimestampMonotonic", "0"))
                if mono_us > 0 and active == "active":
                    elapsed = round(max(0.0, monotonic_now() - mono_us / 1e6), 1)
            except ValueError:
                pass
            engines[unit] = {"state": states[unit], **unit_target(unit), "served_target": None,
                             "stage_done": [], "stages": ["init"], "detail": "", "kind": "embed",
                             "result": d.get("Result", ""), "restarting": bool(st.get("restarting")),
                             "zombie": False, "zombie_in": None, "crashed_serving": False,
                             "restarts": 0, "elapsed": elapsed, "state_elapsed": None,
                             "eta": None, "overdue": False, "boots": [], "pools": {},
                             **{k: st.get(k) for k in lc.GUARD_FLAGS}}
            continue
        if unit not in lc.ENGINE_UNITS:
            states[unit] = "ready" if active == "active" else "stopped"
            continue
        is_image = unit in (lc.IMAGE_UNIT, lc.IMAGE_H3_UNIT)   # Qwen-Image 2.1 and MiniMax-H3-Image
        is_video = unit == lc.VIDEO_UNIT
        is_kolibri = unit == lc.KOLIBRI_UNIT
        is_nemotron = unit in TABLE_LANES      # the vLLM lanes on b12x (Nemotron's two, FP4-Local, Ornith) and LFM3
        is_llamacpp = unit in LLAMACPP_LANES      # llama.cpp's: the Unsloth GGUF lane
        is_transcribe = unit == TRANSCRIBE_UNIT   # llama.cpp's too, on a port of its own
        # Every lane installed on demand (lane_registry.py's list, each with its own installer;
        # install.sh's two text lanes are the box's own) is a lane a box may not hold: absent, it
        # has no card, no pill and no gate, and its Start is refused before any sudo command
        # (base.js), not run into systemd's "unit not found" (found in review, 2026-11-19: the
        # LFM2.5 lane had no guard here).
        if unit in on_demand_lanes() and not on_demand_unit_path(unit).exists():
            continue                    # not installed: no card, no pill, no gate
        # the lanes the cockpit follows on their own facts, not the SGLang text belts
        own_facts = is_image or is_video or is_kolibri or is_nemotron or is_llamacpp or is_transcribe
        # The checkpoint the unit names, read once per unit and per poll; and the one this
        # activation booted, kept from its start: a switch during a boot rewrites the unit,
        # whose file then names the NEXT start's checkpoint, and the boot landed in that
        # series (found in review, 2026-10-14)
        configured = unit_target(unit)
        target = configured.get("target")
        enter_now = d.get("ActiveEnterTimestampMonotonic", "0")
        with LIFE_LOCK:
            booted_on = LIFE.setdefault("boot_target", {})
            seen_enter = LIFE["enter"].get(unit)
            if seen_enter is None or (enter_now != seen_enter and enter_now != "0"):
                booted_on[unit] = target        # a new activation, or the first one this cockpit sees
            booted = booted_on.get(unit) or target
        boot = {"stage": None, "fired_up": False, "done": []}
        if is_image:
            st, boot, running = image_engine_state(
                unit, active=active, sub=d.get("SubState", "?"), prev_state=prev.get(unit),
                enter_key=d.get("ActiveEnterTimestampMonotonic", "0"),
                invocation=d.get("InvocationID", ""))
        elif is_video:
            st, boot, running = video_engine_state(
                unit, active=active, sub=d.get("SubState", "?"), prev_state=prev.get(unit),
                enter_key=d.get("ActiveEnterTimestampMonotonic", "0"),
                invocation=d.get("InvocationID", ""))
        elif is_kolibri:
            st, boot, running = kolibri_engine_state(
                unit, active=active, sub=d.get("SubState", "?"), prev_state=prev.get(unit),
                enter_key=d.get("ActiveEnterTimestampMonotonic", "0"))
        elif is_nemotron:
            st, boot, running = nemotron_engine_state(
                unit, active=active, sub=d.get("SubState", "?"), prev_state=prev.get(unit),
                enter_key=d.get("ActiveEnterTimestampMonotonic", "0"))
        elif is_llamacpp:
            st, boot, running = llamacpp_engine_state(
                unit, active=active, sub=d.get("SubState", "?"), prev_state=prev.get(unit),
                enter_key=d.get("ActiveEnterTimestampMonotonic", "0"))
        elif is_transcribe:
            st, boot, running = transcribe_engine_state(
                unit, active=active, sub=d.get("SubState", "?"), prev_state=prev.get(unit),
                enter_key=d.get("ActiveEnterTimestampMonotonic", "0"))
        else:
            cont = UNIT2CONT[unit]
            running = bool(container_id(cont))
        if not own_facts and running and not healthy:
            # A mature server's tail is pure decode noise: only read logs
            # while health is down (boot or trouble), where markers live.
            tail = run(["docker", "logs", "--tail", "300", cont],
                       timeout=6, merge_err=True).splitlines()
            note_line(unit, tail)
            boot = lc.parse_boot_log(tail)
            # Within one activation a boot does not go back to "no evidence". These are the
            # last 300 lines, and some boots flood them: inductor compile errors during the
            # graph capture (450 lines in six minutes on the reference box, 22/09) pushed
            # every milestone out of the window, the parse read stage None, which derives
            # "starting", and the bar went back from capturing graphs to the beginning.
            activation = d.get("ActiveEnterTimestampMonotonic", "0")
            seen = BOOT_SEEN.get(unit)
            if (boot["stage"] is None and activation != "0" and not (seen and seen[0] == activation)
                    and BOOT_HEAD_READ.get(unit) != activation):
                # Nothing proved yet in this activation, which is all a cockpit started in the
                # middle of such a boot, or after it, can see. The container is created at each
                # start, so its first 15 minutes are this boot's own, and every milestone up to
                # "fired up" is in them: read them once. Without it a serving engine that later
                # lost health read "starting" (stage None) instead of "degraded".
                BOOT_HEAD_READ[unit] = activation
                try:
                    start = time.time() - (monotonic_now() - int(activation) / 1e6)
                    head = run(["docker", "logs", "--since", f"{start - 5:.0f}",
                                "--until", f"{start + 900:.0f}", cont],
                               timeout=10, merge_err=True).splitlines()
                    boot = lc.parse_boot_log(head)
                except ValueError:
                    pass
            if boot["stage"] is not None:
                if seen and seen[0] == activation and seen[1].get("fired_up") and not boot["fired_up"]:
                    boot = {**boot, "fired_up": True}   # this activation served: it fired up
                BOOT_SEEN[unit] = (activation, boot)
            elif seen and seen[0] == activation and activation != "0":
                boot = seen[1]
        # Hysteresis: a 2 s health probe times out under a heavy prefill.
        # Leaving ready needs 3 consecutive misses AND no fresh progress line;
        # a single 200 restores it at once.
        if own_facts:
            pass                        # their state was derived above, from their own facts
        elif healthy:
            UNHEALTHY_TICKS[unit] = 0
        else:
            UNHEALTHY_TICKS[unit] = UNHEALTHY_TICKS.get(unit, 0) + 1
        if not own_facts:
            progressing = LAST_PROGRESS["ts"] and time.time() - LAST_PROGRESS["ts"] < 30
            sticky_ready = (prev.get(unit) in ("ready", "wedged") and running and not healthy
                            and (UNHEALTHY_TICKS[unit] < 3 or progressing))
            st = lc.derive_state(unit_active=active, unit_sub=d.get("SubState", "?"),
                                 container_running=running,
                                 healthy=(healthy or sticky_ready) and running, boot=boot)
            # degraded means "WAS serving, lost health", not "health probe has
            # not caught up yet": right after fired-up, stay warming-up unless
            # we had already reached ready in this activation.
            # (wedged is only reachable from ready, so an engine that was wedged has served)
            if st["state"] == "degraded" and prev.get(unit) not in ("ready", "degraded", "wedged"):
                # A cockpit that did not watch this activation start cannot tell "fired up a
                # moment ago" from "fired up hours ago, not answering since": the second read
                # "warming up" for as long as it lasted, a boot state, which holds every
                # switch back. Past the lane's usual boot and a grace, it is the second.
                with LIFE_LOCK:
                    watched = LIFE["witnessed"].get(unit, False)
                age = None
                try:
                    mono_us = int(d.get("ActiveEnterTimestampMonotonic") or 0)
                    if mono_us > 0:
                        age = monotonic_now() - mono_us / 1e6
                except ValueError:
                    pass
                usual = lc.eta_for(history, unit, booted) \
                    or TEXT_BOOT_DEFAULT_S.get(unit, 780.0)
                if watched or age is None or age <= usual + WARMUP_GRACE_S:
                    st["state"] = "warming-up"
            # An activation that served has fired up, whatever the last 300 lines say later.
            # The cockpit reads the log only while health is down, so the last stage it saw in
            # a boot it watched was the one before "fired up"; when the engine lost health
            # later (a zombie under a crash's tracebacks: no milestone left in the window),
            # that stage came back and the lane read "capturing graphs" instead of "degraded",
            # which no zombie restart follows (the reference box, 2026-10-01).
            act = d.get("ActiveEnterTimestampMonotonic", "0")
            if st["state"] == "ready" and act != "0":
                seen = BOOT_SEEN.get(unit)
                was = seen[1] if seen and seen[0] == act else lc.parse_boot_log([])
                if not was.get("fired_up"):
                    BOOT_SEEN[unit] = (act, {**was, "fired_up": True})
        if st["state"] == "ready" and not own_facts:
            with STATE_LOCK:
                load = ((STATE.get("engine_fast") or {}).get("data", {})
                        .get("load") or [{}])[0]
            num_reqs = int(load.get("num_reqs") or 0)
            # Pool guard (field cases 29/08, twice): the scheduler hangs when it
            # must evict cached prefixes to make room (pool at 0.89 and 0.98).
            # When the engine goes idle with the pool still mostly held by
            # cache, flush it so the next giant prompt never needs eviction.
            waiting = int(load.get("num_waiting_reqs") or 0)
            if num_reqs + waiting == 0:
                IDLE_SINCE["ts"] = IDLE_SINCE["ts"] or time.time()
            else:
                IDLE_SINCE["ts"] = None
            # A failed attempt backs off further and further instead of retrying at a
            # fixed 30 s, and the engine must also be quiet in its own log: /get_load
            # can read zero between two turns while the scheduler is still working.
            quiet = not LAST_PROGRESS["ts"] or time.time() - LAST_PROGRESS["ts"] > 10
            cooldown = 30.0 * min(8, 1 + POOL_GUARD_STATE["fails"])
            if (POOL_GUARD and IDLE_SINCE["ts"] and time.time() - IDLE_SINCE["ts"] > 3 and quiet
                    and (LAST_USAGE["value"] > POOL_GUARD_THRESHOLD
                         or LAST_USAGE["mamba"] >= MAMBA_GUARD_THRESHOLD)
                    and time.time() - LAST_FLUSH["ts"] > cooldown):
                held, mamba = LAST_USAGE["value"], LAST_USAGE["mamba"]
                try:
                    # in a dry run, said and audited like the real flush, and not sent: it
                    # raised a fake 400 instead, which reads "not idle after all", and the
                    # guard stood down in silence (found in review, 2026-09-24)
                    if not DRY_RUN:
                        req = urllib.request.Request(ENGINE_BASE + "/flush_cache", method="POST",
                                                     data=b"", headers={"Authorization": f"Bearer {api_key()}"})
                        urllib.request.urlopen(req, timeout=8).read()
                        POOL_GUARD_STATE.update(flushes=POOL_GUARD_STATE["flushes"] + 1,
                                                last=time.time(), fails=0, last_err="")
                    add_event("guard", f"pool guard: prefix cache "
                                       f"{'flush not sent (dry run)' if DRY_RUN else 'flushed'} while the engine "
                                       f"was idle ({held:.0%} of the pool held, {mamba:.0%} of the mamba slots)"
                                       + ("" if DRY_RUN else "; the next long prompt prefills from scratch"))
                    audit({"kind": "pool_guard", "usage": held, "mamba": mamba,
                           **({"dry_run": True} if DRY_RUN else {})})
                except urllib.error.HTTPError as e:
                    # 400 = "pending requests": the engine is not idle after all
                    # (a queued request the load endpoint does not show); stand down.
                    if e.code != 400:
                        _guard_failed(f"HTTP {e.code}")
                    IDLE_SINCE["ts"] = None
                except Exception as e:  # noqa: BLE001
                    _guard_failed(str(e)[:80])
                LAST_USAGE["value"] = 0.0
                LAST_USAGE["mamba"] = 0.0
                LAST_FLUSH["ts"] = time.time()
            age = (time.time() - LAST_PROGRESS["ts"]) if LAST_PROGRESS["ts"] else None
            READY_SINCE.setdefault(unit, time.time())
            settled = time.time() - READY_SINCE[unit] >= WEDGE_MIN_READY_S
            decided = settled and lc.decide_wedge(health_ok=True, canary_fails=CANARY["fails"],
                                                  num_reqs=num_reqs, progress_age=age)
            plan = lc.wedge_plan(decided=decided, prev_state=prev.get(unit),
                                 wedged_since=WEDGED_SINCE.get(unit), now=time.time(),
                                 grace=AUTOHEAL_GRACE, autoheal=AUTOHEAL,
                                 cooldown_ok=time.time() - LAST_HEAL["ts"] > AUTOHEAL_COOLDOWN,
                                 job_running=JOB_LOCK.locked())
            if plan["state"] == "wedged":
                st["state"] = "wedged"
                WEDGED_SINCE[unit] = plan["since"]
                if plan["first"]:
                    audit({"kind": "wedge", "unit": unit, "canary_fails": CANARY["fails"],
                           "num_reqs": num_reqs, "progress_age": age})
                    # forensics before any restart: the scheduler's Python stacks. The exit
                    # status decides, not whether text came back: "py-spy not installed" was
                    # saved as the stacks (found in review, 2026-09-24).
                    dump, why = "", ""
                    if not DRY_RUN:
                        try:
                            r = subprocess.run(["sudo", "-n", "/usr/local/bin/qwen38-pyspy-scheduler"],
                                               capture_output=True, text=True, timeout=40)
                            if r.returncode == 0:
                                dump = r.stdout
                            else:
                                why = (r.stderr or r.stdout).strip()[:200] or f"exit {r.returncode}"
                        except (OSError, subprocess.TimeoutExpired) as e:
                            why = type(e).__name__
                    if dump.strip():
                        f = CONFIG_DIR / f"wedge-{time.strftime('%Y%m%d-%H%M%S')}.txt"
                        try:
                            f.write_text(dump)
                            add_event("forensics", f"scheduler stacks saved: {f.name}")
                        except OSError:
                            pass
                    elif why:
                        add_event("forensics", f"no scheduler stacks: {why}")
                if plan["restart"]:
                    LAST_HEAL["ts"] = time.time()
                    add_event("autoheal", f"{unit} wedged (health ok, {CANARY['fails']} "
                              f"probes failed, {num_reqs} req): restarting it"
                              + (" (dry run: not really)" if DRY_RUN else ""))
                    # decision 1049: the job marks this recovery for the proxy around its systemctl (run_job)
                    code, out = start_action("unit", {"verb": "restart", "unit": unit}, origin="autoheal")
                    audit({"kind": "autoheal", "unit": unit, "code": code, "out": out})
            else:
                WEDGED_SINCE.pop(unit, None)
        if not own_facts:
            zp = lc.zombie_plan(state=st["state"],
                                scheduler_alive=scheduler_alive(UNIT2CONT[unit])
                                if st["state"] == "degraded" and running else None,
                                since=ZOMBIE_SINCE.get(unit), now=time.time(), after_s=ZOMBIE_AFTER_S,
                                enabled=ZOMBIE_RESTART,
                                cooldown_ok=time.time() - LAST_ZOMBIE_RESTART.get(unit, 0.0) > ZOMBIE_COOLDOWN_S,
                                job_running=JOB_LOCK.locked())
            if zp["zombie"]:
                if ZOMBIE_SINCE.get(unit) is None:
                    add_event("zombie", f"{unit}: its server answers nothing and its scheduler is gone; "
                              "nothing restarts that by itself"
                              + (f", the cockpit does in {ZOMBIE_AFTER_S:.0f} s" if ZOMBIE_RESTART else ""))
                    audit({"kind": "zombie", "unit": unit})
                ZOMBIE_SINCE[unit] = zp["since"]
                st = {**st, "zombie": True, "zombie_in": round(zp["in"])}
                if zp["restart"]:
                    LAST_ZOMBIE_RESTART[unit] = time.time()
                    add_event("zombie", f"{unit}: restarting it (no scheduler for {ZOMBIE_AFTER_S:.0f} s)"
                              + (" (dry run: not really)" if DRY_RUN else ""))
                    # decision 1049: the job marks this recovery for the proxy around its systemctl (run_job)
                    code, out = start_action("unit", {"verb": "restart", "unit": unit}, origin="zombie")
                    audit({"kind": "zombie_restart", "unit": unit, "code": code, "out": out})
            else:
                ZOMBIE_SINCE.pop(unit, None)
        if st["state"] == "failed" and st.get("restarting"):
            if prev.get(unit) in ("ready", "degraded", "wedged"):
                CRASHED_SERVING[unit] = True
            if CRASHED_SERVING.get(unit):
                st = {**st, "crashed_serving": True}
        elif st["state"] != "failed":
            CRASHED_SERVING.pop(unit, None)
        # what the start guard said, when it is why the lane is not up (held, refused)
        if active in ("activating", "failed"):
            st = lc.preflight_flags(st, unit_sub=d.get("SubState", "?"),
                                    preflight=preflight_said(unit, d.get("InvocationID", "")))
        elapsed = None
        try:
            mono_us = int(d.get("ActiveEnterTimestampMonotonic", "0"))
            if mono_us > 0 and active == "active":
                elapsed = max(0.0, monotonic_now() - mono_us / 1e6)
        except ValueError:
            pass
        state_elapsed = None
        try:
            chg_us = int(d.get("StateChangeTimestampMonotonic", "0"))
            if chg_us > 0:
                state_elapsed = max(0.0, monotonic_now() - chg_us / 1e6)
        except ValueError:
            pass
        # Learning guard: only record a boot we actually witnessed from its
        # start. A cockpit (re)start facing an already-warm engine must not
        # mistake 'first time I see it' for 'it just booted'.
        enter_key = d.get("ActiveEnterTimestampMonotonic", "0")
        with LIFE_LOCK:
            prev_enter = LIFE["enter"].get(unit)
            LIFE["enter"][unit] = enter_key
            if prev_enter is not None and enter_key != prev_enter \
                    and enter_key != "0":
                LIFE["witnessed"][unit] = True
                # a new life: nothing from the previous one may count against it
                CANARY.update(fails=0, last_err="")
                WEDGED_SINCE.pop(unit, None)
                LAST_PROGRESS["ts"] = None
                READY_SINCE.pop(unit, None)
            witnessed = LIFE["witnessed"].get(unit, False)
        eta, usual = lc.eta_for(history, unit, booted), lc.boot_usual(history, unit, booted)
        # this activation's own name: its InvocationID, its enter timestamp where systemd gave none
        life = d.get("InvocationID") or (enter_key if enter_key != "0" else "")
        starting = st["state"] in lc.TRANSITIONAL and st["state"] != "stopping"
        watch = None
        if starting and active == "active" and elapsed is not None:
            watch = follow_start(unit, st["state"], life, elapsed, usual, history, booted, bool(st.get("held")))
        elif st["state"] == "ready":
            history = note_ready(unit, life, history, booted, elapsed, witnessed and prev.get(unit) in lc.TRANSITIONAL)
            BOOT_WATCH.pop(unit, None)
        elif prev.get(unit) in lc.TRANSITIONAL and prev[unit] != "stopping" and st["state"] in ("stopping", "stopped", "failed"):
            history = note_cut(unit, prev[unit], st, history)
        elif not starting:
            BOOT_WATCH.pop(unit, None)
        # the image engine's own answer to which checkpoint it serves (the unit's file says
        # what the NEXT start loads), read once per life of the unit
        served = image_served_model(enter_key) if unit == lc.IMAGE_UNIT and st["state"] in ("ready", "degraded") else None
        if unit == lc.IMAGE_H3_UNIT:
            # one checkpoint: the one its unit names is the one it serves
            served_target = target if st["state"] in ("ready", "degraded") else None
        else:
            served_target = ("image-turbo" if served == IMAGE_TURBO_MODEL else "image") if served else None
        stages = (lc.VIDEO_STAGES if is_video else lc.IMAGE_STAGES if is_image else lc.KOLIBRI_STAGES if is_kolibri
                  else lc.NEMOTRON_STAGES if is_nemotron else lc.LLAMACPP_STAGES if is_llamacpp
                  else lc.TRANSCRIBE_STAGES if is_transcribe else lc.STAGES)
        engines[unit] = {"state": st["state"],
                         **configured,
                         "served_target": served_target,
                         "stage_done": [s for s in boot.get("done", []) if s in stages],
                         # which stage list this engine walks, and what it is loading
                         # now: the UI draws each from here rather than assuming
                          "stages": list(stages),
                          "detail": boot.get("detail", ""),
                          "kind": "video" if is_video else "image" if is_image else "text",
                         # systemd's own word for how the last run ended: "timeout" is a
                         # unit killed because it did not stop in time, not one that crashed
                         "result": d.get("Result", ""),
                         # a crash loop reads failed between attempts; the page says so
                         "restarting": bool(st.get("restarting")),
                         # the start guards' reason while one holds the start, once it refused it,
                         # or why the GPU cannot start the flash lane (issue #54)
                         **{k: st.get(k) for k in lc.GUARD_FLAGS},
                         # a server alive without its scheduler, and when the cockpit restarts it
                         "zombie": bool(st.get("zombie")), "zombie_in": st.get("zombie_in"),
                         # down between two attempts after it stopped while serving, not at boot
                         "crashed_serving": bool(st.get("crashed_serving")),
                         "restarts": int(d.get("NRestarts") or 0) if str(d.get("NRestarts", "")).isdigit() else 0,
                         "elapsed": round(elapsed, 1) if elapsed else None,
                         "state_elapsed": round(state_elapsed, 1) if state_elapsed is not None else None,
                         "eta": eta,
                         # what a start usually takes here, and the one under way as it goes
                         "usual": usual, "watch": watch,
                         # the last one, when it ended before it was ready
                         "cut": lc.cut_since(history, unit) if st["state"] in ("stopped", "failed") else None,
                         "boots": lc.boots_for(history, unit, booted)[-5:],
                         "pools": lc.pool_spread(history, unit, booted)}
        states[unit] = st["state"]
        # transitions: events + boot-duration learning
        was = prev.get(unit)
        if was and was != st["state"]:
            add_event("state", f"{unit.replace('.service', '')}: {was} \u2192 {st['state']}")
            if st["state"] == "ready" and elapsed and witnessed \
                    and was in lc.TRANSITIONAL:
                history = lc.record_boot(history, unit, elapsed, target=booted)
                if own_facts:
                    # Neither diffusion lane has a KV pool, and ENGINE_BASE is the text lane's
                    # port: reading a pool here would record the wrong engine's, or nothing.
                    # The Kolibri and Nemotron lanes' are set by their memory share, read on /metrics.
                    save_history(history)
                    with LIFE_LOCK:
                        LIFE["witnessed"][unit] = False
                    continue
                # The KV pool this boot won, kept per target: it decides whether the
                # declared opencode limits can be served. Read from the engine now, not
                # from the engine_info collector: at this instant that cache holds either
                # the boot's connection errors (so nothing was recorded, 4 boots in 5 on
                # 2026-09-03) or the previous engine's facts (so the wrong pool would be).
                served_pool = 0
                try:
                    served_pool = int((engine_server_info(timeout=8)
                                       or {}).get("max_total_num_tokens") or 0)
                except Exception:  # noqa: BLE001 (a slow first answer is not worth a crash here)
                    pass
                history = lc.record_pool(history, unit, booted, served_pool)
                save_history(history)
                short = lc.pool_shortfall(pinned_pool(unit), served_pool)
                if short:
                    add_event("pool", f"{unit.replace('.service', '')}: {short}")
                with LIFE_LOCK:
                    LIFE["witnessed"][unit] = False
    with LIFE_LOCK:
        LIFE["states"] = states
    blocked = {}
    for unit in lc.ENGINE_UNITS:
        r = lc.blocked_reasons("unit", {"unit": unit, "verb": "start"}, states)
        if r:
            blocked[f"unit:start:{unit}"] = r
            blocked[f"unit:restart:{unit}"] = r
    # update_stack is no action here (the page gives install.sh's command to run in a
    # terminal), so no page reads a verdict on it; it was computed on every sample
    for act in ("switch",):
        r = lc.blocked_reasons(act, {}, states)
        if r:
            blocked[act] = r
    with EVENTS_LOCK:
        ev = list(EVENTS)[-30:]
    # A container serving while its unit is not active: the cockpit's buttons act on the
    # unit, so it must say so instead of reporting "no engine" over a live engine.
    orphans = []
    for unit, cont in UNIT2CONT.items():
        if states.get(unit) == "orphan":
            orphans.append({"unit": unit, "container": cont,
                            "image": (containers_now().get(cont) or {}).get("image")})
    return {"node_id": "local", "engines": engines, "orphans": orphans,
            "keepalive": states.get("qwen38-keepalive.service", "stopped"),
            "pool_guard": {"enabled": POOL_GUARD, "threshold": POOL_GUARD_THRESHOLD,
                           "mamba_threshold": MAMBA_GUARD_THRESHOLD, **POOL_GUARD_STATE},
            "blocked": blocked, "events": ev}


# ── Snapshot store + background sampling ────────────────────────────────────
STATE: dict[str, dict] = {}
STATE_LOCK = threading.Lock()
# Share of the KV pool one prompt may use: the same knob and default as the keepalive
# proxy's oversize guard (OVERSIZE_MARGIN_FRAC), so the reservoir tick and the proxy's
# refusals tell one story.
USABLE_FRAC = round(1.0 - float(os.environ.get("OVERSIZE_MARGIN_FRAC", "0.08")), 3)
EVENT = threading.Condition()

@guard
def collect_jobs():
    """1 s tier: the running job (whoever started it) and the recent ones."""
    return job_snapshot()


def engine_image(text: str):
    """The image a text lane's launcher (flash) or unit (27B) runs: the word on the line before
    its server command, whatever its form (a digest pin, a tag an operator passed, a local
    build), as lanes.sh reads it."""
    lines = text.splitlines()
    for i, line in enumerate(lines[1:], 1):
        if "python3 -m sglang.launch_server" in line:
            words = lines[i - 1].split()
            return words[0] if words else None
    return None


def draft_in_cache(text: str) -> bool:
    """Whether the DFlash2 draft a 27B unit names is whole in the cache it mounts, at its revision
    (a ref such as main read through refs/), and its config set for the window the unit serves:
    its config, every weight file its index names or one when it has none, a link counting once
    its blob is there, and the YaRN window in its config when the unit serves 1M, none otherwise
    (patch-yarn.py, which prepare-lane.sh runs after the fetch). A config with one weight file of
    two, a link to a blob gone, or a fetch whose patch failed read as prepared: the next Load
    skipped the preparation and started the 1M unit on a native draft (found in review,
    2026-10-15). lanes.sh asks less (a config and a weights file): install.sh reads it to update
    a lane begun on the box whole, and that run sets the config again."""
    repo = re.search(r"--speculative-draft-model-path (\S+)", text)
    if not repo:
        return True
    rev = re.search(r"--speculative-draft-model-revision (\S+)", text)
    hf = re.search(r"-v ([^ :]+):/root/\.cache/huggingface", text)
    if not hf:
        return False
    snap = Path(hf.group(1)) / "hub" / ("models--" + repo.group(1).replace("/", "--"))
    r = rev.group(1) if rev else "main"
    try:
        if (snap / "refs" / r).is_file():
            r = (snap / "refs" / r).read_text().strip()
        d = snap / "snapshots" / r
        if not (d / "config.json").is_file() or not rg.snapshot_complete(d):
            return False
        cfg = json.loads((d / "config.json").read_text())
    except (OSError, ValueError):
        return False
    tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    return (isinstance(tc, dict) and tc.get("max_position_embeddings") == 1010000) == ("--context-length 1010000" in text)


def lane_prepared(lane: str):
    """Whether a lane installed on demand is built, so that its Load does not prepare it first:
    the venv and the note of its wheel, which its installer writes once the whole runtime is in,
    for the image and video lanes; the image its unit names for Kolibri, tagged once built; for
    the other text lane beside the lane that serves, the image its launcher (flash) or unit
    (27B) runs, with the draft vocabulary the flash launcher waits for, when it waits for one,
    and the 27B's DFlash2 draft, whole and set for its window (draft_in_cache). install.sh asks
    less to update a lane whole (its runtime begun: a venv, an image); this asks what a Load
    needs. None when the lane is not installed (no unit, no launcher)."""
    unit = {"image": IMAGE_UNIT_PATH, "video": VIDEO_UNIT_PATH, "kolibri": KOLIBRI_UNIT_PATH,
            "nemotron": NEMOTRON_UNIT_PATH, "nemotron-super": NEMOTRON_SUPER_UNIT_PATH,
            "flash-local": FLASH_LOCAL_UNIT_PATH, "ornith-122b": ORNITH_122B_UNIT_PATH,
            "flash-unsloth": FLASH_UNSLOTH_UNIT_PATH, "image-h3": IMAGE_H3_UNIT_PATH,
            "transcribe": TRANSCRIBE_UNIT_PATH, "lfm25": LFM25_UNIT_PATH, "lfm3": LFM3_UNIT_PATH,
            "inkling": INKLING_UNIT_PATH, "qwen4-35b": QWEN4_35B_UNIT_PATH,
            "embeddings": EMBED_UNIT_PATH, "clipstral": CLIPSTRAL_UNIT_PATH, "ocr": OCR_UNIT_PATH,
            "flash": UNIT_PATHS["qwen38-flash.service"], "27b": UNIT_PATHS["qwen38-sglang.service"]}[lane]
    try:
        text = unit.read_text(errors="replace")
    except OSError:
        return None
    if lane in ("flash", "27b"):
        img = engine_image(text)
        if not (img and run(["docker", "image", "inspect", "--format", "{{.Id}}", img],
                            timeout=10).strip().startswith("sha256:")):
            return False
        if lane == "27b":
            return draft_in_cache(text)
        waits = re.search(r'\[ -s "([^"]+)" \] && TIER\+=\(--speculative-token-map', text)
        if not waits:
            return True
        try:
            return Path(waits.group(1)).stat().st_size > 0     # [ -s ]: an empty one is skipped
        except OSError:
            return False
    if lane in BESIDE_LANES:
        # its image by its digest, and the model whole in the cache its unit mounts: its Load fetches
        # both (its installer's --prepare), no switch ever does
        m = re.search(r"\S+@sha256:[0-9a-f]{64}", text)
        if not (m and run(["docker", "image", "inspect", "--format", "{{.Id}}", m.group(0)],
                          timeout=10).strip().startswith("sha256:")):
            return False
        model = embed_unit_model(text)
        if not (model and served_snapshot(text, model)[0] == "complete"):
            return False
        # and every file its unit's preflight checks (the tokenizer beside the weights): snapshot_complete reads the
        # safetensors alone, and a snapshot without the rest passed for
        # prepared, so the Load its 78 asks for skipped the fetch and started it into the same 78 (code
        # review of v1.60.0)
        if not all(f.is_file() for f in embed_unit_files(text)):
            return False
        # and the OCR lane's PDF reader, unpacked from its wheel into the folder its unit names
        pdf = re.search(r"--pdf-lib\s+(\S+)", text)
        return not pdf or (Path(pdf.group(1)) / "pypdfium2" / "__init__.py").is_file()
    if lane in ("flash-local", "ornith-122b", "flash-unsloth", "transcribe", "lfm25", "lfm3", "inkling", "qwen4-35b"):
        # its image is pulled as published, by digest: the one digest its unit names (FP4-Local's and Ornith's one,
        # llama.cpp's for the Unsloth GGUF and NVIDIA Nemotron Transcribe lanes, the 27B's for the LFM2.5 lane, whose
        # checkpoints come with its switch, as Ornith's do; vLLM's own nightly for the LFM3 lane; SGLang's
        # inkling-2-mini image for the Inkling 2 Mini lane, its qwen4 image for the Qwen4 35B-A3B lane)
        m = re.search(r"\S+@sha256:[0-9a-f]{64}", text)
        return bool(m) and run(["docker", "image", "inspect", "--format", "{{.Id}}", m.group(0)],
                               timeout=10).strip().startswith("sha256:")
    if lane in ("kolibri", "nemotron", "nemotron-super"):
        # the two Nemotron lanes run the one image the Bolt lane builds
        m = re.search(rf"qwen38-{'nemotron' if lane.startswith('nemotron') else lane}:\S+", text)
        return bool(m) and run(["docker", "image", "inspect", "--format", "{{.Id}}", m.group(0)],
                               timeout=10).strip().startswith("sha256:")
    m = re.search(r"^WorkingDirectory=(.+)$", text, re.M)
    d = Path(m.group(1).strip()) if m else Path.home() / ".local/share" / f"qwen38-{lane}"
    try:
        return (d / "venv/bin/python").exists() and (d / "sglang-wheel").stat().st_size > 0
    except OSError:
        return False


# ---- An update that waits for its Load (decisions 1404 and 1408 to 1410 of Hasan, 2026-11-16 and 17) ----------------
# An update downloads nothing large: a lane's new unit that reads what the box lacks waits in $CONFIG_DIR/pending/<unit>,
# what it lacks beside it (<unit>.needs, lanes.sh's unit_needs), while the lane serves what it served. Its Load prepares
# what it lacks, then puts it in place (apply_pending), and restarts it.
PENDING_DIR = CONFIG_DIR / "pending"


def pending_stale(unit: str) -> bool:
    """A waiting unit records the unit in place it was rendered against (lanes.sh's <unit>.base): a switch
    since rewrote that unit, and putting the waiting one over it would undo the switch."""
    launch = PENDING_DIR / "launch-flash.sh" if unit == "qwen38-flash.service" else None
    in_place = CONFIG_DIR / "launch-flash.sh" if launch is not None else UNIT_DIR / unit
    base = PENDING_DIR / (unit + ".base")
    if not base.is_file():
        return False
    try:
        return base.read_text().split()[0] != hashlib.sha256(in_place.read_bytes()).hexdigest()
    except (OSError, IndexError):
        return True


def pending_units() -> dict:
    """{unit: [what its waiting unit lacks]} for each lane unit whose update waits for its Load. A wait whose
    unit in place changed since it was rendered (a switch) is marked "stale: ..." first: said before the Load,
    which would otherwise download what it lacks and then drop it (apply_pending)."""
    out = {}
    for unit in sorted(SERVING_UNITS):
        f = PENDING_DIR / unit
        if not f.is_file():
            continue
        try:
            lacks = [ln for ln in (PENDING_DIR / (unit + ".needs")).read_text().splitlines() if ln.strip()]
        except OSError:
            lacks = []
        if pending_stale(unit):
            lacks = ["stale: the unit in place changed since this update waited (a switch); "
                     "it is dropped, ./install.sh writes it again"]
        out[unit] = lacks
    return out


@guard
def collect_pending():
    return pending_units()


def pending_target(unit: str) -> str | None:
    """The switch target the waiting unit (or launcher) serves, read from the pending file the way unit_target
    reads the one in place. A Load toward ANOTHER target neither prepares nor poses the wait: the switch
    renders the unit in place for the asked target and clears the wait (switch-model.sh, c59e015), so nothing
    is downloaded for the wait's target (third review of v1.52.0, 2026-11-19, GLM 5.3)."""
    launch = PENDING_DIR / "launch-flash.sh" if unit == "qwen38-flash.service" else None
    src = launch if launch is not None and launch.is_file() else PENDING_DIR / unit
    if not src.is_file():
        return None
    try:
        text = src.read_text(errors="replace")
    except OSError:
        return None
    m = re.search(r"--model-path\s+(\S+)", text)
    model = m.group(1) if m else None
    if not model:
        return None
    for var, repo in rg.PIN_MODELS.items():
        if repo == model and var in VAR2TARGET:
            return VAR2TARGET[var]
    return None


@guard
def collect_pending_targets():
    return {unit: pending_target(unit) for unit in sorted(SERVING_UNITS) if (PENDING_DIR / unit).is_file()
            or (unit == "qwen38-flash.service" and (PENDING_DIR / "launch-flash.sh").is_file())}


def patch_waiting_checkpoint(unit: str, src: Path):
    """lanes.sh's patch_served_checkpoint for the checkpoint the unit that waited serves (YaRN for the
    window that unit serves, Arete's fp8 KV declaration, the chat template regenerated from its own
    snapshot), everything read from the waiting file itself. apply_pending runs it once the unit is IN
    PLACE: run in the prepare, while the unit previously in place still serves the same snapshot with
    another window, the patch would leave a 1M lane that no longer loads if it restarts before the
    pose (seventh pass of the v1.52.0 reviews, 2026-11-19)."""
    if unit not in PENDING_UNITS:
        return subprocess.CompletedProcess(["bash"], 0, "", "")   # not a unit apply_pending takes: nothing to patch
    lane = "27b" if unit == "qwen38-sglang.service" else "flash"
    target = pending_target(unit) or ("stock" if lane == "27b" else "flash")
    try:
        text = src.read_text(errors="replace")
    except OSError:
        text = ""
    if "--model-path" not in text:
        return subprocess.CompletedProcess(["bash"], 0, "", "")   # names no checkpoint: nothing to patch
    return subprocess.run(
        ["bash", "-c",
         'set -u; die(){ printf "ERROR: %s\\n" "$*" >&2; exit 1; }; . "$1/lanes.sh"; src="$2"; '
         'repo="$(grep -m1 -oE -- \'--model-path [^ ]+\' "$src" | head -1 | cut -d" " -f2)"; '
         'rev="$(grep -m1 -oE -- \'--revision [^ ]+\' "$src" | head -1 | cut -d" " -f2)"; '
         'hf="$(unit_hf_cache "$src")"; hf="${hf:-${HF_CACHE:-$HOME/.cache/huggingface}}"; '
         'patch_served_checkpoint "$3" "$4" "$src" "$hf" "$repo" "${rev:-main}"',
         "x", str(REPO_DIR), str(src), lane, target],
        capture_output=True, text=True, timeout=300,
        env={**os.environ, "CONFIG_DIR": str(CONFIG_DIR)})


def job_apply_pending(job: Job):
    """Put a lane's waiting unit in place, once the box has all it reads (lanes.sh's unit_needs, asked again now):
    through the fixed staging path its exact sudoers line allows, then a daemon-reload. The lane's restart is the
    next step of its Load."""
    unit = job.params["unit"]
    src = PENDING_DIR / unit
    if not src.is_file():
        return True, [f"no update waits for {unit}"], {"ok": True}
    # the flash lane's serving command is its launcher, the user's file: what waits is that launcher (install.sh)
    launch = PENDING_DIR / "launch-flash.sh" if unit == "qwen38-flash.service" else None
    # what waits was rendered against the unit in place at the update: a switch since (another target, another window)
    # rewrote that unit, and putting the waiting one over it would undo the switch (code review of v1.52.0)
    stale = pending_stale(unit)
    if stale:
        for f in (src, launch, PENDING_DIR / (unit + ".needs"), PENDING_DIR / (unit + ".base")):
            if f is not None:
                f.unlink(missing_ok=True)
        return False, [f"{unit} changed since the update that waited for it (a switch): that update was dropped; "
                       "./install.sh writes it again"], {"ok": False}
    if launch is not None and not launch.is_file():
        # the flash lane's wait is its launcher's: without it there is nothing to pose (src is a copy of the
        # unit in place, not the new launcher), so the incoherent wait is cleared and refused, and unit_needs
        # is not run on that copy (fifth review of v1.52.0, 2026-11-19, GLM 5.3: the job said ok, posed nothing)
        for f in (src, launch, PENDING_DIR / (unit + ".needs"), PENDING_DIR / (unit + ".base")):
            if f is not None:
                f.unlink(missing_ok=True)
        return False, [f"{unit}: the launch script that waited is gone: ./install.sh writes it again"], {"ok": False}
    r = subprocess.run(["bash", "-c", 'set -u; . "$1/lanes.sh"; unit_needs "$2"', "x", str(REPO_DIR),
                        str(launch if launch and launch.is_file() else src)],
                       capture_output=True, text=True, timeout=120)
    # a waiting unit goes in place only when the box has all it reads, its checkpoint included (the Load's
    # prepare fetched it): one that is not there refuses here, rather than leaving a unit that serves in
    # memory and does not start at the lane's next boot (review of v1.52.0, 2026-11-19)
    lacks = [ln for ln in r.stdout.splitlines() if ln.strip()]
    if r.returncode != 0 or lacks:
        return False, [f"{unit}'s update still lacks: " + ("; ".join(lacks) or r.stderr.strip()[:200])
                       + " (its Load prepares it first)"], {"ok": False}
    lines = []
    if launch is not None:
        if launch.is_file():
            tmp = CONFIG_DIR / "launch-flash.sh.pending-tmp"
            shutil.copyfile(launch, tmp)
            # the launcher in place is kept beside the pose, as the unit's is below: launch-flash.sh.prev
            # (only when it differs: a retry after a failed patch reposes the same launcher and must
            # not overwrite the previous one with the one already in place)
            try:
                if (CONFIG_DIR / "launch-flash.sh").read_bytes() != launch.read_bytes():
                    shutil.copyfile(CONFIG_DIR / "launch-flash.sh", CONFIG_DIR / "launch-flash.sh.prev")
            except OSError:
                pass
            os.chmod(tmp, 0o755)
            os.replace(tmp, CONFIG_DIR / "launch-flash.sh")
            # the checkpoint the new launcher serves is patched now that it is in place, never in the
            # prepare while the launcher previously in place still serves the same snapshot
            pr = patch_waiting_checkpoint(unit, launch)
            if pr.returncode != 0:
                # the launcher is in place but its checkpoint is not patched for it: the wait is KEPT
                # (the launcher included), its .base naming the launcher in place now, so the next
                # Load retries the patch instead of dropping the wait as stale; the previous
                # launcher stays at launch-flash.sh.prev
                (PENDING_DIR / (unit + ".base")).write_text(
                    hashlib.sha256((CONFIG_DIR / "launch-flash.sh").read_bytes()).hexdigest() + "\n")
                audit({"kind": "pending_applied", "unit": unit})
                return False, [f"{unit}: its new launch script is in place (the previous one is kept at "
                               f"launch-flash.sh.prev), but its checkpoint could not be patched for it: "
                               f"{(pr.stderr.strip() or pr.stdout.strip())[-300:]}; the wait is kept, the lane's "
                               "next Load retries the patch; ./install.sh patches it now"], {"ok": False}
            launch.unlink()
        for f in (src, PENDING_DIR / (unit + ".needs"), PENDING_DIR / (unit + ".base")):
            f.unlink(missing_ok=True)
        audit({"kind": "pending_applied", "unit": unit})
        return True, [f"{unit}: its new launch script is in place; its restart applies it"], {"ok": True}
    stage = CONFIG_DIR / f"{unit}.switch-stage"
    shutil.copyfile(src, stage)
    # the unit in place is kept beside the pose, as <unit>.prev: a new one that does not start leaves
    # the one that served to put back by hand (fifth review of v1.52.0, 2026-11-19: nothing kept it,
    # the lane was down until a ./install.sh). Only when it differs: a retry after a failed patch
    # reposes the same unit and must not overwrite the previous one with the one already in place.
    try:
        if (UNIT_DIR / unit).read_bytes() != src.read_bytes():
            shutil.copyfile(UNIT_DIR / unit, CONFIG_DIR / f"{unit}.prev")
    except OSError:
        pass
    out = run(["sudo", "-n", "/usr/bin/install", "-m", "644", str(stage), f"/etc/systemd/system/{unit}"],
              timeout=60, merge_err=True)
    if not answered(out):
        stage.unlink(missing_ok=True)
        return False, lines + [f"install failed: {str(out).strip()[:200]}"], {"ok": False}
    stage.unlink(missing_ok=True)
    # the unit is in place: systemd reloads it whatever the patch below does, so a later reload
    # (needrestart, another Load, a reboot) never serves the unpatched unit from disk while
    # systemd still held the previous one
    out = run(["sudo", "-n", "/usr/bin/systemctl", "daemon-reload"], timeout=60, merge_err=True)
    reloaded = answered(out)
    # the checkpoint the new unit serves is patched now that the unit is in place, never in the prepare
    # while the unit previously in place still serves the same snapshot with another window
    pr = patch_waiting_checkpoint(unit, src)
    if pr.returncode != 0:
        # the unit is in place and reloaded, but its checkpoint is not patched for it: the wait is
        # KEPT, its .base naming the unit in place now, so the next Load retries the patch instead
        # of dropping the wait as stale; the previous unit stays at <unit>.prev
        (PENDING_DIR / (unit + ".base")).write_text(
            hashlib.sha256((UNIT_DIR / unit).read_bytes()).hexdigest() + "\n")
        audit({"kind": "pending_applied", "unit": unit})
        lines = lines + [f"{unit} is in place and reloaded, but its checkpoint could not be patched for it: "
                         f"{(pr.stderr.strip() or pr.stdout.strip())[-300:]} (the previous unit is kept at "
                         f"{unit}.prev; the wait is kept, the lane's next Load retries the patch; ./install.sh "
                         "patches it now)"]
        if not reloaded:
            lines.append(f"{unit}: systemd did not reload it: sudo systemctl daemon-reload, then its "
                         f"restart, applies it ({str(out).strip()[:200]})")
        return False, lines, {"ok": False}
    for f in (src, PENDING_DIR / (unit + ".needs"), PENDING_DIR / (unit + ".base")):
        f.unlink(missing_ok=True)
    audit({"kind": "pending_applied", "unit": unit})
    if not reloaded:
        # a restart alone keeps systemd's old reading of the unit (it only warns that the file changed on disk):
        # the reload comes first
        return False, lines + [f"{unit}: the unit is in place, systemd did not reload it: sudo systemctl "
                               f"daemon-reload, then its restart, applies it ({str(out).strip()[:200]})"], {"ok": False}
    return True, lines + [f"{unit}: the update that waited for its Load is in place; its restart applies it"], {"ok": True}


@guard
def collect_lanes_ready():
    """30 s tier: which side lanes are prepared, for the Load journey (it builds a lane's
    runtime first when it is not)."""
    return {lane: lane_prepared(lane) for lane in ("image", "video", "kolibri", "nemotron", "nemotron-super", "flash-local", "ornith-122b",
                                                   "flash-unsloth", "image-h3", "transcribe", "lfm25", "lfm3", "inkling",
                                                   "qwen4-35b", "embeddings", "clipstral", "ocr", "flash", "27b")}


UNIT_OF_LANE = {"image": "qwen38-image.service", "video": "qwen38-video.service", "kolibri": KOLIBRI_UNIT,
                "nemotron": NEMOTRON_UNIT, "nemotron-super": NEMOTRON_SUPER_UNIT, "flash-local": FLASH_LOCAL_UNIT,
                "ornith-122b": ORNITH_UNIT, "flash-unsloth": FLASH_UNSLOTH_UNIT, "image-h3": "qwen38-image-h3.service",
                "transcribe": TRANSCRIBE_UNIT, "lfm25": LFM25_UNIT, "lfm3": LFM3_UNIT, "inkling": INKLING_UNIT,
                "qwen4-35b": QWEN4_35B_UNIT, "flash": "qwen38-flash.service", "27b": "qwen38-sglang.service"}


def served_snapshot(text: str, model: str, allow=None, rev: str | None = None):
    """(state, snapshot) of the checkpoint a unit or launcher serves: its model at the revision
    it names (--revision, or rev for another checkpoint it names, a drafter), or the one refs/main
    names (HF_HUB_OFFLINE), in the cache it reads (its HF_HOME or its mount,
    ~/.cache/huggingface when it names none): complete (registry.snapshot_complete, for what the
    lane serves), incomplete or absent. Another lane's cache, where the same model may be whole,
    is not the one this unit starts from."""
    if rev is None:
        m = re.search(r"--revision\s+([0-9a-f]{40})\b", text)
        rev = m.group(1) if m else None
    state, where = "absent", None
    for d in rg.cache_dirs([text]) or [str(Path.home() / ".cache/huggingface")]:
        repo_dir = Path(d) / "hub" / ("models--" + model.replace("/", "--"))
        r = rev
        if not r:
            try:
                r = (repo_dir / "refs" / "main").read_text().strip()
            except OSError:
                continue
        snap = repo_dir / "snapshots" / r
        if snap.is_dir():
            where = snap
            if rg.snapshot_complete(snap, allow):
                return "complete", snap
            state = "incomplete"
    return state, where


def lane_startable(lane: str):
    """Whether a lane can start as it is installed, what its Start does with no switch: built
    (lane_prepared), the checkpoint its unit or launcher serves whole on the disk, the chat
    template it names there (the text lanes), and the 27B's checkpoint config set for the
    window its unit serves (patch-yarn.py). A lane installed on demand is all that once its Load
    has switched to it; its preparation builds the runtime only, and a Load that stopped there
    (the page closed during a preparation) left a Start that crash-looped, stopping the lane
    that served on its way through the unit's Conflicts= (found in review, 2026-10-15). What
    cannot be read (a model given as a path, a template outside the mounts) does not hold it
    back. None when the lane is not installed."""
    built = lane_prepared(lane)
    if not built:
        return built
    unit = UNIT_OF_LANE[lane]
    path = {"image": IMAGE_UNIT_PATH, "video": VIDEO_UNIT_PATH, "kolibri": KOLIBRI_UNIT_PATH,
            "nemotron": NEMOTRON_UNIT_PATH, "nemotron-super": NEMOTRON_SUPER_UNIT_PATH,
            "flash-local": FLASH_LOCAL_UNIT_PATH, "ornith-122b": ORNITH_122B_UNIT_PATH,
            "flash-unsloth": FLASH_UNSLOTH_UNIT_PATH, "image-h3": IMAGE_H3_UNIT_PATH,
            "transcribe": TRANSCRIBE_UNIT_PATH, "lfm25": LFM25_UNIT_PATH, "lfm3": LFM3_UNIT_PATH,
            "inkling": INKLING_UNIT_PATH, "qwen4-35b": QWEN4_35B_UNIT_PATH}.get(lane) or UNIT_PATHS[unit]
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    # a path in quotes, as a unit edited by hand may write it, read without them; the mount
    # read-only too (:ro), as the engines have it since 2026-10-18
    # (--chat-template-file on a llama.cpp lane)
    tmpl = re.search(r"--chat-template(?:-file)?\s+[\"']?/out/([^\s\"']+)", text)
    out = re.search(r"-v\s+[\"']?([^ :\"']+)[\"']?:/out(?=[:\"'\s]|$)", text, re.M)
    # or the template mounted on its own, as the Qwen3.8 Flash-Next FP4-Local lane mounts it (--mount): read by the
    # directory's mount only, its check was passed by (found in review, 2026-10-20)
    alone = tmpl and re.search(r"--mount\s+type=bind,source=([^,\s]+),target=/out/" + re.escape(tmpl.group(1))
                               + r"(?=[,\s])", text)
    if tmpl and (out or alone):
        try:
            if (Path(alone.group(1)) if alone else Path(out.group(1)) / tmpl.group(1)).stat().st_size == 0:
                return False
        except OSError:
            return False
    # A llama.cpp lane's unit names its files by their paths in the cache (llama-server takes files, not a repository
    # and a revision), and its start checks them before its engine (llamacpp-files.sh, the head of its ExecStart): the
    # same files by the same rule here, a file there and not empty, and the check itself, without which every start of
    # the unit is refused.
    llama = re.search(r"check=(/\S+/llamacpp-files\.sh);.*?bash \"\$\$check\" \S+ \S+ (.+?) \|\| exit", text, re.S)
    if llama:
        if not Path(llama.group(1)).is_file():
            return False
        for f in llama.group(2).split():
            try:
                if Path(f).stat().st_size == 0:
                    return False
            except OSError:
                return False
        return True
    model = unit_target(unit).get("model")
    if not model or model.startswith(("/", ".")):
        return True
    allow = None
    # the partition patterns are MiniMax-H3's, as install-video.sh and the switch apply them; a
    # lane installed on another model serves its whole repo (found in review, 2026-10-15)
    if lane == "video" and model == "MiniMaxAI/MiniMax-H3":
        try:
            switch_text = (REPO_DIR / "switch-model.sh").read_text()
        except OSError:
            switch_text = ""
        allow = rg.video_allow(switch_text, video_variant() or "fl2va")
    if lane == "image-h3":
        try:
            allow = rg.image_h3_allow((REPO_DIR / "install-image-h3.sh").read_text())
        except OSError:
            pass
    # a unit that names its checkpoint by its snapshot's path (MiniMax-H3-Image since v1.50.0) serves that revision, which
    # refs/main need not name (review of v1.50)
    at = re.search(r"--model-path\s+\S*/snapshots/([0-9a-f]{40})/?(?=\s|$)", text)
    state, snap = served_snapshot(text, model, allow, rev=at.group(1) if at else None)
    if state != "complete":
        return False
    # MiniMax-H3-Image loads its text encoder from the folder its unit names (MiniMax-H3's, at the revision
    # it pins): whole too, as its weights are
    encoder = re.search(r"--text-encoder-path\s+(/\S+)", text)
    if encoder and not rg.snapshot_complete(Path(encoder.group(1))):
        return False
    # The Flash FP4-Local unit checks its files with flash-local-files.sh before its engine: the
    # check gone, it refuses every start, and a Load that only started it could not bring it back
    # (its switch's stage puts it in; found in review, 2026-10-20).
    for check in re.findall(r"(/\S+/flash-local-files\.sh)\b", text):
        if not Path(check).is_file():
            return False
    # It mounts the copies of its n-gram table, file by file, when its cache is on another disk
    # (ple-table.py): a copy is there when it has its original's size in the cache, as its unit's
    # check and ple-table.py read it; one gone, empty or cut short, the unit refuses the start, and
    # three rules for one fact had drifted apart (found in review, 2026-10-20).
    hf = re.search(r"-v\s+(\S+?):/root/\.cache/huggingface(?=\s)", text)
    for src, rel in re.findall(r"-v\s+(\S+?):/root/\.cache/huggingface/(hub/\S+/blobs/[0-9a-f]{64}):ro", text):
        try:
            size = Path(src).stat().st_size if Path(src).is_file() else 0
            if size == 0 or (hf and size != (Path(hf.group(1)) / rel).stat().st_size):
                return False
            # a copy of another repository's file than the blob it is served over (the MTP head diffbot retrained, over
            # the checkpoint's shard): the unit's check looks for its original by its name in every repository of the
            # cache. That repository deleted (the Library), the unit refused every start while this said startable,
            # and a Load that only started the lane never fetched it back (code review of v1.61.0)
            name = Path(src).name
            if hf and name != Path(rel).name and not any(
                    o.is_file() and o.stat().st_size == size
                    for o in (Path(hf.group(1)) / "hub").glob(f"models--*/blobs/{name}")):
                return False
        except OSError:
            return False
    # a Nemotron lane loads its drafter with the checkpoint, from the cache, offline: both whole
    # (found on the reference box, 2026-10-16)
    draft = re.search(r"--speculative-config\.model\s+(\S+)", text)
    drev = re.search(r"--speculative-config\.revision\s+([0-9a-f]{40})\b", text)
    if draft and drev and not draft.group(1).startswith(("/", ".")):
        if served_snapshot(text, draft.group(1), rev=drev.group(1))[0] != "complete":
            return False
    # and an SGLang lane its draft, named the way SGLang takes it: the Liquid AI LFM2.5 24B-A2B lane's DSpark draft and
    # the Qwen4 35B-A3B lane's DFlash2 draft, which their switch fetches with their checkpoint (the 27B's DFlash2 draft
    # is its preparation's, lane_prepared)
    draft = re.search(r"--speculative-draft-model-path\s+(\S+)", text)
    drev = re.search(r"--speculative-draft-model-revision\s+([0-9a-f]{40})\b", text)
    if lane in ("lfm25", "qwen4-35b") and draft and drev:
        if served_snapshot(text, draft.group(1), rev=drev.group(1))[0] != "complete":
            return False
    if lane == "27b":
        try:
            cfg = json.loads((snap / "config.json").read_text())
        except (OSError, ValueError):
            return False
        tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
        if (isinstance(tc, dict) and tc.get("max_position_embeddings") == 1010000) != ("--context-length 1010000" in text):
            return False
    return True


@guard
def collect_lanes_startable():
    """30 s tier: which side lanes can start as installed (their Start), lane_startable."""
    return {lane: lane_startable(lane) for lane in ("image", "video", "kolibri", "nemotron", "nemotron-super", "flash-local", "ornith-122b",
                                                    "flash-unsloth", "image-h3", "transcribe", "lfm25", "lfm3", "inkling",
                                                    "qwen4-35b", "flash", "27b")}


def engine_table() -> dict:
    """engines.py's table for the page, each unit saying whether the unit file its installer wrote starts the image
    its installer pins (pinned: True or False, None when the cockpit cannot tell: no unit file, a diffusion lane's
    wheel, engine-inputs.py unreadable). A lane installed on an image of the operator's is not given the pin's version
    (decision 1178: the installed image's; code review of v1.45.0)."""
    table = en.page_table()
    try:
        ei = _engine_inputs()
    except Exception:  # noqa: BLE001
        return table
    hf = str(Path.home() / ".cache/huggingface")
    for unit, row in table.items():
        path = UNIT_DIR / unit
        row["window"] = None
        if "@sha256:" not in row["pin"] or not path.is_file():    # a wheel, or no unit: nothing to read
            row["pinned"] = None
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            row["pinned"] = None
            continue
        # the window the unit starts its engine with (FLASH_LOCAL_CONTEXT=1m, discussion #63), where the unit says it;
        # a llama.cpp lane's, one request's: its -c, shared with -kvu, or split between its requests without it
        m = re.search(r"--(?:max-model-len|context-length) (\d+)", text)
        row["window"] = int(m.group(1)) if m else llamacpp_window(text)
        try:
            row["pinned"] = en.runs_pin(unit, ei.inputs(str(path), str(CONFIG_DIR), hf, [], text=text)[1])
        except Exception:  # noqa: BLE001
            row["pinned"] = None
    return table


def proxy_unit_env() -> tuple[str, dict, bool]:
    """The proxy's unit as systemd runs it: what it shows, which holds its keys and is for this process alone, the three names
    the cockpit reads of its environment (the interface, the certificate, the file of client keys), and whether a file it
    takes its environment from could not be read."""
    show = run(["systemctl", "show", "qwen38-keepalive.service", "-p", "ExecStart", "-p", "Environment",
                "-p", "EnvironmentFiles"], timeout=5) or ""
    names = r"(?<![A-Za-z0-9_])(PROXY_BIND|QWEN38_TLS_CERT|QWEN38_CLIENT_KEYS_FILE)="
    env = dict(re.findall(names + r"(\S*)", show))
    # and the files the unit reads its environment from, which systemctl show does not unfold: the docs put the
    # proxy's secrets there, a certificate or client keys among them (review of v1.45.1). The three names only; a file
    # this user cannot read is said, as what it sets is then unknown
    unread = False
    for path, optional in re.findall(r"^EnvironmentFiles=(\S+)(?: \(ignore_errors=(yes|no)\))?", show, re.M):
        try:
            text = Path(path).read_text(errors="replace")
        except OSError:
            unread = unread or optional != "yes"
            continue
        for k, v in re.findall(r"^\s*(?:export\s+)?" + names + r"[\"']?([^\"'\s#]*)", text, re.M):
            env[k] = v
    return show, env, unread


class NoClientKey(Exception):
    """The proxy knows its clients by their keys, and the cockpit has none of its own: in words that say what to add."""


def proxy_bearer() -> str:
    """The key the cockpit's own calls to the proxy carry (Smoke, Decide): the box's, or, where the proxy knows its
    clients by their keys (docs/clients.md), the one its file labels "cockpit". With the box's, which that proxy refuses as
    any key it does not list, Smoke and Decide failed on such a box with a 401 that said nothing of it (2026-12-01)."""
    path = proxy_unit_env()[1].get("QWEN38_CLIENT_KEYS_FILE")
    if not path:
        return api_key()
    knows = f"this box's proxy knows its clients by their keys ({path})"
    try:
        keys = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise NoClientKey(f"{knows}, and the cockpit cannot read them ({type(e).__name__})") from None
    mine = next((k for k, label in (keys.items() if isinstance(keys, dict) else ())
                 if isinstance(label, str) and label.strip().lower() == "cockpit" and re.fullmatch(r"[!-~]+", k)), None)
    if mine is None:
        raise NoClientKey(f'{knows}, and none of them is the cockpit\'s: add one to it, labelled "cockpit" '
                          '({"<a long random key>": "cockpit"}), then sudo systemctl restart qwen38-keepalive')
    return mine


def collect_api() -> dict:
    """Where a client sends its requests: the keepalive proxy's port, the interface it listens on, whether it speaks
    TLS and whether it takes keys of its own, read from its unit as systemd runs it (Hasan, 2026-10-18: the address
    to give a client, plain and in sight, for whoever reads nothing else). Only these four are taken from the unit,
    whose environment holds keys: nothing else of it leaves this function. The host is the page's to add, the address
    the browser reached the cockpit by, the one that works from there. The transcribe lane's own unit is read the
    same way, for its bind and port alone: it serves no text, so while it serves the proxy's address says nothing
    of it, and no key leaves its unit either."""
    show, env, unread = proxy_unit_env()
    port = re.search(r"keepalive-proxy\.py (\d+)", show)
    # the box's addresses another machine can reach it by, the tailnet's first: the page opened on the box itself
    # (127.0.0.1) has no other to offer (captures of 2026-11-09). Container bridges are no one's way in
    addrs = []
    for line in (run(["ip", "-4", "-o", "addr", "show", "scope", "global"], timeout=5) or "").splitlines():
        f = line.split()
        if len(f) >= 4 and f[2] == "inet" and not f[1].startswith(("docker", "br-", "veth", "virbr", "cni", "flannel")):
            addrs.append({"iface": f[1], "addr": f[3].split("/")[0]})
    addrs.sort(key=lambda a: not a["iface"].startswith("tailscale"))
    return {"node_id": "local", "known": bool(port), "port": int(port.group(1)) if port else PROXY_PORT,
            "bind": env.get("PROXY_BIND") or "0.0.0.0", "tls": bool(env.get("QWEN38_TLS_CERT")),
            "client_keys": bool(env.get("QWEN38_CLIENT_KEYS_FILE")), "key_file": str(CONFIG_DIR / "api-key"),
            "env_unread": unread, "addresses": addrs,
            "transcribe": {"installed": TRANSCRIBE_UNIT_PATH.exists(), "base": transcribe_base(), "port": transcribe_port()}}


def collect_engine_table() -> dict:
    """Each lane's engine and its version, named the same way everywhere on the page (decision 1178): engine_table()
    every 30 s, the first time at the cockpit's start. Read once into the page's config, an install-<lane>.sh run
    alone afterwards (no restart of the cockpit) changed what a unit starts unsaid (code review of v1.45.0)."""
    return {"node_id": "local", "table": engine_table()}


TIERS = [
    (1.0, {"machine": collect_machine, "engine_fast": collect_engine_fast, "job": collect_jobs}),
    (2.0, {"lifecycle": collect_lifecycle}),
    (90.0, {"canary": collect_canary}),
    (3.0, {"gpu": collect_gpu, "decode": collect_decode_telemetry, "experts": collect_experts}),
    (5.0, {"units": collect_units, "containers": collect_containers,
           "feed": collect_feed, "agent": collect_agent, "speech": collect_speech}),
    # its own thread: a /metrics read can wait its whole 4 s on an engine slow to answer,
    # and the units, the feed and the agent must not wait with it
    (5.0, {"metrics": collect_engine_metrics}),
    # its own thread too: the Transcribe lane's /metrics read can wait its whole 4 s as well
    # (its model loading, say), and the metrics window's reads must not wait with it
    # (review 2026-11-19, D3)
    (5.0, {"transcribe": collect_transcribe}),
    # the other box of a pair (decision 975), its own thread too: a box that went holds its read 8 s
    (5.0, {"pair": collect_pair}),
    (30.0, {"engine_info": collect_engine_info, "engine_table": collect_engine_table, "api": collect_api,
            "repo": collect_repo,
            "kernel": collect_kernel,
            "lanes_ready": collect_lanes_ready, "lanes_startable": collect_lanes_startable, "pending": collect_pending,
            "pending_targets": collect_pending_targets,
            "opencode": collect_opencode, "reqguard": collect_guard,
            "update": collect_update}),
]


# expected refresh period per collector, so the UI can tell a stale panel from a slow one
PERIODS = {name: period for period, cols in TIERS for name in cols}
STATE["config"] = {"data": {"usable_frac": USABLE_FRAC, "version": VERSION, "dry_run": DRY_RUN,
                            "repo_dir": str(REPO_DIR), "periods": PERIODS,
                            "agent_port": AGENT_PORT,
                            # where the box's engine and its proxy answer, as the page names them (PORT=, PROXY_PORT=)
                            "ports": {"engine": ENGINE_PORT, "proxy": PROXY_PORT},
                            # the channel this box's updates follow (get.sh, decision 1529):
                            # stable, the latest published release, or edge, main. The page
                            # says which one this box is on and how to switch
                            "channel": channel(),
                            # the page says what happens to a wedged engine, and on a default
                            # install that is nothing: it promised the belt's restart regardless
                            "autoheal": AUTOHEAL, "autoheal_grace_s": AUTOHEAL_GRACE,
                            "zombie_restart": ZOMBIE_RESTART,
                            # the exact command of each GPU clock cap, which the sheet shows before it runs
                            "gpu_clock_argv": GPU_CLOCK_ARGV,
                            # update_stack runs the installer again (the Agent view's hint);
                            # update is the README's one command, run from this checkout so that
                            # get.sh updates this clone: install.sh alone fetches nothing, and
                            # Settings gave it as the update (found in review, 2026-10-14). It is
                            # the long form, get.sh from GitHub itself (v1.41.0): get.alzeo.ai
                            # redirects to that file, and a box already installed trusts no new
                            # party for its updates, nor fails behind a network that lets only
                            # GitHub through
                            "terminal_only": {"update_stack": f"cd {REPO_DIR} && ./install.sh",
                                              "update": f"cd {REPO_DIR} && curl -fsSL https://raw."
                                                        "githubusercontent.com/hasso5703/alzeo/main/get.sh | bash",
                                              # every setting but the site's to the recommended one,
                                              # the operator's choices too (v1.36.0, 2026-10-17)
                                              "recommended": f"cd {REPO_DIR} && curl -fsSL https://raw."
                                                             "githubusercontent.com/hasso5703/alzeo/main/get.sh"
                                                             " | bash -s -- --recommended",
                                              "install_agent": f'cd {REPO_DIR} && OPENCODE_MAJOR="$(head -1 "$HOME/.config/qwen38/opencode.major" 2>/dev/null || echo 1)" dashboard/install-agent.sh'}},
                   "ts": time.time()}


def sampler(period: float, collectors: dict):
    """One tier. A collector that raises is that collector's error, never the tier's: the
    thread had no try, so one exception ended it and froze every panel of its tier until
    the cockpit restarted, the 1 s tier's memory-floor abort included (found in review,
    2026-09-24: collect_jobs had no @guard and could raise under a job change)."""
    while True:
        t0 = time.time()
        for name, fn in collectors.items():
            try:
                snap = fn()
            except Exception as e:  # noqa: BLE001 (isolation by design, as in guard)
                snap = {"error": f"{type(e).__name__}: {e}"}
            with STATE_LOCK:
                STATE[name] = {"data": snap, "ts": time.time()}
        with EVENT:
            EVENT.notify_all()
        time.sleep(max(0.2, period - (time.time() - t0)))


def state_changes(state: dict, sent: dict) -> dict:
    """The collectors read since a page's last frame: each one's data and time, its time alone when its data is the same.
    `sent` is that page's, and says afterwards what it has. The whole state was sent 2.6 times a second, 77 KB/s a tab
    left open (found in the audit of 2026-11-30)."""
    out = {}
    for name, wrap in state.items():
        was = sent.get(name)
        if was and was[0] is wrap:
            continue
        data = json.dumps(wrap["data"])     # as text: a collector may hand the same object again, changed
        out[name] = {"ts": wrap["ts"]} if was and was[1] == data else wrap
        sent[name] = (wrap, data)
    return out


# ── Actions: fixed argv registry + supervised jobs ───────────────────────────
# Every mutating capability is a registry entry with a FIXED argv (or an argv
# template whose every parameter is validated against a closed enum). The UI
# renders from this registry; the backend never builds commands from free text.
AUDIT_LOG = CONFIG_DIR / "cockpit-audit.log"

# The image lane is here because a cockpit whose Image tab tells you to open a terminal
# is not a cockpit, and the video lane for the same reason. Starting either stops the
# text lane (each unit's own Conflicts=), which is why the modal says so before it runs.
SERVING_UNITS = {"qwen38-sglang.service", "qwen38-flash.service",
                 "qwen38-keepalive.service", "qwen38-image.service",
                 "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service",
                 "qwen38-nemotron-super.service", "qwen38-flash-local.service", "qwen38-ornith-122b.service",
                 "qwen38-flash-unsloth.service", "qwen38-image-h3.service", "qwen38-transcribe.service",
                 "qwen38-lfm25.service", "qwen38-lfm3.service", "qwen38-inkling.service", QWEN4_35B_UNIT, EMBED_UNIT,
                 CLIPSTRAL_UNIT,
                 OCR_UNIT, AGENT_UNIT}
# enable: an embed lane's Load makes it the boot lane of its own (beside every lane), the one verb
# the cockpit's Load of a lane with no switch target needs (the switch enables the others); disable
# takes that back, from its card, as the speech lane's card does (code review of v1.60.0: once loaded,
# nothing on the page took it out of the boot, and Stop holds until the next boot only). Both are
# offered for the lanes beside alone (ENABLE_UNITS): an engine lane takes the boot by its switch, and
# an enable of one beside the boot lane would start two engines at boot (review, 2026-11-19).
UNIT_VERBS = {"start", "stop", "restart", "enable", "disable"}
ENABLE_UNITS = {EMBED_UNIT, CLIPSTRAL_UNIT, OCR_UNIT}

def _lane_unit_texts() -> list[str]:
    """What every lane's installed unit or launcher says (the caches it reads, the revisions it
    serves), '' for one not installed."""
    texts = []
    for path in (UNIT_PATHS["qwen38-sglang.service"], UNIT_PATHS["qwen38-flash.service"],
                 KOLIBRI_UNIT_PATH, NEMOTRON_UNIT_PATH, NEMOTRON_SUPER_UNIT_PATH, FLASH_LOCAL_UNIT_PATH,
                 ORNITH_122B_UNIT_PATH, FLASH_UNSLOTH_UNIT_PATH, IMAGE_UNIT_PATH, VIDEO_UNIT_PATH, IMAGE_H3_UNIT_PATH,
                 TRANSCRIBE_UNIT_PATH, LFM25_UNIT_PATH, LFM3_UNIT_PATH, INKLING_UNIT_PATH, QWEN4_35B_UNIT_PATH, EMBED_UNIT_PATH,
                 CLIPSTRAL_UNIT_PATH,
                 OCR_UNIT_PATH):
        try:
            texts.append(path.read_text(errors="replace"))
        except OSError:
            texts.append("")
    return texts


# The jobs that download (a switch, a Download, a preparation) are ended for not moving, not for taking long: once none
# of their processes has done anything for JOB_IDLE_S (session_activity), and at JOB_CAP_S whatever they do. Their
# deadline was a time, 30 min, then 2 h for a checkpoint and 3 with an image: the video lane's 145 GB in 2 h asked
# 161 Mbit/s of a line, and the person read "failed" over a download that went well (2026-11-30). An hour, since a step
# may say nothing for long (a layer of an image, a copy of 33 GB, a pip install); a day is 25 Mbit/s for the heaviest.
JOB_IDLE_S, JOB_CAP_S = 3600, 86400

ACTIONS = {
    # systemd control (privileged: requires the sudoers drop-in, see
    # dashboard/sudoers-cockpit.template)
    "unit": {
        "danger": "medium",
        # the speech lane's unit too (v1.58.0): started and stopped like any, and none of SERVING_UNITS, whose
        # updates can wait for a Load
        "params": {"verb": sorted(UNIT_VERBS), "unit": sorted(SERVING_UNITS | {SPEECH_UNIT})},
        "argv": lambda p: ["sudo", "-n", "/usr/bin/systemctl", p["verb"], p["unit"]],
        "timeout": 90,
    },
    # the speech lane with the box, or not: it holds 2.5 GB of host memory once running (docs/speech-lane.md),
    # so it is the person's choice, the one SPEECH_BOOT=1 makes at install
    "speech_boot": {
        "danger": "low",
        "params": {"verb": ["disable", "enable"]},
        "argv": lambda p: ["sudo", "-n", "/usr/bin/systemctl", p["verb"], SPEECH_UNIT],
        "timeout": 30,
    },
    # no lane started with the box, or this one no longer: the boot lane could be moved (a switch) and never taken away
    # (visual audit, 2026-11-30). The other way is the switch's, which points the boot at a lane whose files are whole
    "boot_off": {
        "danger": "low",
        "params": {"unit": sorted(lc.ENGINE_UNITS)},
        "argv": lambda p: ["sudo", "-n", "/usr/bin/systemctl", "disable", p["unit"]],
        "timeout": 30,
    },
    # model switch (repo script: it never starts, stops or restarts an engine)
    "switch": {
        "danger": "medium",
        "params": {"target": ["stock", "uncensored", "fp8", "uncensored-fp8", "arete", "daisyrose",
                              "flash", "flash-nvda", "flash-uncensored", "flash-local", "flash-local-dflash2",
                              "image", "image-turbo",
                              "video", "kolibri", "kolibri-nvfp4", "nemotron", "nemotron-super", "ornith-122b",
                              "flash-unsloth", "flash-unsloth-iq3", "image-h3", "transcribe", "lfm25", "lfm3",
                              "inkling", "qwen4-35b"]},
        "argv": lambda p: ["bash", str(REPO_DIR / "switch-model.sh"), p["target"]],
        # A switch can download a whole checkpoint (JOB_IDLE_S). Past its deadline the job's
        # whole process group is stopped (run_job): the download went on after the job said
        # "failed" (found in review, 2026-09-24).
        "timeout": JOB_CAP_S, "idle": JOB_IDLE_S,
    },
    # engine cache flush (harmless, engine-level)
    "flush_cache": {
        "danger": "low",
        "params": {},
        "argv": None,  # python job, see JOB_FUNCS
        "timeout": 20,
    },
    # NOTE: no "update_stack" here. install.sh needs an interactive sudo (units, cp,
    # sed) that a service without a tty cannot give; a half-applied install from a
    # button is the one failure this cockpit must never cause. The Settings tab shows
    # the exact terminal command instead (STATE config: terminal_only).
    # abort every in-flight generation (orphans left by vanished clients)
    "abort_all": {
        "danger": "medium",
        "params": {},
        "argv": None,
        "timeout": 10,
    },
    # make opencode ask for no more than the served engine can hold, and make the Agent
    # tab's server run those limits: it reads its config only at startup
    "fit_opencode": {
        "danger": "low",
        "params": {},
        "argv": lambda p: ["python3", str(REPO_DIR / "oc-fit-limits.py"), "--restart-agent"],
        "timeout": 60,
    },
    # diagnostics bundle for issue reports (logs, state, versions; key masked)
    "diag_bundle": {
        "danger": "low",
        "params": {},
        "argv": None,
        "timeout": 60,
    },
    # delete the stray revisions from the caches the lanes read (the models view): what the
    # scan offers, read again by the job; the page sends no name and no path
    "delete_strays": {
        "danger": "medium",
        "params": {},
        "argv": None,
        "timeout": 600,
    },
    # health smoke: one canary through the proxy
    "smoke": {
        "danger": "low",
        "params": {},
        "argv": None,
        "timeout": 300,
    },
    # the GPU clock cap (Machine view): a python job, which runs the cap's argv from GPU_CLOCK_ARGV
    # (privileged: its exact sudoers lines), then keeps the choice for the cockpit's next start. No
    # argv template here: "0,2400" carries the value inside one argument, which the table spells whole.
    "gpu_clock": {
        "danger": "low",
        "params": {"cap": list(GPU_CLOCK_CAPS)},
        "argv": None,
        "timeout": 60,
    },
}

# Library's Download: the switch's own target list, and its argv with --fetch, which fetches
# the target's checkpoint as the switch does and changes nothing else (switch-model.sh).
ACTIONS["fetch"] = {
    "danger": "low",
    "params": {"target": ACTIONS["switch"]["params"]["target"]},
    "argv": lambda p: ["bash", str(REPO_DIR / "switch-model.sh"), p["target"], "--fetch"],
    "timeout": JOB_CAP_S, "idle": JOB_IDLE_S,
}
# The clients of a lane that follow its unit's window (switch-model.sh <target> --clients: opencode, and through its
# config pi and claude-local), set for the window of its unit in place and nothing else. The Load of such a lane that
# serves without being the boot lane, with an update owed to it, sets them before its restart, where its switch would
# have pointed the boot at it (base.js, laneJourneySteps; review of v1.48.0, 2026-11-13).
ACTIONS["clients"] = {
    "danger": "low",
    "params": {"target": ["flash-local", "flash-unsloth", "flash-unsloth-iq3"]},
    "argv": lambda p: ["bash", str(REPO_DIR / "switch-model.sh"), p["target"], "--clients"],
    "timeout": 300,
}
# Every lane but the one that serves is installed on demand: its units at install, its runtime
# at its first Load, built as the user (no sudo) by prepare-lane.sh, which takes the lane as an
# argument of its own. The target the Load loads names the lane, and goes over too for the flash
# and 27B lanes, whose preparation fetches that target's checkpoint (the flash lane's draft
# vocabulary is built from it): it fetched the one their launcher or unit named, the default,
# and the switch then fetched the one loaded (135 GB more for a first Load of flash-nvda, and a
# switch refused for room after that, found in review, 2026-10-15).
def target_lane(target: str) -> str:
    """The lane a switch target belongs to, by prepare-lane.sh's names."""
    if target in ("image", "image-turbo"):
        return "image"
    if target == "image-h3":
        return "image-h3"
    if target == "transcribe":
        return "transcribe"
    if target == "lfm25":
        return "lfm25"
    if target == "lfm3":
        return "lfm3"
    if target == "inkling":
        return "inkling"
    if target == "qwen4-35b":
        return "qwen4-35b"
    if target in ("embeddings", "clipstral", "ocr"):
        return target
    if target == "video":
        return "video"
    if target.startswith("kolibri"):
        return "kolibri"
    if target == "nemotron-super":
        return "nemotron-super"
    if target.startswith("nemotron"):
        return "nemotron"
    # a lane of its own, before the flash lane's prefix takes it for one of its targets
    if target == "flash-local-dflash2":
        return "flash-local"
    if target == "flash-local":
        return "flash-local"
    if target == "ornith-122b":
        return "ornith-122b"
    if target.startswith("flash-unsloth"):
        return "flash-unsloth"
    if target.startswith("flash"):
        return "flash"
    return "27b"


ACTIONS["prepare"] = {
    "danger": "low",
    # a lane beside's Load prepares it too, with no switch target of its own (beside every lane)
    "params": {"target": ACTIONS["switch"]["params"]["target"] + ["embeddings", "clipstral", "ocr"]},
    "argv": lambda p: ["bash", str(REPO_DIR / "prepare-lane.sh"), target_lane(p["target"])]
                      + ([p["target"]] if target_lane(p["target"]) in ("flash", "27b") else []),
    # The flash lane's image (15 GB) and its checkpoint (up to 136 GB) in one job. Past its
    # deadline the job's process group is stopped (run_job); a Load again resumes what came.
    "timeout": JOB_CAP_S, "idle": JOB_IDLE_S,
}


# Which pin each switch target serves (registry.PIN_MODELS names its repo).
TARGET_PIN = {"stock": "STOCK_REV", "uncensored": "UNC_REV", "fp8": "FP8_REV", "uncensored-fp8": "UNCFP8_REV",
              "arete": "ARETE_REV", "daisyrose": "DAISYROSE_REV",
              "flash": "FLASH_REV", "flash-nvda": "FLASH_NVDA_REV", "flash-uncensored": "FLASH_UNC_REV",
              "image": "IMAGE_MODEL_PIN_REV", "image-turbo": "IMAGE_TURBO_PIN_REV",
              "video": "VIDEO_MODEL_PIN_REV", "kolibri": "KOLIBRI_FP8_REV", "kolibri-nvfp4": "KOLIBRI_NVFP4_REV",
              "nemotron": "NEMOTRON_BOLT_REV", "nemotron-super": "NEMOTRON_SUPER_REV",
              "flash-local": "FLASH_LOCAL_REV", "flash-local-dflash2": "FLASH_LOCAL_REV", "ornith-122b": "ORNITH_122B_REV",
              "flash-unsloth": "FLASH_UNSLOTH_REV",
              # the Unsloth GGUF lane's two targets, two folders of one repository at one revision
              "flash-unsloth-iq3": "FLASH_UNSLOTH_REV",
              "image-h3": "IMAGE_H3_MODEL_PIN_REV", "transcribe": "TRANSCRIBE_REV", "lfm25": "LFM25_REV",
              "lfm3": "LFM3_REV", "inkling": "INKLING_REV", "qwen4-35b": "QWEN4_35B_REV"}
# The Nemotron lanes load a drafter with the checkpoint, and their Download (the switch's --fetch)
# fetches both: Library's state of such a target counts its drafter too. Bolt's read whole with its
# drafter missing, which its Load then fetched (found on the reference box, 2026-10-15). The 27B's
# DFlash2 draft belongs to its lane's preparation instead (lane_prepared), not to a target. The
# Flash FP4-Local lane's second target, flash-local-dflash2, loads its DFlash2 drafter the same
# way: its state is whole with its drafter whole, begun with either begun, absent with none.
TARGET_DRAFT_PIN = {"nemotron": "NEMOTRON_BOLT_DRAFT_REV", "nemotron-super": "NEMOTRON_SUPER_DRAFT_REV",
                    # the Flash FP4-Local lane's second target, with its DFlash2 drafter
                    "flash-local-dflash2": "FLASH_LOCAL_DRAFT_REV",
                    # the Unsloth GGUF lane's DFlash2 draft, which its Download fetches with its parts
                    "flash-unsloth": "FLASH_UNSLOTH_DRAFT_REV", "flash-unsloth-iq3": "FLASH_UNSLOTH_DRAFT_REV",
                    # MiniMax-H3-Image's text encoder, MiniMax-H3's text_encoder/ folder, which its Download fetches with it
                    "image-h3": "IMAGE_H3_ENCODER_PIN_REV",
                    # the Liquid AI LFM2.5 24B-A2B lane's DSpark draft, which its Download fetches with its checkpoint
                    "lfm25": "LFM25_DRAFT_REV",
                    # the Qwen4 35B-A3B lane's DFlash2 draft, which its Download fetches with its checkpoint
                    "qwen4-35b": "QWEN4_35B_DRAFT_REV"}
# What of a drafter's repository a target loads, when not all of it: the text encoder's folder of MiniMax-H3,
# whose snapshot holds the video lane's partitions too
TARGET_DRAFT_ALLOW = {"image-h3": ["text_encoder/*"]}


def h3_encoder_whole(snap: Path) -> bool:
    """MiniMax-H3's text encoder whole in any of its three folders at this snapshot (the root's, FL2VA's or Ref2VA's:
    the same blobs): its fetch then only links them, nothing is downloaded. lanes.sh h3_encoder_cached's rule, which the
    installer and the switch read; here, so the Library does not call a box whose video lane has its weights "begun"."""
    for d in (snap / "text_encoder", snap / "FL2VA" / "text_encoder", snap / "Ref2VA" / "text_encoder"):
        try:
            shards = set(json.loads((d / "model.safetensors.index.json").read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if shards and all((d / sh).exists() for sh in shards):
            return True
    return False
# A target that serves some files of a repository that holds others: the variables of the lane's installer that pin
# them (PATH=SHA256:SIZE), whose paths alone count in its Library state. The Unsloth GGUF lane's two targets are two
# folders of one repository at one revision: its snapshot counted whole, either one read "on disk" once the other's
# files were there (v1.49).
TARGET_FILES = {"flash-unsloth": ("install-flash-unsloth.sh", "FLASH_UNSLOTH_PART"),
                "flash-unsloth-iq3": ("install-flash-unsloth.sh", "FLASH_UNSLOTH_IQ3_PART"),
                # mradermacher's repository holds every quantization of NVIDIA's model: the lane serves its Q8_0 and its
                # F16 projector, pinned each by a variable of its own (v1.51)
                "transcribe": ("install-transcribe.sh", ("TRANSCRIBE_FILE", "TRANSCRIBE_MMPROJ"))}


def _read_once() -> dict:
    """One read of what the clone's scripts pin (read_pins): {pins, texts, files, missed, why: {repository: what it
    missed of it}, targets it leaves unknown, pins_lost}."""
    pins, texts, missed, why, targets, unread = {}, {}, [], {}, set(), False
    for f in rg.PIN_FILES:
        try:
            texts[f] = (REPO_DIR / f).read_text()
        except OSError:
            missed.append(f"{f} not read")
            unread = True
            continue
        pins.update(rg.parse_pins(texts[f]))
    lost = sorted(set(rg.PIN_MODELS) - set(pins))
    for var in lost:
        missed.append(f"{var} not found")
        why.setdefault(rg.PIN_MODELS[var], []).append(f"{var} not found")
    files = {t: (rg.pinned_paths(texts.get(script, ""), prefix) if isinstance(prefix, str)
                 else rg.pinned_files(texts.get(script, ""), prefix)) for t, (script, prefix) in TARGET_FILES.items()}
    for t, paths in files.items():
        # every file of a target pinned by its own variables found too (pinned_files leaves one not found out)
        named = TARGET_FILES[t][1]
        if not (paths and rg.splits_whole(paths)) or (not isinstance(named, str) and len(paths) != len(named)):
            said = f"{t}'s parts not all found in {TARGET_FILES[t][0]}"
            missed.append(said)
            why.setdefault(rg.PIN_MODELS[TARGET_PIN[t]], []).append(said)
            targets.add(t)
    if not rg.VIDEO_ALLOW_RE.search(texts.get("switch-model.sh", "")):
        missed.append("the video lane's patterns not found in switch-model.sh")
        targets.add("video")
    return {"pins": pins, "texts": texts, "files": files, "missed": missed, "why": why, "targets": targets,
            "pins_lost": bool(lost) or unread}


def read_pins(tries: int = 3, pause: float = 0.5) -> dict:
    """What the clone's scripts pin, read for a scan (_read_once's shape). A checkout rewrites a script in an instant,
    and a script read gone, empty or cut short leaves a pin out; one read whole while another is not rewritten yet
    mixes two releases. Either way the checkpoint a pin names can read stray and so deletable (the reviews of v1.49.0).
    So a read is taken only when nothing is missed and a second read finds the same pins and parts; else it is made
    again, `tries` times in all, and what is still missed is said."""
    for attempt in range(tries):
        read = _read_once()
        if not read["missed"]:
            again = _read_once()
            if again["missed"]:
                # the second read missed a file or a pin: its own causes are the ones to say
                read = again
            elif again["texts"] != read["texts"]:
                # every script read whole twice, but not the same: a checkout between the two reads
                changed = sorted(f for f in set(read["texts"]) | set(again["texts"])
                                 if read["texts"].get(f) != again["texts"].get(f))
                moved = {v for v in set(read["pins"]) | set(again["pins"]) if read["pins"].get(v) != again["pins"].get(v)}
                read["missed"].append("the scripts changed while read (a checkout?): " + ", ".join(changed))
                for var in sorted(moved & set(rg.PIN_MODELS)):
                    read["why"].setdefault(rg.PIN_MODELS[var], []).append(f"{var} changed while read")
                read["targets"] |= {t for t, var in TARGET_PIN.items() if var in moved or TARGET_DRAFT_PIN.get(t) in moved}
                read["targets"] |= set(TARGET_FILES) if any(TARGET_FILES[t][0] in changed for t in TARGET_FILES) else set()
                if "switch-model.sh" in changed:
                    read["targets"].add("video")
                read["pins_lost"] = True
            else:
                return read
        if attempt < tries - 1:
            time.sleep(pause)
    return read


def target_unit(target: str) -> Path:
    """The file whose presence says a target's lane is installed: a switch to it needs it."""
    if target in ("image", "image-turbo"):
        return IMAGE_UNIT_PATH
    if target == "image-h3":
        return IMAGE_H3_UNIT_PATH
    if target == "video":
        return VIDEO_UNIT_PATH
    if target.startswith("kolibri"):
        return KOLIBRI_UNIT_PATH
    if target == "nemotron-super":
        return NEMOTRON_SUPER_UNIT_PATH
    if target.startswith("nemotron"):
        return NEMOTRON_UNIT_PATH
    if target in ("flash-local", "flash-local-dflash2"):
        return FLASH_LOCAL_UNIT_PATH
    if target == "ornith-122b":
        return ORNITH_122B_UNIT_PATH
    if target.startswith("flash-unsloth"):
        return FLASH_UNSLOTH_UNIT_PATH
    if target == "transcribe":
        return TRANSCRIBE_UNIT_PATH
    if target == "lfm25":
        return LFM25_UNIT_PATH
    if target == "lfm3":
        return LFM3_UNIT_PATH
    if target == "inkling":
        return INKLING_UNIT_PATH
    if target == "qwen4-35b":
        return QWEN4_35B_UNIT_PATH
    if target.startswith("flash"):
        return UNIT_PATHS["qwen38-flash.service"]
    return UNIT_PATHS["qwen38-sglang.service"]


# the line switch-model.sh prints once its checkpoint is in the cache (its fetched())
SWITCHING = "is in the cache; switching"


class Job:
    def __init__(self, action: str, argv: list[str] | None, timeout: float,
                 params: dict | None = None, fn=None, origin: str = "ui", idle: float | None = None):
        self.id = secrets.token_hex(8)
        self.action = action
        self.argv = argv
        self.fn = fn                     # python job (flush, abort, smoke, bundle)
        self.params = params or {}
        self.origin = origin             # ui | autoheal | autofit | zombie | boot (the GPU clock cap)
        self.timeout = timeout
        self.idle = idle                 # seconds with nothing of it moving after which it is ended; None: its timeout alone
        self.end = None                  # ends its process group, saying why, while it has one (run_job)
        self.committed = False           # a switch past its download: it rewrites the unit and moves the boot
        self.lines: list[str] = []
        self.status = "running"
        self.rc: int | None = None
        self.started = time.time()
        self.ended: float | None = None
        self.result: dict = {}

    @property
    def stoppable(self) -> bool:
        """What the page's Stop ends: a job that downloads, whose re-run resumes what came, until it changes the box."""
        return self.action in ("fetch", "prepare", "switch") and self.end is not None and not self.committed

    def append(self, line: str):
        if self.action == "switch" and line.endswith(SWITCHING):
            self.committed = True
        self.lines.append(line[:500])
        if len(self.lines) > 2000:  # bounded memory, always
            del self.lines[:500]

    def summary(self, tail: int = 0) -> dict:
        d = {"id": self.id, "action": self.action, "params": self.params, "origin": self.origin,
             "status": self.status, "rc": self.rc, "started": self.started, "ended": self.ended,
             "elapsed": round((self.ended or time.time()) - self.started, 1),
             "argv": self.argv, "result": self.result, "dry_run": DRY_RUN, "stoppable": self.stoppable}
        if tail:
            d["lines"] = self.lines[-tail:]
        return d


JOBS: dict[str, Job] = {}
JOBS_KEEP = 50                # bounded: the audit log is the long-term record
JOB_LOCK = threading.Lock()   # one mutating job at a time, ever
JOB_CURRENT: dict = {"id": None}
# JOBS changes from three threads (a start, a job's end, the 1 s sampler reading it), and
# iterating it while another thread inserted or pruned raised "dictionary changed size
# during iteration": 22 times in 1.3 s under a churn test (found in review, 2026-09-24).
JOBS_MUTEX = threading.Lock()


def job_snapshot() -> dict:
    """What every browser tab sees, whoever started the job: the running job with its
    log tail, and the last finished ones. A reload or a second tab never loses a job."""
    with JOBS_MUTEX:
        jobs = list(JOBS.values())
        cur = JOBS.get(JOB_CURRENT["id"]) if JOB_CURRENT["id"] else None
    if cur and cur.status != "running":
        cur = None
    hist = sorted((j for j in jobs if j.status != "running"),
                  key=lambda j: j.started, reverse=True)[:5]
    return {"node_id": "local", "current": cur.summary(tail=40) if cur else None,
            "recent": [j.summary() for j in hist], "locked": JOB_LOCK.locked()}


def _prune_jobs():
    with JOBS_MUTEX:
        if len(JOBS) <= JOBS_KEEP:
            return
        for j in sorted(JOBS.values(), key=lambda j: j.started)[:len(JOBS) - JOBS_KEEP]:
            if j.status != "running":
                JOBS.pop(j.id, None)


def audit(entry: dict):
    entry["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    append_journal(AUDIT_LOG, entry, AUDIT_BOUND)


def _end_group(proc, grace: float = 10.0) -> str:
    """SIGTERM to a job's whole process group, SIGKILL to what is left after `grace`, and
    what happened, for the job's log. A `docker run` passes the TERM on to its container,
    where it only acts if PID 1 handles it: switch-model.sh runs its download with --init
    for that reason (without it, measured on the box, the container outlived the TERM and
    a SIGKILL of its client). A process that runs as root (the unit verbs go through sudo)
    cannot be signalled by the cockpit's user, and is said so."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return "the job had already ended"
    except PermissionError:
        return "it runs as root, which the cockpit cannot signal: it goes on without the cockpit"
    deadline = time.time() + grace
    while time.time() < deadline:
        proc.poll()                       # reap the leader, so an empty group reads empty
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return "stopped (SIGTERM)"
        except PermissionError:
            return "stopped the rest; a process left in it runs as root and goes on"
        time.sleep(0.2)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    return f"killed (SIGKILL after {grace:.0f} s)"


def session_activity(sid: int):
    """What the processes of a job's session have done so far, to tell a job that moves from one that is stuck: their CPU
    time and the bytes they read and wrote. Its lines would not say it: a docker pull prints none for as long as a layer
    takes, while its client reads the daemon's progress. None when no process can be read, which is not known, not idle."""
    seen = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/stat") as f:
                st = f.read().rpartition(")")[2].split()
            if int(st[3]) != sid:
                continue
            cpu, io = st[11:15], ""
            try:
                with open(f"/proc/{pid}/io") as f:
                    io = f.read()
            except OSError:
                pass                      # a root process (sudo): its CPU time alone is readable
            seen[pid] = (cpu, io)
        except (OSError, ValueError, IndexError):
            continue
    return seen or None


def stop_job(job_id: str) -> tuple[int, dict]:
    """The page's Stop on the running job: its process group is ended (run_job's way past a deadline), by a thread, as it
    may take the group's 10 s to go."""
    job = JOBS.get(job_id)
    if job is None:
        return 404, {"error": "no such job"}
    end = job.end
    if job.status != "running" or end is None:
        return 409, {"error": "this job has ended"}
    if not job.stoppable:
        return 409, {"error": "its download is done and it rewrites the lane's unit now: it goes to its end" if job.committed
                     else "this action is not one that can be stopped"}
    audit({"kind": "job_stop", "action": job.action, "id": job.id})
    threading.Thread(target=end, args=("stopped from the cockpit", {"ok": False, "stopped": True}), daemon=True).start()
    return 202, {"ok": True}


def run_job(job: Job):
    status = "failed"
    recovery = None                       # (unit, its run) of a recovery restart this job marks (decision 1049)
    try:
        if DRY_RUN:
            job.append(f"[dry run] would run: {' '.join(job.argv) if job.argv else job.action}")
            time.sleep(2.0)
            job.rc = 0
            status = "done"
            job.result = {"ok": True, "dry_run": True}
        elif job.fn is not None:
            ok, lines, result = job.fn(job)
            for ln in lines:
                job.append(ln)
            job.result = result
            # a python job that ran a command of its own (its job.argv, the GPU clock cap's) has that command's exit
            # code, None when it did not run to an end, 1 when it ended 0 and the job failed after it (job_gpu_clock);
            # the others 0 or 1. The feed said "exit code 1" of an nvidia-smi that ended 3, or never ended (review of
            # v1.47.0, 2026-11-11)
            job.rc = result.get("rc") if job.argv else (0 if ok else 1)
            status = "done" if ok else "failed"
        else:
            # Its own process group, and a deadline that does not wait for output. The
            # deadline was checked only when a line arrived, so a silent job never timed
            # out and held JOB_LOCK; and it killed only the child, so a switch's `docker
            # run` went on downloading into the cache under a job that said "failed" and
            # a lock another switch could take (found in review, 2026-09-24).
            if job.action == "unit" and job.params.get("verb") == "restart" and job.origin in ("autoheal", "zombie"):
                # decision 1049: marked here, by the job that holds JOB_LOCK (the one writer), just before its systemctl,
                # and removed when that fails. Marked where the action was asked, a duplicate refused busy erased the
                # running restart's mark, a refused sudo left it, and two threads wrote the file at once (the 6th review
                # of v1.43.0, 2026-11-04). A dry run never gets here
                unit = job.params["unit"]
                # its run, read now, else as the lifecycle tick read it: systemd slow to answer left the restart
                # unmarked, and said nothing (the 7th review of v1.43.0, 2026-11-04)
                recovery = (unit, unit_invocation(unit) or LAST_RUN.get(unit, ""))
                if recovery[1]:
                    mark_recovery(recovery[0], recovery[1], job.origin)
                else:
                    recovery = None
                    add_event(job.origin, f"{unit}: its restart could not be marked for the proxy (systemd said no run): "
                                          "on a pair, a request that wedged it may go to the other box")
            proc = subprocess.Popen(job.argv, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    cwd=str(REPO_DIR), start_new_session=True)
            assert proc.stdout is not None
            expired, over = threading.Event(), threading.Event()

            def expire(why, result=None):
                proc.poll()               # a leader that just ended is not a timeout
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    return
                except PermissionError:
                    pass
                expired.set()
                if result is not None:      # said of a job that is ended, not of one that ended by itself meanwhile
                    job.result = result
                job.append(f"[cockpit] {why}: stopping its process group")
                job.append(f"[cockpit] {_end_group(proc)}")

            def watch():
                deadline = time.monotonic() + job.timeout
                seen, moved = None, time.monotonic()
                while not over.wait(max(0.0, min(deadline - time.monotonic(), job.idle / 20 if job.idle else job.timeout))):
                    now = time.monotonic()
                    if now >= deadline:
                        return expire(f"job timeout after {job.timeout:.0f} s")
                    does = session_activity(proc.pid) if job.idle else None
                    if does is None or does != seen:
                        seen, moved = does, now
                    elif now - moved >= job.idle:
                        return expire(f"nothing of it has moved for {job.idle:.0f} s (no processor time, no byte read or written)")
            job.end = expire
            threading.Thread(target=watch, daemon=True).start()
            try:
                for line in proc.stdout:
                    job.append(line.rstrip())
            finally:
                job.end = None
                over.set()
                proc.stdout.close()
            job.rc = proc.wait(timeout=30)
            status = "done" if job.rc == 0 and not expired.is_set() else "failed"
            if recovery and status != "done" and not restart_due(*recovery):
                forget_recovery(*recovery)
    except Exception as e:  # noqa: BLE001
        status = "failed"
        job.append(f"[cockpit] {type(e).__name__}: {e}")
        if recovery and not restart_due(*recovery):
            forget_recovery(*recovery)
    finally:
        job.ended = time.time()
        audit({"kind": "job_end", "action": job.action, "rc": job.rc,
               "status": status, "id": job.id, "dry_run": DRY_RUN})
        add_event("job", f"{job_phrase(job.action, job.params)}: {status}"
                  + (f" (exit code {job.rc})" if job.argv and job.rc else "")
                  + (" [dry run]" if DRY_RUN else ""))
        _prune_jobs()
        JOB_LOCK.release()
        # Seen ended once its lock is free: seen ended before (its audit and its event in
        # between), a client that chained the next job at once was told busy, 138 times in 300
        # (found in review, 2026-10-15).
        job.status = status
        # What the next Load and Library read, again now rather than at the next 30 s tier: a
        # Load right after a preparation prepared again, and Library showed the cache as it was
        # (found in review, 2026-10-15). After the lock: read while it was held (a quarter of a
        # second), the page that saw the job end started its next step on a lock still taken,
        # and was told busy (found in review of that fix, the same day).
        if job.action in ("prepare", "switch", "fetch", "delete_strays", "delete_repo", "delete_image", "delete_runtime",
                          "apply_pending"):
            with REGISTRY_LOCK:      # a scan running now would write its own date over it
                REGISTRY_CACHE["ts"] = 0.0
            with STORAGE_LOCK:
                STORAGE_CACHE["ts"] = 0.0
            for name, fn in (("lanes_ready", collect_lanes_ready), ("lanes_startable", collect_lanes_startable),
                             ("pending", collect_pending), ("pending_targets", collect_pending_targets)):
                snap = fn()
                with STATE_LOCK:
                    STATE[name] = {"data": snap, "ts": time.time()}
        if job.action in ("unit", "switch", "apply_pending"):
            refresh_owed()
        with EVENT:
            EVENT.notify_all()


# ── python jobs (they used to run inline in the HTTP handler, unlocked) ──────
def served_model_name() -> str:
    """The name the served engine answers to (never a hardcoded lane)."""
    with STATE_LOCK:
        info = ((STATE.get("engine_info") or {}).get("data") or {}).get("info") or {}
    name = info.get("served_model_name")
    if name:
        return name
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
    if states.get("qwen38-flash.service") not in (None, "stopped", "failed"):
        return "qwen3.8-flash-next"
    if states.get(KOLIBRI_UNIT) not in (None, "stopped", "failed"):
        return "kolibri-1"
    for unit, (_, _, served, _) in TABLE_LANES.items():
        if states.get(unit) not in (None, "stopped", "failed"):
            return served
    if states.get(LFM25_UNIT) not in (None, "stopped", "failed"):
        return "lfm2.5-24b-a2b"
    if states.get(INKLING_UNIT) not in (None, "stopped", "failed"):
        return "inkling-2-mini"
    if states.get(QWEN4_35B_UNIT) not in (None, "stopped", "failed"):
        return "qwen4-35b-a3b"
    return "qwen3.8-27b"


# ---- System One (local Jev): the Decide view exercises POST /v1/systemone ----------
# The cockpit talks to the proxy, never to the browser's own origin: the serving key
# stays on this machine and no page ever holds it. Everything here is one call to
# PROXY_BASE, with the same key job_smoke() uses.
SYSTEMONE_CACHE = {"data": None, "ts": 0.0}
SYSTEMONE_LOCK = threading.Lock()
SYSTEMONE_MAX_STATE = 48_000        # characters, the same in every script: decide.js refuses past it too
# the route's body: a character takes up to 6 bytes of JSON, and the questions beside the state. The 64 KiB of every
# other route were 22,000 Chinese characters (found in an audit, 2026-11-30)
SYSTEMONE_MAX_POST = 6 * SYSTEMONE_MAX_STATE + 65536
# the availability probe: no state, so the proxy refuses it at the schema and no model runs
SYSTEMONE_PROBE_BODY = json.dumps({"model": "jev-latest", "questions": {}}).encode()


def systemone_available(max_age: float = 60.0) -> dict:
    """Does the proxy in front of this box answer /v1/systemone, and which lane does it
    answer for? Asked with a request that cannot reach the model: no `state`, which a
    proxy that serves the route refuses at the schema with 422, and a proxy that does not
    relays to the engine, where the path does not exist. So the probe costs no inference
    either way, and the answer is cached for a minute.

    The proxy refuses that probe at the schema with or without an engine behind it, and
    served_model_name() falls back to the 27B's name when no engine gives one: with nothing
    serving, or the image lane up, the tab read "serving qwen3.8-27b", and a minute of
    cache carried an answer across a switch (found in review, 2026-09-24). Only a text lane
    that is ready answers System One, and a cached answer lasts as long as its lane."""
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
    text = next(((u, states[u]) for u in lc.TEXT_UNITS if states.get(u) in lc.BUSY_STATES), None)
    # the lanes that answer it on this box: a 64 GB box holds no flash lane, and the reason named it
    # there over a button that loads the 27B (found in review, 2026-10-24)
    who, one = (("the 27B", "it") if box_info().get("cls") == "64"
                else ("the 27B or the flash lane", "one of them"))
    if text is None and states.get(KOLIBRI_UNIT) in lc.BUSY_STATES:
        # the proxy refuses it there (v6.37): its labels are measured on the Qwen tokenizer
        return {"available": False, "lane": "", "status": None,
                "reason": f"the Kolibri-1 lane is serving: System One is answered by {who} "
                          f"(its options are measured on the Qwen tokenizer), so load {one}"}
    if text is None and states.get(FLASH_LOCAL_UNIT) in lc.BUSY_STATES:
        # the proxy refuses it on every vLLM lane (v6.43), this Qwen one included
        return {"available": False, "lane": "", "status": None,
                "reason": f"the Qwen3.8 Flash-Next FP4-Local lane is serving: System One is answered by {who}, "
                          f"on SGLang, so load {one}"}
    if text is None and states.get(ORNITH_UNIT) in lc.BUSY_STATES:
        # the same refusal (v6.43), before the family's rule below gives it the Nemotron lanes' reason
        return {"available": False, "lane": "", "status": None,
                "reason": f"the Ornith 1.5 122B lane is serving: System One is answered by {who}, "
                          f"on SGLang, so load {one}"}
    if text is None and states.get(FLASH_UNSLOTH_UNIT) in lc.BUSY_STATES:
        # the proxy refuses it on llama.cpp (v6.55), as on vLLM
        return {"available": False, "lane": "", "status": None,
                "reason": f"the Qwen3.8 Flash-Next Unsloth GGUF lane is serving: System One is answered by {who}, "
                          f"on SGLang, so load {one}"}
    if text and text[0] == LFM25_UNIT:
        # the proxy refuses it there (v6.60): its template begins every answer with its reasoning, so the token System
        # One reads is never an option's label. An SGLang text lane, and the proxy's schema refuses the probe below
        # before it reads the lane: the probe would have said it serves.
        return {"available": False, "lane": "", "status": None,
                "reason": f"the Liquid AI LFM2.5 24B-A2B lane is serving: System One is answered by {who} "
                          f"(its chat template begins every answer with its reasoning), so load {one}"}
    if text and text[0] == INKLING_UNIT:
        # the proxy refuses it there (v6.62): its card says its lowest reasoning effort does not turn the reasoning
        # off, so the token System One reads is its thought's, never an option's label. An SGLang text lane, refused
        # here before the probe below, as the LFM2.5 lane is.
        return {"available": False, "lane": "", "status": None,
                "reason": f"the Inkling 2 Mini lane is serving: System One is answered by {who} "
                          f"(it reasons before every answer, at any effort), so load {one}"}
    b12x = next((u for u in TABLE_LANES if states.get(u) in lc.BUSY_STATES), None)
    if text is None and b12x:
        # the proxy refuses it on every vLLM lane (v6.43), the Liquid AI LFM3 lane's included
        return {"available": False, "lane": "", "status": None,
                "reason": f"{TABLE_LANE_NAME[b12x]} is serving: System One is answered by {who} "
                          f"(its options are measured on the Qwen tokenizer), so load {one}"}
    key = (text, served_model_name() if text else "")
    with SYSTEMONE_LOCK:
        if (SYSTEMONE_CACHE["data"] and SYSTEMONE_CACHE.get("key") == key
                and time.time() - SYSTEMONE_CACHE["ts"] < max_age):
            return SYSTEMONE_CACHE["data"]
        if not text or text[1] != "ready":
            lane = "flash" if text and "flash" in text[0] else "27B"
            out = {"available": False, "lane": "", "status": None,
                   "reason": (f"the {lane} lane is {text[1]}: System One answers once it is ready" if text
                              else f"no text lane is serving: System One is answered by {who}, "
                                   f"so start {one} (the image lane cannot answer it)")}
            SYSTEMONE_CACHE.update(data=out, ts=time.time(), key=key)
            return out
        out = {"available": False, "lane": key[1], "reason": "", "status": None}
        try:
            req = urllib.request.Request(PROXY_BASE + "/v1/systemone", SYSTEMONE_PROBE_BODY,
                                         {"Content-Type": "application/json",
                                          "Authorization": f"Bearer {proxy_bearer()}"})
            urllib.request.urlopen(req, timeout=20, **PROXY_TLS).read()
            out.update(available=True, status=200)      # answered a stateless call: it serves
        except NoClientKey as e:
            out["reason"] = str(e)
        except urllib.error.HTTPError as e:
            out["status"] = e.code
            if e.code in (400, 422):
                out["available"] = True
            elif e.code == 404:
                out["reason"] = ("the proxy in front of this box does not serve /v1/systemone. "
                                 "It arrives with keepalive-proxy v6.19; run ./install.sh to "
                                 "deploy the version in the checkout.")
            else:
                out["reason"] = f"the proxy answered HTTP {e.code} to the probe"
        except Exception as e:                          # noqa: BLE001 (isolated probe)
            out["reason"] = f"the proxy at {PROXY_BASE} did not answer ({type(e).__name__})"
        SYSTEMONE_CACHE.update(data=out, ts=time.time(), key=key)
        return out


def systemone_call(payload: dict) -> tuple[int, dict]:
    """One typed decision, forwarded. The browser chooses the state and the questions and
    nothing else: the path, the key and the timeout are this process's."""
    state = payload.get("state")
    questions = payload.get("questions")
    if not isinstance(state, str) or not state.strip():
        return 400, {"error": "a state is required"}
    if len(state) > SYSTEMONE_MAX_STATE:
        return 400, {"error": f"the cockpit forwards at most {SYSTEMONE_MAX_STATE} characters of "
                              f"state; send a larger one straight to the proxy"}
    if not isinstance(questions, dict) or not questions:
        return 400, {"error": "at least one question is required"}
    body = json.dumps({"state": state, "questions": questions,
                       "model": str(payload.get("model") or "jev-latest")}).encode()
    try:
        key = proxy_bearer()
    except NoClientKey as e:
        return 502, {"error": str(e)}
    req = urllib.request.Request(PROXY_BASE + "/v1/systemone", body,
                                 {"Content-Type": "application/json",
                                  "Authorization": f"Bearer {key}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600, **PROXY_TLS) as r:
            out = json.loads(r.read().decode())
            # The two headers the contract has no room for are the interesting part of a
            # readout, so the tab gets them rather than only the answer.
            return 200, {"answer": out, "seconds": round(time.time() - t0, 3),
                         "headers": {k.lower(): v for k, v in r.headers.items()
                                     if k.lower().startswith("x-systemone")}}
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            detail = json.loads(raw.decode())
        except Exception:                               # noqa: BLE001
            detail = {"detail": raw[:400].decode("utf-8", "replace")}
        # The proxy refusing the cockpit's key is not the browser's session ending, and the
        # page reads a 401 as that: it sent a signed-in user to the login (found in review,
        # 2026-09-24). A refusal of the key reaches the page as the gateway error it is.
        code = 502 if e.code in (401, 403) else e.code
        return code, {"refused": detail, "upstream_status": e.code, "seconds": round(time.time() - t0, 3)}
    except Exception as e:                              # noqa: BLE001 (isolated route)
        return 502, {"error": f"{type(e).__name__}: {str(e)[:200]}",
                     "seconds": round(time.time() - t0, 3)}


# ── the image lanes ─────────────────────────────────────────────────────────────
# Qwen-Image 2.1, served by SGLang Diffusion in its own venv on its own port, installed
# by ./install.sh --with-image. The browser never holds the serving key and never talks
# to the lane: it sends a description of the call and this process makes it.
IMAGE_UNIT = "qwen38-image.service"
IMAGE_UNIT_PATH = SYSTEMD_DIR / IMAGE_UNIT
# MiniMax-H3-Image, the second image lane (./install.sh --with-image-h3): the same server at
# another commit, in a venv and on a port of its own. One Image view and one set of routes
# address the image lane that serves (image_unit): the two never serve at once (Conflicts=),
# and each call takes the rules of the lane it goes to (IMAGE_RULES).
IMAGE_H3_UNIT = "qwen38-image-h3.service"
IMAGE_H3_UNIT_PATH = SYSTEMD_DIR / IMAGE_H3_UNIT
IMAGE_UNITS = (IMAGE_UNIT, IMAGE_H3_UNIT)


def image_unit_path(unit: str) -> Path:
    """The unit file of an image lane, read from the module's names when asked (a test points them elsewhere)."""
    return IMAGE_H3_UNIT_PATH if unit == IMAGE_H3_UNIT else IMAGE_UNIT_PATH
# The lane's second checkpoint (install-image.sh IMAGE_TURBO_PIN): eight steps fixed by
# the sigma grid in its model_index.json, whatever num_inference_steps a request sends.
IMAGE_TURBO_MODEL = "Qwen/Qwen-Image-2.1-Turbo"
# Ten references at the size the browser caps them to, base64 and JSON-escaped, plus the
# fields. Everything else on this server stays at the 64 KiB cap. Ten for both image lanes:
# MiniMax-H3-Image takes up to 16 on its own port, and this cap is sized for ten.
IMAGE_MAX_POST = 40 * 1024 * 1024
IMAGE_MAX_REFS = 10
IMAGE_TIMEOUT = 1800.0          # 2048x2048 at 60 steps is minutes, and it is a valid ask
# This lane serves ONE request at a time, and that is not a preference. The diffusion
# scheduler has no admission cap (batching_max_size is about batching, and it is already
# 1), so overlapping requests each get their own working set: measured on the reference
# box, one generation holds 31.2 GB and two at once held 90.5 GB of its 121.6, after
# which the engine stopped answering entirely and had to be restarted. Two tabs, or a tab
# and a script, are enough to do that. The refusal below is instant and says why, which
# beats a queued request holding one of the browser's six connections to this origin.
IMAGE_LOCK = threading.Lock()
# The images of one call go through the pipeline as one batch: ten 2048x2048 images took
# 42 s per denoising step on 2026-09-23 where one takes 4.6, and the memory a batch needs
# grows with it. On this box's unified memory running out hangs the machine rather than
# failing the request, so a call may not ask for more pixels, all its images together,
# than the largest call measured here: one 2752x1536 image, 45.5 GiB at its peak (on the
# v0.5.21 runtime and both checkpoints, 2026-10-10; 44.8 GB on the commit before it).
IMAGE_MAX_PIXELS = 2752 * 1536
# MiniMax-H3-Image makes one image per call, by the same rule the largest measured on this box:
# 6272 x 2688 (16.9 megapixels) in 82.3 s, the engine at 92.3 GB at its peak over the study that
# measured it (2026-11-11), 4736 x 3552 in 81.1 s. A size under 2048 x 2048 is made on a canvas
# of that area and resized (its pipeline's min_generation_area), so it costs what 2048 x 2048 does.
IMAGE_H3_MAX_PIXELS = 6272 * 2688
# How often a call this process gave up on is looked for in the lane's journal (M5 below).
IMAGE_END_POLL_S = 5.0
IMAGE_END_MARKS = ("Pixel data generated", "Error executing request", "Failed to generate")


IMAGE_UNIT_CACHE: dict = {}


def _image_unit_text(path: Path | None = None) -> str:
    """A unit's text (the Qwen-Image 2.1 lane's by default), read once per mtime: a lifecycle
    tick, a status call and the tab's poll each ask for the port, the bind and the model,
    several times a second between them. Empty when the unit is absent or unreadable."""
    path = path or IMAGE_UNIT_PATH
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return ""
    hit = IMAGE_UNIT_CACHE.get(str(path))
    if hit and hit[0] == key:
        return hit[1]
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""
    IMAGE_UNIT_CACHE[str(path)] = (key, text)
    return text


def hf_repo_of(model: str) -> str:
    """A repository's name for what a unit's --model-path says: the name itself, or the repository of a Hugging Face
    cache snapshot's path (.../models--ORG--NAME/snapshots/<rev>), as the MiniMax-H3-Image lane names its checkpoint
    since v1.50.0 (install-image-h3.sh says why)."""
    m = re.search(r"/models--([^/]+?)--([^/]+)/snapshots/[0-9a-f]{40}/?$", model or "")
    return f"{m.group(1)}/{m.group(2)}" if m else model


def _image_unit_flag(flag: str, fallback: str, path: Path | None = None) -> str:
    """What the installed unit passes, not what this file assumes. The installer accepts
    IMAGE_BIND, so a lane bound elsewhere must not be probed on a loopback port that
    nothing is listening on: the tab would read "loading weights" forever on a lane that
    is serving fine."""
    for line in _image_unit_text(path).splitlines():
        if flag in line:
            return line.split(flag, 1)[1].split()[0]
    return fallback


def image_port() -> int:
    try:
        return int(_image_unit_flag("--port", "30020"))
    except ValueError:
        return 30020


def image_h3_port() -> int:
    """The MiniMax-H3-Image lane's port, as its unit says it (install-image-h3.sh, IMAGE_H3_PORT)."""
    try:
        return int(_image_unit_flag("--port", "30026", IMAGE_H3_UNIT_PATH))
    except ValueError:
        return 30026


def image_unit() -> str:
    """The image lane the Image view and its calls address: the one up or on its way up (one
    coming up before one stopping, in a switch from one to the other), else the one installed,
    Qwen-Image 2.1 first, the lane a plain install gives; Qwen-Image 2.1 when neither is. The
    page reads the same rule from the same lifecycle (image.js, imgUnit)."""
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
    busy = [u for u in IMAGE_UNITS if states.get(u) in lc.BUSY_STATES]
    if busy:
        return min(busy, key=lambda u: states[u] == "stopping")
    # a lane that failed (its crash, or systemd restarting it) is the one the view says, not the other installed one:
    # its failure would hide behind the other lane's controls (review of v1.50)
    failed = [u for u in IMAGE_UNITS if states.get(u) == "failed"]
    if failed:
        return failed[0]
    return next((u for u in IMAGE_UNITS if image_unit_path(u).exists()), IMAGE_UNIT)


def image_base(unit: str | None = None) -> str:
    unit = unit or image_unit()
    if unit == IMAGE_H3_UNIT:
        host = _image_unit_flag("--host", "127.0.0.1", IMAGE_H3_UNIT_PATH)
        return os.environ.get("COCKPIT_IMAGE_H3", f"http://{host}:{image_h3_port()}")
    host = _image_unit_flag("--host", "127.0.0.1")
    return os.environ.get("COCKPIT_IMAGE", f"http://{host}:{image_port()}")


# What the image engine says it serves, from its own /model_info: ./switch-model.sh run from
# a terminal rewrites the unit under a serving engine, which goes on serving the checkpoint
# it loaded, and the page then sent a Turbo's request to the base and offered no restart
# (found in review, 2026-10-10). Read once per life of the unit (systemd's
# ActiveEnterTimestampMonotonic), retried every 10 s until it answers.
IMAGE_SERVED = {"life": None, "model": None, "asked": 0.0}


def image_served_model(life: str):
    """The --model-path this life of the image engine was started with, or None until it says."""
    if IMAGE_SERVED["life"] != life:
        IMAGE_SERVED.update(life=life, model=None, asked=0.0)
    if IMAGE_SERVED["model"] or time.monotonic() - IMAGE_SERVED["asked"] < 10:
        return IMAGE_SERVED["model"]
    IMAGE_SERVED["asked"] = time.monotonic()
    try:
        with urllib.request.urlopen(urllib.request.Request(image_base(IMAGE_UNIT) + "/model_info"), timeout=1) as r:
            model = json.loads(r.read(65536) or b"{}").get("model_path")
    except Exception:  # noqa: BLE001 (an engine still loading answers nothing useful)
        return None
    if isinstance(model, str) and model:
        IMAGE_SERVED["model"] = model
    return IMAGE_SERVED["model"]


IMAGE_JOURNAL_LINES = 300


def _image_journal(invocation: str) -> list:
    """This run's log, and only this run's: the lines of the unit's current systemd
    invocation. This is the only place the engine says which component it is loading, or
    which stage a request is at.

    Not "the unit's journal since the last Starting server line": a new process takes
    about 8 s to print that line, and until it does the last one in the journal is the
    previous run's, which had reached "fired up". Measured on the reference box: a lane
    started at 21:33:18 read "warming up, ready" until 21:33:26."""
    if not invocation:
        return []
    raw = run(["journalctl", f"_SYSTEMD_INVOCATION_ID={invocation}",
               "-n", str(IMAGE_JOURNAL_LINES), "--no-pager", "-o", "cat"], timeout=8.0)
    return raw.splitlines()


def image_progress(serving: bool = True, unit: str | None = None) -> dict:
    """Which stage a request in flight is at, in the engine's own words. The boot is the
    lifecycle's business (lc.parse_image_boot_log), not this function's: two parsers of one
    journal is how two parts of a page end up disagreeing. Returns {} when nothing runs.
    MiniMax-H3-Image logs its stages under names of its own that end the same way
    ("[MiniMaxH3DenoisingStage] started"), read here alike."""
    if not serving:
        return {}
    lines = _image_journal(IMAGE_INVOCATION.get(unit or IMAGE_UNIT, ""))
    if not lines:
        return {}
    # Serving: a request is in flight until the line that ends one. The three stages are
    # named because "generating" for 40 s tells nobody anything, and the encode and the
    # VAE decode either side of the denoise are where a slow request is actually stuck.
    stage, running = "", False
    for ln in lines:
        if "Sampling params:" in ln:
            stage, running = "encoding the prompt", True
        elif "EncodingStage] started" in ln:
            stage = "encoding the prompt"
        elif "DenoisingStage] started" in ln:
            stage = "denoising"
        elif "DecodingStage] started" in ln:
            stage = "decoding the image through the VAE"
        elif "Pixel data generated" in ln or "Error executing request" in ln \
                or "Failed to generate" in ln:
            running = False
    if not running:
        return {}
    # No live per-step number exists to report. tqdm writes its progress with carriage
    # returns and journald only breaks on a newline, so the whole 0/40..40/40 sequence
    # lands in one line AFTER the request is over; /metrics is not served and /stats is
    # empty. The engine's stage name is live and exact, and that is what travels. The
    # page draws the bar inside a stage from its own clock, and says it is an estimate.
    return {"kind": "stage", "stage": stage or "working", "label": stage or "working"}


def image_engine_state(unit: str, *, active: str, sub: str, prev_state: str | None,
                       enter_key: str, invocation: str = "") -> tuple:
    """(state, boot, running) for the image lane, from its own facts: the unit, its own
    /health, and its journal while it boots. None of the text lanes' belts apply to it
    (pool guard, generation canary, autoheal): they all talk to ENGINE_BASE.

    Once the lane has served in THIS activation it does not go back to booting on a
    slow probe. Its boot lines leave the journal tail within minutes (the cockpit's own
    /health probe writes a line every 2 s, so 300 lines are ten minutes), and a tail
    without "Starting server" parsed as stage None, which derives "starting": one probe
    over its 3 s timeout during a 190 s 2048px generation read a serving lane as booting,
    blocked Switch and greyed Generate. So, like the text lanes: one miss keeps it ready,
    three in a row make it degraded. The activation is keyed on its enter timestamp, so a
    restart inside one 2 s tick is a new life at once, not three ticks of stale "ready"."""
    running = active in ("active", "activating")
    healthy = running and image_healthy(unit)
    IMAGE_INVOCATION[unit] = invocation
    UNHEALTHY_TICKS[unit] = 0 if healthy else UNHEALTHY_TICKS.get(unit, 0) + 1
    served_here = IMAGE_READY_ENTER.get(unit) == enter_key and enter_key != "0"
    boot = {"stage": None, "fired_up": False, "done": []}
    if running and not healthy:
        if served_here:
            boot = {"stage": "warming-up", "fired_up": True, "done": list(lc.IMAGE_STAGES)}
            healthy = UNHEALTHY_TICKS[unit] < 3
        else:
            parse = lc.parse_image_h3_boot_log if unit == IMAGE_H3_UNIT else lc.parse_image_boot_log
            boot = boot_kept(unit, enter_key, _image_journal(invocation), parse)
    st = lc.derive_state(unit_active=active, unit_sub=sub, container_running=running,
                         healthy=healthy, boot=boot)
    if st["state"] == "degraded" and prev_state not in ("ready", "degraded"):
        st["state"] = "warming-up"
    if st["state"] == "ready":
        IMAGE_READY_ENTER[unit] = enter_key
    return st, boot, running


def image_healthy(unit: str | None = None) -> bool:
    """An image lane's own /health, on its own port. A 503 is its answer while it
    loads, a connection refused its answer while it starts; only a 200 is ready."""
    try:
        urllib.request.urlopen(urllib.request.Request(image_base(unit) + "/health"),
                               timeout=3).read()
        return True
    except Exception:                                   # noqa: BLE001 (any non-200 is "not yet")
        return False


def image_status() -> dict:
    """What the Image tab needs that the lifecycle does not already carry: where the lane
    listens, which model its unit serves, and which stage a request in flight is at.

    Whether it is up comes FROM the lifecycle, which probes the lane's /health every two
    seconds anyway. This used to probe it again on every call, plus three systemctl runs
    and a boot-log journalctl that ran even with the lane stopped, and the tab calls it
    every 1.5 s through a generation. The lifecycle and the tab also read two different
    probes, so they could disagree for a tick about whether the lane was up. It says which
    image lane the view addresses (unit) and every image lane installed (units)."""
    unit = image_unit()
    path, h3 = image_unit_path(unit), unit == IMAGE_H3_UNIT
    out = {"unit": unit, "units": [u for u in IMAGE_UNITS if image_unit_path(u).exists()],
           "installed": path.exists(), "port": image_h3_port() if h3 else image_port(),
           "host": _image_unit_flag("--host", "127.0.0.1", path),
           "model": hf_repo_of(_image_unit_flag("--model-path", "MiniMaxAI/MiniMax-H3-Image" if h3 else "Qwen/Qwen-Image-2.1", path)),
           "state": "not installed", "available": False, "llm_lane": "", "progress": {}}
    if not out["installed"]:
        return out
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
    # before the lifecycle's first tick (a cockpit that just started) nothing is known yet,
    # and saying so beats guessing "stopped" at a lane that may be serving
    out["state"] = states.get(unit) or "unknown"
    out["available"] = out["state"] in ("ready", "degraded")
    out["llm_lane"] = next((u for u in lc.TEXT_UNITS + OTHER_TEXT_UNITS if states.get(u) in lc.BUSY_STATES), "")
    if out["available"]:
        out["progress"] = image_progress(serving=True, unit=unit)
    return out


def _image_decoded_refs(payload: dict) -> tuple[list, str]:
    """The data: URLs the browser sent, as bytes. Anything else is refused by shape."""
    refs = payload.get("images") or []
    if not isinstance(refs, list):
        return [], "images must be a list of data URLs"
    if not refs:
        return [], "editing needs at least one reference image"
    if len(refs) > IMAGE_MAX_REFS:
        return [], f"at most {IMAGE_MAX_REFS} reference images in a call"
    out = []
    for i, ref in enumerate(refs, 1):
        if not isinstance(ref, str) or not ref.startswith("data:image/"):
            return [], f"reference {i} is not an image data URL"
        head, _, b64 = ref.partition(",")
        if ";base64" not in head or not b64:
            return [], f"reference {i} is not base64"
        try:
            raw = base64.b64decode(b64, validate=True)
        except Exception:                               # noqa: BLE001
            return [], f"reference {i} is not valid base64"
        if not raw:
            return [], f"reference {i} is empty"
        out.append(raw)
    return out, ""


# Only what this model accepts, and nothing that lets a browser reach past the lane:
# a page cannot ask for an upscaler path, a LoRA, a perf dump target or a diffusers
# kwargs blob just because the protocol has a field for it.
IMAGE_ALLOWED = {"prompt", "width", "height", "num_inference_steps", "n", "output_format",
                 "response_format", "generator_device", "seed",
                 "true_cfg_scale", "guidance_scale", "negative_prompt",
                 "size", "max_sequence_length"}
# background and flow_shift are not among them: the lane takes both and neither changes a picture, for this model, at
# the commit it is pinned at (e00930c5). background picks the file's extension when no output_format says it, and the
# page always says it; nothing reads flow_shift, its shift being computed from the size (found 2026-11-30).
# The editing endpoint has no form field for this one, so it drops it unread (image_api.py's edits()): left out of an edit.
IMAGE_EDIT_UNREAD = ("max_sequence_length",)
# MiniMax-H3-Image's, by its sampling parameters at the lane's commit (configs/sample/minimax_h3_image.py):
# no background (its VAE decodes RGB, no alpha), no flow shift and no sequence length; the steps
# (6 or none), the guidance (1 or none) and a negative prompt (none) go to the engine, which refuses
# any other value with its own words. One image per call (n, refused here above 1).
IMAGE_H3_ALLOWED = {"prompt", "width", "height", "num_inference_steps", "n", "output_format",
                    "response_format", "generator_device", "seed", "true_cfg_scale", "guidance_scale",
                    "negative_prompt", "size"}
# Each image lane's own rules for a call: what it reads, the most pixels one call may ask for,
# its name in a message and the target that loads it.
IMAGE_RULES = {IMAGE_UNIT: {"allowed": IMAGE_ALLOWED, "max_pixels": IMAGE_MAX_PIXELS, "max_n": 10,
                            "largest": "one 2752x1536 image, 45.5 GiB at its peak", "title": "Qwen-Image 2.1",
                            "target": "image"},
               IMAGE_H3_UNIT: {"allowed": IMAGE_H3_ALLOWED, "max_pixels": IMAGE_H3_MAX_PIXELS, "max_n": 1,
                               "largest": "one 6272x2688 image, 92.3 GB at the engine's peak",
                               "title": "MiniMax-H3-Image", "target": "image-h3"}}


def _roll_seed(fields: dict) -> None:
    """An empty seed is a random one, as the Image and Video views say it is. No lane makes it so: a call that names
    none takes the engine's own constant, 42 on Qwen-Image 2.1 and MiniMax-H3 (SamplingParams.seed), 0 on
    MiniMax-H3-Image, and every attempt at a prompt was the same picture (issue #77, 2026-11-27). Rolled here, in the
    Video view's dice's range, and said in the answer so that a picture worth keeping can be made again. Several
    images of one call take it, plus one each (the lane's input_validation.py, _generate_seeds)."""
    if fields.get("seed") in (None, ""):
        fields["seed"] = secrets.randbelow(2 ** 31 - 1)


LIFE_UNKNOWN = (None, None)


def _run_over(life: tuple, life0: tuple) -> bool:
    """Did the run of the lane this request went to end? Silence is NOT an answer
    (found in the branch's concurrency review, 2026-09-28): run() swallows a systemd
    that takes more than five seconds, and comparing tuples directly read that mute
    ("", "") as the lane being gone, answered "the lane was stopped" while it was
    generating, and gave the lock back beside a live job. A "deactivating" carrying
    the run's own InvocationID does answer here, and answers "stop": this runtime
    cancels its jobs as it stops (measured: seven stops in ten days, each done in
    under a second, the runtime's shutdown cancels the generation tasks)."""
    if life == life0 or life == LIFE_UNKNOWN:
        return False
    if life0 == LIFE_UNKNOWN:
        return life[0] in ("inactive", "failed", "")
    # A request in flight sees its run active; deactivating is a stop answering
    # (this runtime cancels the job as it stops, measured), activating can only be
    # a new run rising after the old one died or was stopped (a clean stop shows
    # inactive first, and the restart's crash verdict belongs to _video_cut's
    # SubState check), inactive/failed is a unit that ended, and any different
    # InvocationID is a different run whatever its state's name.
    return (life[0] in ("inactive", "failed", "deactivating", "activating")
            or life[1] != life0[1])


def _image_life(unit: str | None = None) -> tuple:
    """(ActiveState, InvocationID) of an image unit, asked of systemd directly: the
    lifecycle ticks every 2 s, and the question is whether THIS request outlived its lane."""
    raw = run(["systemctl", "show", unit or IMAGE_UNIT, "-p", "ActiveState,InvocationID"], timeout=5)
    if not answered(raw):
        return LIFE_UNKNOWN
    d = dict(ln.split("=", 1) for ln in raw.splitlines() if "=" in ln)
    return d.get("ActiveState", ""), d.get("InvocationID", "")


IMAGE_INTERRUPTED = ("the image lane was stopped or restarted while this image was being made, which is "
                     "the only way this runtime can end a generation early (it has no abort); nothing was kept")
IMAGE_CRASHED = ("the image lane crashed while this image was being made (systemd: {result}), and nothing "
                 "was kept. Its journal, in the Logs tab, says why; systemd starts it again by itself.")
# How a run that ended under a request ended. A stop leaves Result=success, or timeout when
# it overran TimeoutStopSec, and a restart is a new run: neither goes through auto-restart.
# A death nobody asked for does (the unit has Restart=on-failure), and these results only
# ever come from one. exit-code alone is left out: a stop can end with one.
IMAGE_CRASH_RESULTS = {"signal", "core-dump", "oom-kill", "watchdog"}


def _image_exit(unit: str | None = None) -> dict:
    """SubState and Result of an image unit, asked of systemd once a request was cut."""
    raw = run(["systemctl", "show", unit or IMAGE_UNIT, "-p", "SubState,Result,NRestarts"], timeout=5)
    return dict(ln.split("=", 1) for ln in raw.splitlines() if "=" in ln)


def _image_cut(t0: float, unit: str | None = None) -> tuple[int, dict]:
    """The answer for a request whose run of the lane ended under it: a crash said as one
    (the page read every such end as "Cancelled", found in review, 2026-09-24), a stop or a
    restart as the interruption it is."""
    ex = _image_exit(unit)
    secs = round(time.time() - t0, 2)
    if ex.get("SubState") == "auto-restart" or ex.get("Result") in IMAGE_CRASH_RESULTS:
        return 502, {"error": IMAGE_CRASHED.format(result=ex.get("Result") or "died"), "crashed": True,
                     "seconds": secs}
    return 503, {"error": IMAGE_INTERRUPTED, "interrupted": True, "seconds": secs}
IMAGE_STILL_RUNNING = ("the image lane is still generating this request: it has no abort, so it goes on after "
                       "this page stopped waiting, and the next request is refused until it ends. Cancel "
                       "restarts the lane if it should not finish.")


def _image_axes(fields: dict):
    """(width, height) the way the lane will read them, or the reason it would refuse:
    build_sampling_params in its runtime takes an explicit width or height first, axis by
    axis, then `size` (lower-cased, spaces dropped, WIDTHxHEIGHT, both positive), then the
    pipeline's 1024 default (configs/sample/qwenimage21.py). The budget below read `size`
    only when both axes were missing, and case-sensitively, so a width alone or "2048X2048"
    reached the lane unbudgeted (found in review, 2026-09-24)."""
    w, h = fields.get("width"), fields.get("height")
    size = fields.get("size")
    if size:
        parts = str(size).lower().replace(" ", "").split("x")
        try:
            sw, sh = (int(parts[0]), int(parts[1])) if len(parts) == 2 else (0, 0)
        except ValueError:
            sw = sh = 0
        if sw <= 0 or sh <= 0:
            return "size must be WIDTHxHEIGHT, two positive numbers (the lane refuses anything else)"
        w = sw if w is None else w
        h = sh if h is None else h
    return (1024 if w is None else w), (1024 if h is None else h)


def _image_request_ended_since(invocation: str, since: float) -> bool:
    """Whether this run of the lane has logged the end of a request since `since`: the same
    lines image_progress() reads as one ending. A journal that cannot be read says no."""
    if not invocation:
        return True
    raw = run(["journalctl", f"_SYSTEMD_INVOCATION_ID={invocation}", "--since", f"@{int(since)}",
               "--no-pager", "-o", "cat", "-g", "|".join(IMAGE_END_MARKS)], timeout=8.0)
    return bool(raw.strip())


def _release_image_lock_when_done(life0: tuple, since: float, unit: str | None = None) -> None:
    """The lock of a call that timed out here, given back when the lane is done with it: its
    journal shows a request ending, or the lane is no longer the run the call went to (a
    Cancel, a Stop, a crash), or another IMAGE_TIMEOUT went by with neither."""
    deadline = time.time() + IMAGE_TIMEOUT
    try:
        while time.time() < deadline:
            if _run_over(_image_life(unit), life0) or _image_request_ended_since(life0[1], since):
                return
            time.sleep(IMAGE_END_POLL_S)
    finally:
        IMAGE_LOCK.release()


def image_call(payload: dict, editing: bool) -> tuple[int, dict]:
    """One image request, forwarded on loopback to the image lane the view addresses
    (image_unit), by that lane's rules. This process is the gate: the route checked the
    session before the body was read."""
    unit = image_unit()
    rules = IMAGE_RULES[unit]
    fields = {k: v for k, v in payload.items() if k in rules["allowed"] and v is not None}
    if not str(fields.get("prompt", "")).strip():
        return 400, {"error": "a prompt is required"}
    # The two refusals worth making here rather than reading out of a 500 later; MiniMax-H3-Image's engine takes any size
    # (its validation, 49f1a44), and the multiples of 32 are what this cockpit sends it
    why32 = "the engine answers a bare HTTP 500 otherwise" if unit == IMAGE_UNIT else "what this cockpit sends"
    for axis in ("width", "height"):
        v = fields.get(axis)
        if v is not None and (not isinstance(v, int) or v < 32 or v % 32):
            return 400, {"error": f"{axis} must be a positive multiple of 32 ({why32})"}
    n = fields.get("n", 1)
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= rules["max_n"]:
        return 400, {"error": "n is how many images the call makes, from 1 to 10" if rules["max_n"] > 1 else
                              f"{rules['title']} makes one image per call: n is 1"}
    steps = fields.get("num_inference_steps")
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 100):
        # the page offers 1 to 100, and a count past it is how a call outlives IMAGE_TIMEOUT
        return 400, {"error": "num_inference_steps is a number from 1 to 100"}
    axes = _image_axes(fields)
    if isinstance(axes, str):
        return 400, {"error": axes}
    w, h = axes
    for axis, v in (("width", w), ("height", h)):
        if v < 32 or v % 32:
            return 400, {"error": f"{axis} {v} is not a positive multiple of 32 ({why32})"}
    if n * w * h > rules["max_pixels"]:
        return 400, {"error": f"{n} image{'s' if n > 1 else ''} of {w}x{h} in one call is "
                              f"{n * w * h / 1e6:.1f} megapixels, and the largest call measured on this "
                              f"box is {rules['max_pixels'] / 1e6:.1f}: {rules['largest']}. The images of a "
                              f"call are generated as one batch, so its memory grows "
                              f"with their total size, and on unified memory running out hangs the machine "
                              f"instead of failing the request. Ask for fewer or smaller images, or make "
                              f"several calls."}
    if unit == IMAGE_UNIT and str(fields.get("output_format", "")).lower() in ("jpeg", "jpg"):
        return 400, {"error": "this model returns RGBA for everything it makes and JPEG "
                              "cannot hold an alpha channel, so the engine fails the "
                              "encode and answers HTTP 500. Use png or webp."}
    fields.setdefault("output_format", "png")           # left out, the engine picks JPEG
    fields.setdefault("response_format", "b64_json")
    _roll_seed(fields)
    if editing:
        # The two endpoints do not take the size the same way: generations has width and
        # height, edits has only `size`. Sent as width/height an edit silently ignores
        # them and returns the reference's own size instead, which is how a request for
        # 512x512 came back 1024x1024 on the reference box.
        w, h = fields.pop("width", None), fields.pop("height", None)
        if w and h:
            fields["size"] = f"{w}x{h}"
        for k in IMAGE_EDIT_UNREAD:
            fields.pop(k, None)
    # No Authorization header: the diffusion runtime has no --api-key, so the lane cannot
    # check one and the unit binds loopback instead. The gate is this process's own session.
    if not IMAGE_LOCK.acquire(blocking=False):
        return 409, {"error": "this lane serves one image at a time, and something is "
                              "already generating on it. Two at once held 90 GB of this "
                              "box's 122 and wedged the engine. Wait for the current one "
                              "to finish."}
    t0 = time.time()
    life0 = _image_life(unit)
    base = image_base(unit)
    handed_over = [False]
    try:
        if editing:
            refs, why = _image_decoded_refs(payload)
            if why:
                return 400, {"error": why}
            body, ctype = _multipart(fields, refs)
            req = urllib.request.Request(base + "/v1/images/edits", body,
                                         {"Content-Type": ctype})
        else:
            req = urllib.request.Request(base + "/v1/images/generations",
                                         json.dumps(fields).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=IMAGE_TIMEOUT) as r:
            return 200, {"image": json.loads(r.read().decode()), "seed": fields["seed"],
                         "seconds": round(time.time() - t0, 2)}
    except urllib.error.HTTPError as e:
        raw = e.read()
        # A Stop or a restart cancels the request in flight after 5 s, and uvicorn answers
        # that with a bare 500. Whoever sent the stop (this page, another tab, a terminal),
        # the answer is the same fact, so it is told here and not guessed by one client.
        if e.code >= 500 and _run_over(_image_life(unit), life0):
            return _image_cut(t0, unit)
        try:
            detail = json.loads(raw.decode())
        except Exception:                               # noqa: BLE001
            detail = raw[:400].decode("utf-8", "replace")
        return e.code, {"refused": detail, "seconds": round(time.time() - t0, 2)}
    except Exception as e:                              # noqa: BLE001 (isolated route)
        if _run_over(_image_life(unit), life0):
            return _image_cut(t0, unit)
        if isinstance(e, TimeoutError):
            # A read timeout: the request reached this same run and this process stopped
            # waiting (a connect timeout is a URLError, and means it never got there). The
            # lane has no abort and goes on.
            # Releasing the lock here admitted a second generation beside it (found in review,
            # 2026-09-24), so it is handed to a watcher that gives it back when the lane is done.
            threading.Thread(target=_release_image_lock_when_done, args=(life0, t0, unit), daemon=True).start()
            handed_over[0] = True
            return 504, {"error": IMAGE_STILL_RUNNING, "seconds": round(time.time() - t0, 2)}
        return 502, {"error": f"the image lane did not answer ({type(e).__name__}). "
                              f"Load {rules['title']} from the Lanes view to start it "
                              f"(or ./switch-model.sh {rules['target']})",
                     "seconds": round(time.time() - t0, 2)}
    finally:
        if not handed_over[0]:
            IMAGE_LOCK.release()


def _multipart(fields: dict, images: list) -> tuple[bytes, str]:
    """The edits endpoint is multipart only. Built here so the browser never has to
    guess the field name: the OpenAI SDK sends image[] for a list, and so do we."""
    boundary = "----cockpit" + secrets.token_hex(16)
    out = bytearray()
    for k, v in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
                f"{v}\r\n").encode()
    for i, raw in enumerate(images, 1):
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image[]\"; "
                f"filename=\"picture-{i}.png\"\r\nContent-Type: image/png\r\n\r\n").encode()
        out += raw + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


# ── the video lane ──────────────────────────────────────────────────────────────
# MiniMax-H3, served by SGLang Diffusion in its own venv on its own port, installed
# by ./install.sh --with-video. Same shape as the image lane: the browser never holds
# the serving key (the diffusion runtime has none) and never talks to the lane; it
# sends a description of the call and this process makes it.
#
# One difference from images: creation is asynchronous. POST /v1/videos answers 200
# with an id in a queued state, the lane works for minutes, and GET /v1/videos/{id}
# (polled here through the list) says when it is completed. So this process holds
# the call from the create to the download, the way the image call holds one from
# the POST to the pixels.
VIDEO_UNIT = "qwen38-video.service"
VIDEO_UNIT_PATH = SYSTEMD_DIR / VIDEO_UNIT
# A prompt plus two keyframes at most; the MP4 itself travels back as a download,
# never inside a JSON body.
VIDEO_MAX_POST = 10 * 1024 * 1024
# The download the other way has no such cap in the route: a lane answering a
# gigabyte would park it whole in this process's RAM, on unified memory shared
# with the GPU. Legal calls return tens of megabytes; past a gigabyte it is
# abuse or corruption, refused before or during the read (review, 2026-09-29).
VIDEO_CONTENT_MAX_BYTES = 1 << 30
# About 12 min per 4 s 480P request on the reference box, plus the queue ahead of it
# and the download after: a call past this stops waiting here, not on the lane (which
# has no abort and goes on). 60 min covers the cookbook shapes at 480P; a legal 720P
# call at 50 steps outruns it (7.65 s per step-second) and goes 504 plus hand-off.
# The cookbook's duration band is 4 to 15 s.
VIDEO_TIMEOUT = 3600.0
# This lane serves ONE request at a time. Measured 2026-09-29: a second call sent to the
# lane while one runs waits in its queue and starts when the first ends (no overlap, no
# memory stacked: 9.4 GiB then 8.1 GiB), so the lock costs nothing the lane would give,
# and it lets this cockpit refuse at once and say why instead of holding a second call.
VIDEO_LOCK = threading.Lock()
# The sizes and lengths measured on this box, past which a call is refused (video_call):
# above 864x480 pixels a video is admitted at 4 s only.
VIDEO_LONG_MAX_PIXELS = 864 * 480
VIDEO_LARGE_MAX_SECONDS = 4
VIDEO_POLL_S = 10.0
VIDEO_LAST: dict = {}             # the call in flight or just finished: {id, status, seconds}


VIDEO_UNIT_CACHE: dict = {}


def _video_unit_text() -> str:
    """The unit's text, read once per mtime: the lifecycle tick, the status call and
    the tab's poll each ask for the port, the bind, the model and the variant, several
    times a second between them. Empty when the unit is absent or unreadable."""
    try:
        key = (str(VIDEO_UNIT_PATH), VIDEO_UNIT_PATH.stat().st_mtime_ns)
    except OSError:
        return ""
    hit = VIDEO_UNIT_CACHE.get("unit")
    if hit and hit[0] == key:
        return hit[1]
    try:
        text = VIDEO_UNIT_PATH.read_text(errors="replace")
    except OSError:
        return ""
    VIDEO_UNIT_CACHE["unit"] = (key, text)
    return text


def _video_unit_flag(flag: str, fallback: str) -> str:
    """What the installed unit passes, not what this file assumes. Only real
    directives count: a comment naming the flag must not win, and a flag left
    with no value must fall back instead of raising (review, 2026-09-29)."""
    for line in _video_unit_text().splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if flag in text:
            parts = text.split(flag, 1)[1].split()
            if parts:
                return parts[0]
    return fallback


def _video_unit_env(name: str) -> str:
    """An Environment= value of the installed unit, '' when it sets none."""
    for line in _video_unit_text().splitlines():
        text = line.strip()
        if text.startswith(f"Environment={name}="):
            return text.split("=", 2)[2]
    return ""


def _video_lane_dir() -> str:
    """The lane's own folder, its unit's WorkingDirectory; '' when no unit says one."""
    return next((ln.strip().split("=", 1)[1].strip() for ln in _video_unit_text().splitlines()
                 if ln.strip().startswith("WorkingDirectory=")), "")


VIDEO_STALE_RUNTIME = ("the video lane still runs the runtime it started with, from before this box's "
                       "last update: the Turbo waits for its next start (sudo systemctl restart "
                       "qwen38-video.service)")


def video_runtime_stale() -> str:
    """Why the video lane now running must not have an adapter put on or taken off, '' when
    it may. The Turbo was measured on one runtime, the source commit install-video.sh pins
    (its default PIN), which puts an adapter on a model it offloads layer by layer without
    touching the offload; main's ddebc52, this lane's runtime before v1.25, loads the whole
    DiT, 62 GiB, into memory to do it. install-video.sh notes the commit the source tree holds
    (sglang-source) and the wheel under it (sglang-wheel), in the unit's WorkingDirectory,
    each rewritten only when it changes, and an update does not restart a serving lane: a
    lane whose process started before either note changed (ExecMainStartTimestamp: the process
    that imports the code, whatever the unit's Type) runs what was there before. Whatever
    cannot be told is refused: a systemd that does not answer, a lane without its notes, a
    commit the Turbo was not measured on (SGLANG_DIFFUSION_PIN, a rollback)."""
    raw = run(["systemctl", "show", VIDEO_UNIT, "-p", "ActiveState,ExecMainStartTimestamp",
               "--timestamp=unix"], timeout=5)
    if not answered(raw):
        return "systemd did not say when the video lane started, so the Turbo waits until it does"
    d = dict(ln.split("=", 1) for ln in raw.splitlines() if "=" in ln)
    if d.get("ActiveState") != "active":
        return ""                       # nothing runs: its next start runs what is installed
    lane = _video_lane_dir()
    try:
        notes = [Path(lane) / "sglang-source", Path(lane) / "sglang-wheel"] if lane else []
        source = notes[0].read_text().strip()
        changed = max(int(n.stat().st_mtime) for n in notes)
    except (OSError, IndexError, ValueError):
        return ("the video lane has no note of the runtime it runs, which install-video.sh writes: "
                "re-run ./install-video.sh --no-smoke, then restart the lane")
    measured = video_turbo_runtime()
    if not measured or source != measured:
        return (f"the video lane runs SGLang at {source[:12] or 'an unknown commit'}, and the Turbo "
                f"is measured on {measured[:12] or 'the pinned release'} only")
    since = re.fullmatch(r"@(\d+)", d.get("ExecMainStartTimestamp", "").strip())
    return "" if since and int(since.group(1)) >= changed else VIDEO_STALE_RUNTIME


def video_port() -> int:
    try:
        return int(_video_unit_flag("--port", "30022"))
    except ValueError:
        return 30022


def video_base() -> str:
    host = _video_unit_flag("--host", "127.0.0.1")
    return os.environ.get("COCKPIT_VIDEO", f"http://{host}:{video_port()}")


VIDEO_JOURNAL_LINES = 300
# The first lines of a run hold every boot marker: the server line, the component loads,
# FastAPI's start (line 74 of the reference box's boot, 2026-09-30).
VIDEO_HEAD_LINES = 600
# unit -> (invocation, boot): the stage a boot reached, kept for that activation, and the
# invocation whose first lines were read once
VIDEO_BOOT_SEEN: dict = {}
VIDEO_HEAD_READ: dict = {}


def _video_journal(invocation: str, head: bool = False) -> list:
    """This run's log, and only this run's: the lines of the unit's current systemd
    invocation. Same latest-boot trap as the image lane: a new process takes seconds
    to print its first line, and until it does the tail is the previous run's.
    head=True reads the run from its start instead of its tail (the boot's markers)."""
    if not invocation:
        return []
    if head:
        raw = run(["journalctl", f"_SYSTEMD_INVOCATION_ID={invocation}",
                   "--no-pager", "-o", "cat"], timeout=15.0)
        return raw.splitlines()[:VIDEO_HEAD_LINES]
    raw = run(["journalctl", f"_SYSTEMD_INVOCATION_ID={invocation}",
               "-n", str(VIDEO_JOURNAL_LINES), "--no-pager", "-o", "cat"], timeout=8.0)
    return raw.splitlines()


def video_healthy() -> bool:
    """The video lane's own /health, on its own port. Only a 200 is ready."""
    try:
        urllib.request.urlopen(urllib.request.Request(video_base() + "/health"),
                               timeout=3).read()
        return True
    except Exception:                                   # noqa: BLE001 (any non-200 is "not yet")
        return False


def video_engine_state(unit: str, *, active: str, sub: str, prev_state: str | None,
                       enter_key: str, invocation: str = "") -> tuple:
    """(state, boot, running) for the video lane, from its own facts: the unit, its own
    /health, and its journal while it boots. None of the text lanes' belts apply to it
    (pool guard, generation canary, autoheal): they all talk to ENGINE_BASE.

    Same one-miss-keeps-ready rule as the image lane: once the lane has served in this
    activation it does not go back to booting on a slow probe."""
    running = active in ("active", "activating")
    healthy = running and video_healthy()
    VIDEO_INVOCATION[unit] = invocation
    UNHEALTHY_TICKS[unit] = 0 if healthy else UNHEALTHY_TICKS.get(unit, 0) + 1
    served_here = VIDEO_READY_ENTER.get(unit) == enter_key and enter_key != "0"
    boot = {"stage": None, "fired_up": False, "done": []}
    if running and not healthy:
        if served_here:
            boot = {"stage": "warming-up", "fired_up": True, "done": list(lc.VIDEO_STAGES)}
            healthy = UNHEALTHY_TICKS[unit] < 3
        else:
            lines = _video_journal(invocation)
            note_line(unit, lines)
            boot = lc.parse_video_boot_log(lines)
            # The tail is 300 lines and the cockpit's own /health probe writes one every
            # 2 s through the warm-up: its markers leave the window before it ends (the
            # reference box, 2026-09-30: FastAPI's start at line 74 of 395), the parse
            # reads no stage, and the lane went from warming up back to starting. Within
            # one activation a boot does not go back; a cockpit that came up after the
            # markers left reads the run's first lines, once.
            seen = VIDEO_BOOT_SEEN.get(unit)
            if (boot["stage"] is None and invocation and not (seen and seen[0] == invocation)
                    and VIDEO_HEAD_READ.get(unit) != invocation):
                VIDEO_HEAD_READ[unit] = invocation
                boot = lc.parse_video_boot_log(_video_journal(invocation, head=True))
            if boot["stage"] is not None:
                VIDEO_BOOT_SEEN[unit] = (invocation, boot)
            elif seen and invocation and seen[0] == invocation:
                boot = seen[1]
    st = lc.derive_state(unit_active=active, unit_sub=sub, container_running=running,
                         healthy=healthy, boot=boot)
    if st["state"] == "degraded" and prev_state not in ("ready", "degraded"):
        st["state"] = "warming-up"
    if st["state"] == "ready":
        VIDEO_READY_ENTER[unit] = enter_key
    return st, boot, running


# The lines lc.parse_video_run reads. The journal is filtered before it is tailed: the
# cockpit's own /health probe writes a line every 2 s, and in a 45-minute request those
# push the stage lines out of any plain tail of the unit.
VIDEO_RUN_GREP = (r"Stage\] (started|finished)|denoise:|Pixel data|Running pipeline"
                  r"|Error executing|Failed to generate")


def video_run_now() -> dict:
    """The phase and the step of the request the lane is working on, {} when none.
    journalctl hands a filtered tail back newest first, so the rows are put back in time
    order by their own timestamps before they are read (measured 2026-09-29)."""
    inv = VIDEO_INVOCATION.get(VIDEO_UNIT, "")
    if not inv:
        return {}
    raw = run(["journalctl", f"_SYSTEMD_INVOCATION_ID={inv}", "--grep", VIDEO_RUN_GREP,
               "-n", "60", "--no-pager", "-o", "json", "--output-fields=MESSAGE"], timeout=8.0)
    rows = []
    for line in raw.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        msg = e.get("MESSAGE") if isinstance(e, dict) else None
        if isinstance(msg, list):          # journald stores a message with a \r as bytes
            try:
                msg = bytes(msg).decode("utf-8", "replace")
            except (TypeError, ValueError):
                continue
        if not isinstance(msg, str):
            continue
        try:
            ts = int(e.get("__REALTIME_TIMESTAMP", 0))
        except (TypeError, ValueError):
            ts = 0
        rows.append((ts, msg))
    rows.sort(key=lambda r: r[0])
    return lc.parse_video_run([m for _, m in rows])


def video_status() -> dict:
    """What the Video tab needs that the lifecycle does not already carry: where the
    lane listens, which model and variant its unit serves, and the call in flight."""
    out = {"installed": VIDEO_UNIT_PATH.exists(), "port": video_port(),
           "host": _video_unit_flag("--host", "127.0.0.1"),
           "model": _video_unit_flag("--model-path", "MiniMaxAI/MiniMax-H3"),
           "variant": _video_unit_flag("--model-variant", "fl2va"),
           "state": "not installed", "available": False, "llm_lane": "", "progress": {}, "run": {}}
    if not out["installed"]:
        return out
    # the Turbo switch is offered when its adapter is on this box, for the weights it fits,
    # and the lane serving runs the runtime it was measured on
    out["turbo"] = out["variant"] == "fl2va" and bool(video_turbo_path())
    if out["turbo"]:
        out["turbo_why"] = video_runtime_stale()
        out["turbo"] = not out["turbo_why"]
        out["turbo_path"] = video_turbo_path()        # for the view's copied command
    out["outputs"] = str(_video_outputs() or "")      # the page says where its videos stay
    with LIFE_LOCK:
        states = dict(LIFE.get("states", {}))
    # before the lifecycle's first tick (a cockpit that just started) nothing is known
    # yet, and saying so beats guessing "stopped" at a lane that may be serving
    out["state"] = states.get(VIDEO_UNIT) or "unknown"
    out["available"] = out["state"] in ("ready", "degraded")
    out["llm_lane"] = next((u for u in lc.TEXT_UNITS + OTHER_TEXT_UNITS if states.get(u) in lc.BUSY_STATES), "")
    if out["available"]:
        out["progress"] = dict(VIDEO_LAST) if VIDEO_LAST.get("status") not in ("completed", "failed", "") else {}
        out["run"] = video_run_now()
    return out


def _video_life() -> tuple:
    """(ActiveState, InvocationID) of the video unit, asked of systemd directly: the
    lifecycle ticks every 2 s, and the question is whether THIS request outlived its lane."""
    raw = run(["systemctl", "show", VIDEO_UNIT, "-p", "ActiveState,InvocationID"], timeout=5)
    if not answered(raw):
        return LIFE_UNKNOWN
    d = dict(ln.split("=", 1) for ln in raw.splitlines() if "=" in ln)
    return d.get("ActiveState", ""), d.get("InvocationID", "")


VIDEO_INTERRUPTED = ("the video lane was stopped or restarted while this video was being made, which is "
                     "the only way this runtime can end a generation early (it has no abort); nothing was kept")
VIDEO_CRASHED = ("the video lane crashed while this video was being made (systemd: {result}), and nothing "
                 "was kept. Its journal, in the Logs tab, says why; systemd starts it again by itself.")
# How a run that ended under a request ended: same rule as the image lane.
VIDEO_CRASH_RESULTS = {"signal", "core-dump", "oom-kill", "watchdog"}


def _video_exit() -> dict:
    """SubState and Result of the video unit, asked of systemd once a request was cut."""
    raw = run(["systemctl", "show", VIDEO_UNIT, "-p", "SubState,Result,NRestarts"], timeout=5)
    return dict(ln.split("=", 1) for ln in raw.splitlines() if "=" in ln)


def _video_cut(t0: float) -> tuple[int, dict]:
    """The answer for a request whose run of the lane ended under it."""
    ex = _video_exit()
    secs = round(time.time() - t0, 2)
    if not ex:
        # systemd said nothing at all: the clean stop the 503 names cannot be
        # proven, so read it as the crash it may be (review, 2026-09-29).
        return 502, {"error": VIDEO_CRASHED.format(result="systemd answered nothing"),
                     "crashed": True, "seconds": secs}
    if ex.get("SubState") == "auto-restart" or ex.get("Result") in VIDEO_CRASH_RESULTS:
        return 502, {"error": VIDEO_CRASHED.format(result=ex.get("Result") or "died"), "crashed": True,
                     "seconds": secs}
    return 503, {"error": VIDEO_INTERRUPTED, "interrupted": True, "seconds": secs}
VIDEO_STILL_RUNNING = ("the video lane is still generating this request: it has no abort, so it goes on after "
                       "this page stopped waiting, and the next request is refused until it ends, or at worst "
                       "after one more hour in the background, after which this page may say idle while the "
                       "lane still works. Cancel restarts the lane if it should not finish.")


def _video_decoded_frame(payload: dict, name: str) -> tuple[bytes | None, str]:
    """One keyframe data URL, as bytes. Absent is fine (text-only); malformed is refused."""
    ref = payload.get(name)
    if ref is None:
        return None, ""
    if not isinstance(ref, str) or not ref.startswith("data:image/"):
        return None, f"{name} is not an image data URL"
    head, _, b64 = ref.partition(",")
    if ";base64" not in head or not b64:
        return None, f"{name} is not base64"
    try:
        raw = base64.b64decode(b64, validate=True)
    except Exception:                               # noqa: BLE001
        return None, f"{name} is not valid base64"
    if not raw:
        return None, f"{name} is empty"
    return raw, ""


# Only what this model accepts, and nothing that lets a browser reach past the lane.
VIDEO_ALLOWED = {"model", "prompt", "seconds", "size", "task", "target", "quality",
                 "num_outputs_per_prompt", "num_inference_steps", "flow_shift",
                 "audio_flow_shift", "seed"}

# The Video view's Turbo switch: the cookbook's recommended speed/quality adapter for the
# FL2VA weights, larryvrh's MiniMax-H3 Turbo LoRA, installed by install-video.sh at its pin
# (VIDEO_TURBO_* there, the one place it is declared) and put on for a call that asks for
# it, in SGLang's dynamic mode. Measured on this box on 2026-10-10: on in about 5 s, off in
# 0.01 s, a 4 s 480P video in 127 s against 623 s for the base at its 50 steps (the same
# prompt, the server's own times), and the base's next video identical to the byte to one
# made before the adapter went on. Merged into the weights at startup instead (the
# cookbook's --lora-merge-mode auto), it denoised 9 % faster and in less memory, but the lane
# took 27 min to answer with a 62 GiB merge cache on disk, its videos came out softer (a bf16
# merge drops most of this adapter's update, which is why sgl-project/sglang#43385 keeps it
# unmerged on main since 2026-10-10), and switching back would cost a restart. A browser
# never names the adapter.
VIDEO_TURBO_NICKNAME = "larry-v4"
# Eight evaluations. v0.5.21 counts num_inference_steps as the sigma grid's points, the
# terminal zero among them, so they are asked as 9; sgl-project/sglang#38671 counts
# evaluations on main since 2026-10-10, so a pin past it sends 8 (tests/test_video_lane.py
# holds the pin and this number together).
VIDEO_TURBO_STEPS = 9
# The dynamic adapter costs memory the merged weights do not: 4 s at 480P peaked at 21 to
# 25 GiB against 8 to 9 GiB for the base (2026-10-10), more as the video grows, and the base alone
# already peaks at 75.4 GiB at 8 s (28.4 GiB of the box left), 76.5 GiB at 15 s and 80 GiB at
# 720P. So the Turbo is admitted at what was measured, as everything else on this lane: 480P,
# up to VIDEO_TURBO_MAX_SECONDS.
VIDEO_TURBO_MAX_SECONDS = 4
VIDEO_TURBO_PINS: dict = {}
VIDEO_TURBO_MEASURED: dict = {}


def video_turbo_runtime() -> str:
    """The SGLang commit the Turbo was measured on: install-video.sh's default PIN, '' when
    it cannot be read. A pin that moves takes the Turbo's numbers through again
    (tests/test_video_lane.py holds the pin and VIDEO_TURBO_STEPS together)."""
    if "pin" not in VIDEO_TURBO_MEASURED:
        try:
            text = (REPO_DIR / "install-video.sh").read_text(errors="replace")
        except OSError:
            return ""
        m = re.search(r'(?m)^PIN="\$\{SGLANG_DIFFUSION_PIN:-([0-9a-f]{40})\}"$', text)
        if not m:
            return ""
        VIDEO_TURBO_MEASURED["pin"] = m.group(1)
    return VIDEO_TURBO_MEASURED["pin"]


def video_turbo_path() -> str:
    """The Turbo adapter's file in the video lane's cache, '' when it is not there."""
    if not VIDEO_TURBO_PINS:
        try:
            text = (REPO_DIR / "install-video.sh").read_text(errors="replace")
        except OSError:
            return ""
        for key in ("VIDEO_TURBO_REPO", "VIDEO_TURBO_REV", "VIDEO_TURBO_FILE"):
            m = re.search(rf'(?m)^{key}="([^"]+)"$', text)
            if m:
                VIDEO_TURBO_PINS[key] = m.group(1)
    if len(VIDEO_TURBO_PINS) != 3:
        return ""
    hub = Path(_video_unit_env("HF_HOME") or Path.home() / ".cache/huggingface") / "hub"
    path = (hub / ("models--" + VIDEO_TURBO_PINS["VIDEO_TURBO_REPO"].replace("/", "--")) / "snapshots"
            / VIDEO_TURBO_PINS["VIDEO_TURBO_REV"] / VIDEO_TURBO_PINS["VIDEO_TURBO_FILE"])
    return str(path) if path.is_file() else ""


# The run of the lane (_video_life) this cockpit last put the Turbo adapter on, until the lane
# says it is off: a base call that cannot ask the lane then waits rather than run with it on
# (the unmerge after a Turbo video waits behind whatever the lane runs next, and gives up after
# its timeout). A run that ended took the adapter with it: a lane starts on the base.
VIDEO_TURBO_LEFT = {"run": None}


def _video_turbo_left(on: bool):
    """What VIDEO_TURBO_LEFT holds once the adapter was put on (on) or taken off: the run it
    is on, None when it is off or its run is not up any more (a lane that stopped or died
    took the adapter with it). A systemd that does not say is kept as it is, as unknown."""
    if not on:
        return None
    life = _video_life()
    return life if life == LIFE_UNKNOWN or life[0] == "active" else None


def _video_turbo(on: bool) -> str:
    """Puts the Turbo adapter on or takes it off for the call about to be sent, as the
    lane itself reports it (/v1/list_loras); '' when done, or why it could not be. A lane
    that cannot say is taken to run the base, as it starts, unless the call asks for the
    Turbo or this cockpit put the adapter on that run and never saw it come off
    (VIDEO_TURBO_LEFT). An adapter merged into the weights is left alone: this cockpit never
    merges one, and taking one out restores 62 GiB of weights in memory. A lane still running
    the runtime from before an update is left alone too (video_runtime_stale), except to take
    off an adapter this cockpit put on: it went on through a runtime the check passed, and a
    lane that stayed up since is that runtime (the check now fails on a note an update
    rewrote, or on a systemd that does not answer)."""
    stale = video_runtime_stale()
    if stale:
        left = VIDEO_TURBO_LEFT["run"]
        if on or left is None:
            return stale if on else ""
        if _run_over(_video_life(), left):
            VIDEO_TURBO_LEFT["run"] = None         # a new run starts on the base, whatever runs it
            return ""
        # this cockpit's adapter, on the run that passed the check: taken off below
    try:
        with urllib.request.urlopen(urllib.request.Request(video_base() + "/v1/list_loras"), timeout=10) as r:
            status = json.loads(r.read(1 << 20) or b"{}")
        active = [a for mods in (status.get("active") or {}).values() for a in (mods or []) if isinstance(a, dict)]
    except Exception as e:                              # noqa: BLE001 (isolated route)
        if on:
            return f"the lane did not say which adapter it runs ({type(e).__name__})"
        left = VIDEO_TURBO_LEFT["run"]
        if left is not None and not _run_over(_video_life(), left):
            return (f"the lane did not say whether the Turbo adapter of an earlier video is off "
                    f"({type(e).__name__}): try again in a minute")
        return ""
    if any(a.get("merged") for a in active):
        return ("the lane runs an adapter merged into its weights, which this cockpit never does: "
                "restart the lane to serve the base again")
    if on and not any(a.get("nickname") == VIDEO_TURBO_NICKNAME for a in active):
        path = video_turbo_path()
        if not path:
            return "the Turbo adapter is not on this box: ./install-video.sh fetches it (0.78 GB)"
        route, body = "/v1/set_lora", {"lora_nickname": VIDEO_TURBO_NICKNAME, "lora_path": path,
                                       "target": "all", "strength": 1.0, "merge_mode": "dynamic"}
    elif not on and active:
        route, body = "/v1/unmerge_lora_weights", {"target": "all"}
    else:
        VIDEO_TURBO_LEFT["run"] = _video_turbo_left(on)
        return ""
    try:
        req = urllib.request.Request(video_base() + route, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read(65536)
    except Exception as e:                              # noqa: BLE001 (isolated route)
        if on:
            VIDEO_TURBO_LEFT["run"] = _video_turbo_left(True)    # it may have gone on in part
        return f"the lane could not {'put the Turbo adapter on' if on else 'take the Turbo adapter off'} ({type(e).__name__})"
    VIDEO_TURBO_LEFT["run"] = _video_turbo_left(on)
    return ""


# What counts as finished on the lane's list: anything else found there is a
# generation in flight, including a status this cockpit has never seen (a new
# lane version must refuse, not double-book).
_VIDEO_DONE = ("completed", "failed", "error", "cancelled", "missing")


def _video_lane_busy() -> bool:
    """Is another generation already on the lane? The lock is per-process: it
    cannot see a generation an older cockpit left behind, so admission asks the
    lane itself. Silence is not an answer here either: a down lane holds no
    jobs, and the create and poll paths already handle a lane that says nothing
    (found in review, 2026-09-29: a cockpit restart orphaned a queued job the
    sweep then deleted, and the new process happily generated beside it)."""
    try:
        with urllib.request.urlopen(urllib.request.Request(video_base() + "/v1/videos"),
                                    timeout=20) as r:
            items = json.loads(r.read().decode()).get("data", [])
    except Exception:                               # noqa: BLE001 (lane down: nothing alive)
        return False
    return any(v.get("status", "unknown") not in _VIDEO_DONE for v in items)


def _video_list_entry(vid: str) -> tuple:
    """This video's (status, progress) from the lane's list. Progress is the lane's
    own 0-100, or None when the lane says nothing ("unknown") or nothing about this
    video ("missing")."""
    try:
        with urllib.request.urlopen(urllib.request.Request(video_base() + "/v1/videos"),
                                    timeout=20) as r:
            items = json.loads(r.read().decode()).get("data", [])
    except Exception:                               # noqa: BLE001 (the poll below retries)
        return "unknown", None
    for v in items:
        if v.get("id") == vid:
            return v.get("status", "unknown"), v.get("progress")
    return "missing", None


def _release_video_lock_when_done(life0: tuple, vid: str, timeout: float,
                                 staged: list = (), turbo: bool = False) -> None:
    """The lock of a call that timed out here, given back when the lane is done with
    it: the video reached a terminal status, or the lane is no longer the run the call
    went to (a Cancel, a Stop, a crash), or the timeout went by with neither. "missing"
    counts as terminal here too, exactly as the synchronous poll reads it: a gone
    record is a finished one, and waiting on it would spend the clock for nothing.
    The staged keyframes travel with the lock because the lane reads their pixels at
    the pipeline's start, not at the POST: a queued job that outlived this call still
    has their file:// URIs in hand, and unlinking on hand-off would fail it later
    (found in review, 2026-09-28)."""
    deadline = time.time() + timeout
    try:
        while time.time() < deadline:
            if _run_over(_video_life(), life0):
                return
            st, progress = _video_list_entry(vid)
            # The parked page reads VIDEO_LAST: without these two writes the
            # progress bar and the status freeze at the hand-off minute until
            # the watcher clears them, up to an hour later (review, 2026-09-29).
            VIDEO_LAST["status"] = st
            if isinstance(progress, (int, float)):
                VIDEO_LAST["progress"] = progress
            if st in ("completed", "failed", "error", "cancelled", "missing"):
                return
            time.sleep(VIDEO_POLL_S)
    finally:
        for path in staged:
            try:
                os.unlink(path)
            except OSError:
                pass
        if turbo:
            _video_turbo(False)
        VIDEO_LAST.clear()
        VIDEO_LOCK.release()


def _frames_dir() -> Path | None:
    """Where a call's keyframes are staged: frames/ in the lane's own folder, None when no lane is installed. The
    lane opens a file:// URI in its own mount namespace, and ~/.config/qwen38, where they were staged up to
    v1.59.0, is an empty tmpfs there since v1.35.1 (its unit's TemporaryFileSystem=, which keeps the serving key
    out of a lane that takes paths): every keyframe call ended in the lane's 500, "material source does not exist"
    (issue #76, 2026-11-26). Its own folder is in its sight as it is, under the unit already running too."""
    lane = _video_lane_dir()
    return Path(lane) / "frames" if lane else None


def video_call(payload: dict) -> tuple[int, dict]:
    """One video request, made to the lane on loopback and waited on to the end. This
    process is the gate: the route checked the session before the body was read."""
    fields = {k: v for k, v in payload.items() if k in VIDEO_ALLOWED and v is not None}
    if not str(fields.get("prompt", "")).strip():
        return 400, {"error": "a prompt is required"}
    secs = fields.get("seconds", 5)
    if isinstance(secs, bool) or not isinstance(secs, int) or not 4 <= secs <= 15:
        # the cookbook's duration band: 4 to 15 s
        return 400, {"error": "seconds is a whole number from 4 to 15"}
    fields["seconds"] = secs
    if fields.get("seed", "") != "" and not re.fullmatch(r"\d+", str(fields["seed"])):
        # the page refuses the rest first, but an API call is not the page: a seed that
        # names none must not ride out silently (found in review, 2026-09-29).
        return 400, {"error": "seed is a whole number, or empty for a random one"}
    _roll_seed(fields)
    fields["seed"] = int(fields["seed"])
    steps = fields.get("num_inference_steps")
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or not 2 <= steps <= 100):
        # the image lane's upper bound: past it a call outlives the timeout and pins the single-flight GPU lane for
        # nothing. And from 2: the engine takes the number as the points of its schedule, the last one the finished
        # picture, so 1 has no step in it and it fails ("sigma schedules must be equal-length lists", e00930c5)
        return 400, {"error": "num_inference_steps is a number from 2 to 100"}
    turbo = payload.get("turbo", False)
    if not isinstance(turbo, bool):
        return 400, {"error": "turbo is true or false"}
    if turbo:
        # the adapter's own schedule (the cookbook's recipe), which the view shows fixed
        if steps not in (None, VIDEO_TURBO_STEPS):
            return 400, {"error": f"the Turbo runs its own {VIDEO_TURBO_STEPS} steps: leave num_inference_steps out"}
        if fields.get("quality") == "high":
            # both alter denoising, and the cookbook says the pair is not quality-validated
            return 400, {"error": "the Turbo does not take quality \"high\" on top: ask for one or the other"}
        steps = fields["num_inference_steps"] = VIDEO_TURBO_STEPS
        if _video_unit_flag("--model-variant", "fl2va") != "fl2va":
            return 400, {"error": "the Turbo adapter is trained for the FL2VA weights, and this lane serves others"}
        stale = video_runtime_stale()
        if stale:
            return 409, {"error": stale}
    if fields.get("num_outputs_per_prompt", 1) != 1:
        # the lane serves one request at a time; parallel variants inside one call are
        # the same working set twice
        return 400, {"error": "one video per call on this lane; make several calls"}
    fields["num_outputs_per_prompt"] = 1
    size = fields.get("size")
    if size is not None:
        parts = str(size).lower().replace(" ", "").split("x")
        try:
            sw, sh = (int(parts[0]), int(parts[1])) if len(parts) == 2 else (0, 0)
        except ValueError:
            sw = sh = 0
        if sw <= 0 or sh <= 0:
            return 400, {"error": "size must be WIDTHxHEIGHT, two positive numbers"}
    else:
        sw, sh = 864, 480
    # The lane requires a target object (measured 2026-09-25): short edge, aspect
    # ratio and duration, derived from the size and seconds above so the tab's two
    # controls stay the contract. The ratio is the cookbook's wording ("16:9"), which
    # the lane accepted with 864x480 and served to completed: the exact reduction
    # (18:10) was never tried against it.
    fields["size"] = f"{sw}x{sh}"
    # The lane was only ever served and measured at 16:9 and 9:16; a square or 4:3
    # size here would declare the ratio it is not, and cost unknown pixels.
    ratio = sw / sh
    if abs(ratio - 16 / 9) > 0.05 * (16 / 9) and abs(ratio - 9 / 16) > 0.05 * (9 / 16):
        return 400, {"error": "size must be 16:9 or 9:16, the two canvases this lane was "
                              "measured on; give a matching WIDTHxHEIGHT like 864x480"}
    if sw * sh > 1280 * 720:
        # The image lane has IMAGE_MAX_PIXELS for the same reason: past what was
        # measured, the cost is a guess and the memory is a certain risk - 1280x704
        # already peaks at 80.0 GiB of this box's 121.6.
        return 400, {"error": f"{sw}x{sh} is past the largest canvas measured here "
                              "(1280x720, which peaks at 80.0 GiB of 121.6)"}
    # The memory a video takes grows much faster than its length, and only what was
    # measured is admitted: 480P from 4 to 15 s (4 s peaked at 9.4 GiB, 15 s at 76.5 GiB,
    # 2026-09-29) and 720P at 4 s (80 GiB at its peak, 2026-09-25). A 720P video of 8 s
    # was admitted by the time budget alone, and on this box's 121.6 GiB it cannot fit:
    # running out of unified memory hangs the machine, which is a power cycle by hand.
    if sw * sh > VIDEO_LONG_MAX_PIXELS and secs > VIDEO_LARGE_MAX_SECONDS:
        return 400, {"error": f"{sw}x{sh} is measured here at {VIDEO_LARGE_MAX_SECONDS} s only (80 GiB at its "
                              f"peak, of 121.6): a {secs} s video at this size would outgrow the box's "
                              "memory, which hangs it. Ask for 4 s at this size, or up to 15 s at 480P."}
    fields["target"] = {"short_edge": min(sw, sh),
                        "aspect_ratio": "16:9" if sw >= sh else "9:16",
                        "duration_seconds": secs}
    # Budget at admission, the way the image lane budgets pixels (IMAGE_MAX_PIXELS,
    # measured on this box). Cost is linear in step-seconds at the two sizes measured
    # here: 4 s 480P at the 50-step default in 592 s (2.96 s per step-second, rounded
    # up to 3.05 with the 9 s text encode and the 27 s decode folded in) and 4 s 720P
    # at about 50 steps in about 25 min (7.65, against a measured 7.43, same margin);
    # keyframe conditioning measured about a minute on a 4 s 480P video, ~10 %,
    # applied below.
    # A call estimated past the lock's whole guard (one hour of waiting here plus the
    # hour the hand-off watcher holds on) would free the lock while the lane still
    # works, and a second call beside the first is the pair that hangs this box
    # (measured on this runtime with images: two generations held 90.5 GB of 121.6
    # and wedged the engine). So the estimate is refused at the door, not discovered
    # at the 120th minute. The view carries the same numbers (vidEtaSecs,
    # dashboard/static/js/video.js) and dashboard/tests/test_video_routes.py holds them equal.
    # The Turbo at 480P, 2026-10-10: 4 s at its 9 steps in 126.2 to 127.9 s with the prompt
    # encoded already, plus 9.3 s for a new prompt's text encoding (3.81 per step-second,
    # rounded up as above).
    per_step = 3.05 if sw * sh <= 864 * 480 else 7.65
    if turbo:
        if sw * sh > 864 * 480:
            return 400, {"error": "the Turbo is measured at 480P only so far: ask for 864x480 or 480x864, or the base"}
        if secs > VIDEO_TURBO_MAX_SECONDS:
            return 400, {"error": f"the Turbo is measured at {VIDEO_TURBO_MAX_SECONDS} s only so far (its adapter "
                                  "adds to the memory a longer video takes): ask for "
                                  f"{VIDEO_TURBO_MAX_SECONDS} s, or the base"}
        per_step = 3.85
    conditioning = bool(payload.get("first_frame") or payload.get("last_frame"))
    est = per_step * (steps or 50) * secs * (1.1 if conditioning else 1.0)
    # 7200 s, not 2 * VIDEO_TIMEOUT: this budget is wall-clock work on the GPU, and
    # the tests' patched VIDEO_TIMEOUT is a clock shortcut, not a shorter box. The
    # tenth kept in hand: the estimate is a prediction and the lock's deadline is
    # wall-clock, and a call accepted at the ceiling would free the lock on a few
    # percent of drift alone (the per-step numbers ride on one measured run each).
    # Measured drift needs no third digit, so this slack asks nothing of 480P.
    if est * 1.1 > 2 * 3600.0:
        return 400, {"error": f"about {round(est / 60)} min at {secs} s, {sw}x{sh} and {steps or 50} steps: "
                              "no slack under the two hours this cockpit holds the call, and the next one "
                              "could start beside this one. Ask for fewer steps, a shorter video, or 480P."}
    # Keyframes turn text-to-video into first/last-frame conditioning; without them the
    # call is text only. Reference modes (ref2va weights) need a unit installed with
    # VIDEO_VARIANT=ref2va and are refused here until that lane exists.
    first, why = _video_decoded_frame(payload, "first_frame")
    if why:
        return 400, {"error": why}
    last, why = _video_decoded_frame(payload, "last_frame")
    if why:
        return 400, {"error": why}
    variant = _video_unit_flag("--model-variant", "fl2va")
    keyframe_paths: list = []
    if first is not None or last is not None:
        if variant != "fl2va":
            return 400, {"error": f"this lane serves the {variant} weights, which take no keyframes"}
        # The lane reads keyframes by URI, not by bytes: decoded frames are staged as
        # files this user owns and named file://, then removed with the call. Data URLs
        # are never sent: whether the pipeline accepts one was never measured.
        frames_dir = _frames_dir()
        if frames_dir is None:
            return 503, {"error": "the video lane is not installed on this box, so a keyframe has no folder the "
                                  "lane reads; nothing was sent"}
        import tempfile
        try:
            frames_dir.mkdir(mode=0o700, exist_ok=True)
            for raw, tag in ((first, "first"), (last, "last")):
                if raw is None:
                    continue
                fd, path = tempfile.mkstemp(prefix=f"qwen38-{tag}-frame-", suffix=".png",
                                            dir=str(frames_dir))
                # Named before it is filled: a write that dies half-way (ENOSPC) must
                # leave no PNG behind either (found in review, 2026-09-28).
                keyframe_paths.append(path)
                with os.fdopen(fd, "wb") as f:
                    f.write(raw)
        except OSError as e:
            for path in keyframe_paths:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            return 503, {"error": f"the cockpit could not stage the keyframe on disk ({e.strerror}); "
                                  "nothing was sent to the lane"}
        try:
            fields["task"] = "fl2va"
            fields["conditions"] = []
            if first is not None:
                fields["conditions"].append({"type": "image",
                                             "uri": f"file://{keyframe_paths[0]}",
                                             "role": "keyframe", "frame_index": 0})
            if last is not None:
                fields["conditions"].append({"type": "image",
                                             "uri": f"file://{keyframe_paths[-1]}",
                                             "role": "keyframe", "frame_index": -1})
        except Exception:
            for path in keyframe_paths:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            raise
    else:
        # The lane requires a task; named wrong it answers 400 (measured 2026-09-25).
        # Text-only is t2va, and only t2va: fl2va without a frame would read as text-only
        # under a conditioning task, so it is refused as asked, not served as text.
        task = fields.get("task", "t2va")
        if task not in ("t2va", "fl2va"):
            return 400, {"error": "task is t2va, or fl2va with a first_frame and/or last_frame"}
        if task == "fl2va":
            if variant != "fl2va":
                return 400, {"error": f"this lane serves the {variant} weights, which take no keyframes"}
            return 400, {"error": "fl2va names first/last-frame conditioning: attach a first_frame and/or last_frame"}
        fields["task"] = "t2va"
    fields.setdefault("model", "MiniMax-H3")
    # No Authorization header: the diffusion runtime has no --api-key, so the lane
    # cannot check one and the unit binds loopback instead. The gate is this process's
    # own session.
    if not VIDEO_LOCK.acquire(blocking=False):
        # The finally below belongs to the try that has not started yet: a refused
        # call must leave no keyframe behind either, or every retry of a busy lane
        # quietly piles two PNGs in the lane's folder (the image lane stages after
        # acquiring, which is why it never had this hole).
        for path in keyframe_paths:
            try:
                os.unlink(path)
            except OSError:
                pass
        return 409, {"error": "this lane serves one video at a time, and something is "
                              "already generating on it. Wait for the current one to finish."}
    t0 = time.time()
    life0 = _video_life()
    handed_over = [False]
    if _video_lane_busy():
        # Not ours: the lock is per-process, so a generation an older cockpit
        # left behind (restart, crash) is invisible to the acquire above. Asking
        # the lane keeps two generations from ever running beside each other.
        for path in keyframe_paths:
            try:
                os.unlink(path)
            except OSError:
                pass
        VIDEO_LOCK.release()
        return 409, {"error": "the lane is already generating a video left behind "
                              "by an earlier call. Wait for it to finish."}
    try:
        # the adapter as this call needs it, asked of the lane under the lock: on for a
        # Turbo call, and off for any other, whatever an earlier call or client left
        why = _video_turbo(turbo)
        if why:
            return 502, {"error": why, "seconds": round(time.time() - t0, 2)}
        req = urllib.request.Request(video_base() + "/v1/videos",
                                     json.dumps(fields).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                created = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raw = e.read()
            if e.code >= 500 and _run_over(_video_life(), life0):
                return _video_cut(t0)
            try:
                detail = json.loads(raw.decode())
            except Exception:                           # noqa: BLE001
                detail = raw[:400].decode("utf-8", "replace")
            return e.code, {"refused": detail, "seconds": round(time.time() - t0, 2)}
        vid = created.get("id", "")
        if not vid:
            return 502, {"error": f"the lane took the call but gave no video id: {str(created)[:200]}",
                         "seconds": round(time.time() - t0, 2)}
        VIDEO_LAST.update({"id": vid, "status": created.get("status", "queued"),
                           "seconds": 0.0, "progress": created.get("progress", 0)})
        # To completed, the way the lane reports it: its list, not its journal.
        while time.time() - t0 < VIDEO_TIMEOUT:
            if _run_over(_video_life(), life0):
                return _video_cut(t0)
            st, progress = _video_list_entry(vid)
            VIDEO_LAST["status"] = st
            VIDEO_LAST["seconds"] = round(time.time() - t0, 2)
            if isinstance(progress, (int, float)):
                VIDEO_LAST["progress"] = progress
            if st == "completed":
                return 200, {"video_id": vid, "seed": fields["seed"], "seconds": round(time.time() - t0, 2)}
            if st in ("failed", "error", "cancelled"):
                return 502, {"error": f"the lane ended video {vid} in {st}",
                             "seconds": round(time.time() - t0, 2)}
            if st == "missing":
                # a definitive answer from the lane, not a transport failure: the
                # record is gone, so there is nothing to download however long this
                # waits (an "unknown" is our failure to ask, and polls on)
                return 502, {"error": f"the lane has no record of video {vid}",
                             "seconds": round(time.time() - t0, 2)}
            time.sleep(VIDEO_POLL_S)
        # The wait ran out; the lane goes on (it has no abort). The lock is handed to
        # a watcher that gives it back when the lane is done, so a second generation
        # never runs beside the first.
        watcher = threading.Thread(target=_release_video_lock_when_done,
                                   args=(life0, vid, VIDEO_TIMEOUT, keyframe_paths, turbo), daemon=True)
        # The flag goes up before start(): a lane that dies this second could run the
        # watcher's finally before an assignment placed after start() lands, and a
        # thread that never started must leave the flag down so this call's own
        # finally releases (an OS that cannot start threads is the outer except's 502).
        handed_over[0] = True
        try:
            watcher.start()
        except Exception:
            handed_over[0] = False
            raise
        return 504, {"error": VIDEO_STILL_RUNNING, "video_id": vid, "seed": fields["seed"],
                     "seconds": round(time.time() - t0, 2)}
    except Exception as e:                              # noqa: BLE001 (isolated route)
        if _run_over(_video_life(), life0):
            return _video_cut(t0)
        if life0[0] in ("active", "activating"):
            # Up and silent for the minute: still in its warm-up (three warm-up requests,
            # about 10 min after the load) or busy. The only advice here was to start a
            # lane that was already running (measured 2026-09-29: an 80 s wait, then that).
            return 503, {"error": f"the video lane is running but did not answer within a minute "
                                  f"({type(e).__name__}): it is still warming up (three warm-up "
                                  f"requests, about 10 min after it loads) or busy. Try again when "
                                  f"the Video tab says it is ready; if the lane took this call after "
                                  f"all, it runs, and the next call waits for it",
                         "seconds": round(time.time() - t0, 2)}
        return 502, {"error": f"the video lane did not answer ({type(e).__name__}). "
                              f"Load MiniMax-H3 from the Lanes view to start it "
                              f"(or ./switch-model.sh video)",
                     "seconds": round(time.time() - t0, 2)}
    finally:
        # On a hand-off the keyframes stay: a queued job still holds their file://
        # URIs, and the watcher removes them when the lane is done with the video.
        # A cockpit killed before that moment leaves them behind; the boot sweep
        # removes what belongs to no call.
        if not handed_over[0]:
            for path in keyframe_paths:
                try:
                    os.unlink(path)
                except (OSError, NameError):
                    pass
            if turbo:
                # back to the base the lane starts on, for this cockpit's next call
                _video_turbo(False)
            VIDEO_LAST.clear()
            VIDEO_LOCK.release()


def video_content(vid: str) -> tuple[int, bytes, str]:
    """This video's bytes, downloaded from the lane on loopback. The route checked the
    session; the id is path-shaped and nothing else reaches the lane."""
    if not vid or not all(c.isalnum() or c in "-_" for c in vid):
        return 400, b"", ""
    try:
        req = urllib.request.Request(video_base() + f"/v1/videos/{vid}/content")
        with urllib.request.urlopen(req, timeout=300) as r:
            declared = r.headers.get("Content-Length")
            if declared is not None:
                try:
                    if int(declared) > VIDEO_CONTENT_MAX_BYTES:
                        return 413, b"", ""
                except ValueError:
                    pass
            data = r.read(VIDEO_CONTENT_MAX_BYTES + 1)
            if len(data) > VIDEO_CONTENT_MAX_BYTES:
                return 413, b"", ""
            return 200, data, r.headers.get("Content-Type", "video/mp4")
    except urllib.error.HTTPError as e:
        return _video_on_disk(vid) or (e.code, b"", "")
    except Exception:                                   # noqa: BLE001 (isolated route)
        return _video_on_disk(vid) or (502, b"", "")


def _video_outputs() -> Path | None:
    """Where the lane writes its videos (its unit's --output-path), None when no lane is installed."""
    lane = _video_lane_dir()
    return Path(lane) / "outputs" if lane else None


def _video_on_disk(vid: str) -> tuple[int, bytes, str] | None:
    """A video's bytes from the file the lane wrote, when the lane does not answer for it: its list lives in its memory,
    so after a Cancel (a restart of the lane) or another lane's Load, every video of the page answered 404 with its MP4
    still on the disk (found 2026-11-30). vid is already path-shaped (video_content)."""
    folder = _video_outputs()
    try:
        path = folder / f"{vid}.mp4" if folder else None
        if not path or not path.is_file() or path.stat().st_size > VIDEO_CONTENT_MAX_BYTES:
            return None
        return 200, path.read_bytes(), "video/mp4"
    except OSError:
        return None


def byte_range(spec: str, size: int):
    """The bytes a Range header asks of a body of that size (RFC 9110, 14): (first, last), () when none of them is there
    (a 416), None when the header is to be ignored, not being one byte range."""
    m = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", spec.strip(), re.ASCII)
    if not m or not (m[1] or m[2]) or (m[1] and m[2] and int(m[1]) > int(m[2])):
        return None
    if not m[1]:                                        # the last so many
        return (max(size - int(m[2]), 0), size - 1) if int(m[2]) and size else ()
    first, last = int(m[1]), int(m[2]) if m[2] else size - 1
    return (first, min(last, size - 1)) if first < size else ()


def job_flush_cache(job: Job):
    if llamacpp_serving():
        return False, [f"{llamacpp_lane_name()}'s llama.cpp has no cache flush route (nothing was flushed); "
                       "llama.cpp keeps and evicts its prompt cache by itself"], {"ok": False, "reason": "unsupported"}
    if kolibri_serving():
        return False, ["the Kolibri-1 lane's vLLM has no cache flush route (nothing was flushed); "
                       "vLLM evicts its prefix cache by itself"], {"ok": False, "reason": "unsupported"}
    if nemotron_serving():
        return False, [f"{b12x_lane_name()}'s vLLM has no cache flush route (nothing was flushed); "
                       "vLLM evicts its prefix cache by itself"], {"ok": False, "reason": "unsupported"}
    req = urllib.request.Request(ENGINE_BASE + "/flush_cache", method="POST", data=b"",
                                 headers={"Authorization": f"Bearer {api_key()}"})
    try:
        urllib.request.urlopen(req, timeout=8).read()
    except urllib.error.HTTPError as e:
        if e.code == 400:
            return False, ["the engine refused: requests are still running (nothing was flushed)"], {"ok": False, "reason": "busy"}
        raise
    return True, ["radix cache flushed: the next prompt starts from an empty pool"], {"ok": True}


def job_abort_all(job: Job):
    done = engine_abort_all(floor=False)
    if done.get("via") == "proxy":
        return True, [f"every in-flight generation stopped through the proxy: {done['stopped']} client(s) cut, "
                      "who see their connection end and retry"
                      + (", the others ended by SGLang's abort_all" if done.get("abort_all") else "")
                      + (f"; {done['finishing']} finished answer(s) left to go out whole"
                         if done.get("finishing") else "")
                      + (f" ({done['missed']})" if done.get("missed") else "")], {"ok": True, **done}
    return True, ["every in-flight generation aborted at the engine (clients see their stream end); "
                  + done.get("missed", "")], {"ok": True, **done}


def job_smoke(job: Job):
    model = served_model_name()
    job.append(f"canary through the proxy {PROXY_BASE}, model {model}, up to 2048 tokens")
    # 2048 tokens, not 200: a lane that reasons before its answer whatever enable_thinking says spends its budget there
    # first. The Inkling 2 Mini lane, whose template reads no enable_thinking, took up to 159 of the 200 on this very
    # prompt (three runs on the reference box, 2026-11-24): a longer thought was a "smoke FAILED" on a healthy lane
    # (code review of v1.59.0). A lane that answers at once stops after a few tokens all the same.
    body = json.dumps({"model": model, "max_tokens": 2048,
                       "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user",
                                     "content": "Reply with exactly: COCKPIT-SMOKE-OK"}]}).encode()
    try:
        key = proxy_bearer()
    except NoClientKey as e:
        return False, [f"smoke not run: {e}"], {"ok": False, "reason": "no client key"}
    # X-Alzeo-Here: this box's engine answers it, never the other box of a pair that serves the same model (v6.52)
    req = urllib.request.Request(PROXY_BASE + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json", "X-Alzeo-Here": "1",
                                  "Authorization": f"Bearer {key}"})
    t0 = time.time()
    out = json.loads(urllib.request.urlopen(req, timeout=280, **PROXY_TLS).read())
    txt = (out["choices"][0]["message"].get("content") or "").strip()
    ok = "SMOKE-OK" in txt
    return ok, [f"reply in {time.time() - t0:.1f} s: {txt[:120]!r}",
                "smoke OK: the proxy, the engine and the chat template all answer" if ok
                else "smoke FAILED: the engine answered but not with the expected marker"], \
        {"ok": ok, "reply": txt[:80], "seconds": round(time.time() - t0, 1)}


def job_diag_bundle(job: Job):
    import tarfile
    import tempfile
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = Path.home() / f"qwen38-diag-{ts}.tar.gz"
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        with STATE_LOCK:
            (tdp / "cockpit-state.json").write_text(json.dumps(STATE, default=str, indent=1))
        (tdp / "journal-flash.txt").write_text(run(["journalctl", "-u", "qwen38-flash.service", "-n", "400", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-sglang.txt").write_text(run(["journalctl", "-u", "qwen38-sglang.service", "-n", "200", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-keepalive.txt").write_text(run(["journalctl", "-u", "qwen38-keepalive.service", "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        # the image lane and the Agent tab's server have journals of their own, which the
        # bundle left out (found in review, 2026-09-24)
        (tdp / "journal-image.txt").write_text(run(["journalctl", "-u", IMAGE_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-video.txt").write_text(run(["journalctl", "-u", VIDEO_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-image-h3.txt").write_text(run(["journalctl", "-u", IMAGE_H3_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-kolibri.txt").write_text(run(["journalctl", "-u", KOLIBRI_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-nemotron.txt").write_text(run(["journalctl", "-u", NEMOTRON_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-nemotron-super.txt").write_text(run(["journalctl", "-u", NEMOTRON_SUPER_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-flash-local.txt").write_text(run(["journalctl", "-u", FLASH_LOCAL_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-ornith-122b.txt").write_text(run(["journalctl", "-u", ORNITH_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-flash-unsloth.txt").write_text(run(["journalctl", "-u", FLASH_UNSLOTH_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-transcribe.txt").write_text(run(["journalctl", "-u", TRANSCRIBE_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-embed.txt").write_text(run(["journalctl", "-u", EMBED_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-clipstral.txt").write_text(run(["journalctl", "-u", CLIPSTRAL_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-ocr.txt").write_text(run(["journalctl", "-u", OCR_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-lfm25.txt").write_text(run(["journalctl", "-u", LFM25_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-lfm3.txt").write_text(run(["journalctl", "-u", LFM3_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-inkling.txt").write_text(run(["journalctl", "-u", INKLING_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-qwen4-35b.txt").write_text(run(["journalctl", "-u", QWEN4_35B_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        # the speech lane's too (v1.58.0): units.txt said it failed, and the bundle did not hold why
        (tdp / "journal-speech.txt").write_text(run(["journalctl", "-u", SPEECH_UNIT, "-n", "300", "--no-pager", "-o", "short-iso"], timeout=15))
        (tdp / "journal-opencode-web.txt").write_text(run(["journalctl", "-u", AGENT_UNIT, "-n", "200", "--no-pager", "-o", "short-iso"], timeout=15))
        for cont in CONTAINERS:
            (tdp / f"docker-{cont}.txt").write_text(run(["docker", "logs", "--tail", "600", cont], timeout=15, merge_err=True))
        (tdp / "nvidia-smi.txt").write_text(run(["nvidia-smi"], timeout=10))
        (tdp / "system.txt").write_text(run(["uname", "-a"]) + run(["free", "-g"]) + run(["df", "-h", str(Path.home())]) + run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}} {{.Size}} {{.ID}}"], timeout=10))
        (tdp / "units.txt").write_text("".join(run(["systemctl", "show", u, "--no-pager"], timeout=5) + "\n" for u in JOURNAL_UNITS))
        try:
            # the Kolibri and Nemotron lanes' facts are their own: SGLang's route was a 404 there (review, 2026-10-14)
            try:
                info = (kolibri_engine_info() if kolibri_serving() else nemotron_engine_info() if nemotron_serving()
                        else llamacpp_engine_info() if llamacpp_serving() else engine_server_info(timeout=6))
            except Exception as e:  # noqa: BLE001
                if not vllm_answered("info", e):
                    raise
                info = vllm_engine_info()
            for f in MASKED_FIELDS:
                info.pop(f, None)
            (tdp / "server-info.json").write_text(json.dumps(info, default=str, indent=1))
        except Exception as e:  # noqa: BLE001
            (tdp / "server-info.json").write_text(json.dumps({"error": str(e)[:200]}))
        launch = CONFIG_DIR / "launch-flash.sh"
        if launch.exists():
            txt = re.sub(r'--api-key "\$\(cat [^)]*\)"', '--api-key <masked>', launch.read_text())
            (tdp / "launch-flash.sh").write_text(txt)
        # scrub the key VALUE everywhere: SGLang prints api_key=... in its
        # ServerArgs banner, which lands in docker logs and the journal
        key = api_key()
        for f in tdp.iterdir():
            txt = f.read_text(errors="replace")
            if key and key in txt:
                f.write_text(txt.replace(key, "<masked>"))
        with tarfile.open(out, "w:gz") as tar:
            for f in sorted(tdp.iterdir()):
                tar.add(f, arcname=f"qwen38-diag-{ts}/{f.name}")
    size = out.stat().st_size
    add_event("action", f"diagnostics bundle written: {out.name}")
    return True, [f"bundle written: {out} ({size / 1024:.0f} KB, API key masked)"], \
        {"ok": True, "path": str(out), "bytes": size}


def job_delete_strays(job: Job):
    """Every stray revision the scan offers to delete, scanned again now: a revision of a
    managed repo, in a cache a lane reads, that no pin, no installed unit or launcher and no
    ref names (registry_snapshot and registry.deletion_plan). For each, the blobs only it
    links to, then its snapshot folder (the links, never what they point at), planned again
    just before; what the scan keeps is said, with why."""
    reg = registry_snapshot(max_age=0.0)
    lines, freed, gone = [], 0, 0
    for m in reg.get("models", []):
        for r in m["revisions"]:
            d = r.get("delete")
            if not d:
                continue
            if "refused" in d:
                lines.append(f"kept {m['repo_id']} {r['rev'][:10]}: {d['refused']}")
                continue
            plan = rg.deletion_plan(Path(m["cache"]) / "hub" / ("models--" + m["repo_id"].replace("/", "--")),
                                    r["rev"])
            if "refused" in plan:
                lines.append(f"kept {m['repo_id']} {r['rev'][:10]}: {plan['refused']}")
                continue
            for blob in plan["blobs"]:
                try:
                    os.unlink(blob)
                except FileNotFoundError:
                    pass
            shutil.rmtree(plan["snapshot"])
            freed += plan["bytes"]
            gone += 1
            lines.append(f"deleted {m['repo_id']} {r['rev'][:10]}: {len(plan['blobs'])} blobs, "
                         f"{plan['bytes'] / 2**30:.2f} GiB")
            audit({"kind": "revision_deleted", "repo": m["repo_id"], "rev": r["rev"], "cache": m["cache"],
                   "blobs": len(plan["blobs"]), "bytes": plan["bytes"]})
    with REGISTRY_LOCK:
        REGISTRY_CACHE.update(ts=0.0, data=None)
    if gone or not reg.get("partial"):
        lines.append(f"{gone} stray revision{'s' if gone != 1 else ''} deleted, {freed / 2**30:.2f} GiB freed"
                     if gone else "no stray revision to delete")
    if reg.get("partial"):
        # not "the disk is clean": a scan that missed anything deletes nothing
        lines.append("this scan missed something (" + ", ".join(reg["partial"][:3]) + "): nothing was deleted; scan "
                     "again once the clone is whole")
    return True, lines, {"ok": True, "deleted": gone, "bytes": freed}


# ---- Library's Delete of a whole repository (Hasan, 2026-11-16: decisions 1402 and 1404) --------------------------
# Any repository of a cache the lanes read, a lane's checkpoint, a drafter or another model: what it frees on which
# disk, whether the Hub still serves it as it is here, what keeps reading it. A lane whose checkpoint goes is "not
# downloaded" in Library, and its next Load downloads it again (decision 1404: weights come at a Load, or a Download).
HUB_TIMEOUT_S = 20.0
PROC = Path("/proc")     # the processes repo_readers reads (a test gives its own)


def _repo_dir(cache: str, repo_id: str) -> Path:
    return Path(cache) / "hub" / ("models--" + repo_id.replace("/", "--"))


# What other work on the box keeps (decision 1414 of Hasan, 2026-11-17): CONFIG_DIR/library-keep, one repository
# (owner/name) or image (a name, a digest reference, an id) per line, then "# who uses it". Any project of the box writes
# its own lines: the GTA session's gta-vlm serves RadixArk's 27B, its draft and the 27B lane's image even when no lane
# of this stack loads them. Library shows them kept, with no Delete, and the server refuses their Delete.
def library_keep() -> dict:
    """{name: who keeps it} of CONFIG_DIR/library-keep; empty when there is none."""
    try:
        text = (CONFIG_DIR / "library-keep").read_text(errors="replace")
    except OSError:
        return {}
    out = {}
    for ln in text.splitlines():
        name, _, why = ln.partition("#")
        if name.strip():
            out[name.strip()] = why.strip() or "listed in library-keep"
    return out


def kept_for(names, image_id: str | None = None, keep: dict | None = None) -> str | None:
    """Who keeps one of these names (a repository's, or an image's names), or this image id, by library-keep: a name
    whole, a digest reference by 12 hexadecimal characters of its digest or more, an id by 12 or more."""
    keep = library_keep() if keep is None else keep
    for k, why in keep.items():
        if k in names:
            return why
        if "@sha256:" in k and len(k.split("@sha256:", 1)[1]) >= 12 and any(n.startswith(k) for n in names):
            return why
        hexid = (image_id or "").split(":")[-1]
        kk = k.split(":", 1)[1] if k.startswith("sha256:") else k
        if hexid and re.fullmatch(r"[0-9a-f]{12,64}", kk) and (hexid.startswith(kk) or kk.startswith(hexid)):
            return why
    return None


def scanned_repos() -> dict:
    """{(cache, repo_id)} of the last scan, managed or not: what a Delete may name."""
    reg = registry_snapshot()
    return {(m["cache"], m["repo_id"]) for m in reg.get("models", []) + reg.get("other_models", [])}


class _Scanned(list):
    """A closed set of a parameter, read from the last scan when a value is checked: the repositories it listed, or
    the caches the lanes read. Listed empty by /api/actions, as the set is the scan's."""

    def __init__(self, read):
        super().__init__()
        self._read = read

    def __contains__(self, value):
        try:
            return isinstance(value, str) and value in self._read()
        except Exception:  # noqa: BLE001 (a scan that fails accepts nothing)
            return False


def names_in(text: str, name: str) -> bool:
    """Whether a text names a repository, a folder or an image whole, not as the start of a longer one: Qwen/Qwen3.8-27B
    is not named by a unit that serves Qwen/Qwen3.8-27B-FP8 (code review of v1.51.0)."""
    return re.search(r"(?<![A-Za-z0-9._-])" + re.escape(name) + r"(?![A-Za-z0-9._-])", text) is not None


def processes_reading(match) -> list[str]:
    """The processes this user may read whose command line, open files or mapped files match (match(text) for the
    command line, match(path) for each file): a checkpoint loaded by mmap keeps no file open, only its mapping (code
    review of v1.51.0). An engine in its container runs as root, whose files this user may not read: its unit and its
    container say it."""
    out, me = [], os.getpid()
    for proc in PROC.iterdir():
        if not proc.name.isdigit() or int(proc.name) == me:
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        hit = match(cmd)
        if not hit:
            try:
                hit = any(match(os.readlink(fd)) for fd in (proc / "fd").iterdir())
            except OSError:
                pass
        if not hit:
            try:
                with open(proc / "maps", encoding="utf-8", errors="replace") as f:
                    hit = any(len(parts) == 6 and match(parts[5].strip()) for parts in (ln.split(None, 5) for ln in f))
            except OSError:
                pass
        if hit:
            out.append(f"process {proc.name} ({cmd.split(' ', 1)[0].rsplit('/', 1)[-1][:40]})")
    return out


def units_running(units) -> list[str]:
    """Those of these units that run or start, said. A unit systemd does not answer for is among them: whether it runs is
    then not known, and what it reads stays (a hung systemd read as a stopped lane)."""
    out = []
    for u in units:
        state = run(["systemctl", "is-active", u]).strip()
        if state not in ("inactive", "failed", "unknown"):
            out.append(f"{u}, which serves or starts" if state else f"{u} (systemd did not say whether it runs)")
    return out


# docker ran to no end (a hung daemon, a timeout): whether a container reads a path is then not known, and a Delete
# keeps it. A docker that answered with an error (its daemon down: no container runs) is not this case.
DOCKER_SILENT = "docker, which did not answer (whether a container uses it is not known)"


def docker_unanswered(ran) -> bool:
    return not answered(ran) and getattr(ran, "rc", None) is None


def repo_readers(repo_id: str, real: str | None = None, shared=()) -> list[str]:
    """Who reads a repository now, each said once: a lane unit active or starting that names it; a running
    container whose command, arguments or environment name it (another project's too: the GTA session's gta-vlm
    serves RadixArk's 27B from this cache, 2026-11-17); a process whose command line names it, or that holds or maps
    one of its files: by its folder's name, by its real folder when the cache links it from another disk, or by a
    blob of the shared store the Delete would remove (a mapping shows the file it reached)."""
    folder = "models--" + repo_id.replace("/", "--")
    names = {os.path.basename(s) for s in shared}

    def named(text):
        return names_in(text, repo_id) or names_in(text, folder)

    def match(s):
        return named(s) or bool(real and (s == real or s.startswith(real + "/"))) or os.path.basename(s) in names
    out = []
    for unit in UNITS:
        path = UNIT_DIR / unit
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if named(text):
            out += units_running([unit])
    ps = run(["docker", "ps", "-q", "--no-trunc"], timeout=10)
    if docker_unanswered(ps):
        out.append(DOCKER_SILENT)
    ids = ps.split()
    if ids:
        ins = run(["docker", "inspect", "--format",
                   "{{.Name}} {{json .Config.Cmd}} {{json .Args}} {{json .Config.Env}}", *ids], timeout=10)
        if docker_unanswered(ins):
            out.append(DOCKER_SILENT)
        for ln in ins.splitlines():
            if named(ln):
                out.append(f"the container {ln.split(' ', 1)[0].lstrip('/')}")
    out += processes_reading(match)
    return list(dict.fromkeys(out))


def containers_mounting(paths) -> list[str]:
    """The running containers that mount one of the given host paths, another project's too: a bind shows in
    .Mounts whatever the container's user may read of /proc (its fd and maps are root's), the folder mounted whole
    or one under it. A Delete under a mounted folder reaches the container."""
    reals = [os.path.realpath(p) for p in paths]

    def mounted(src):
        src = os.path.realpath(src)
        return any(src == r or src.startswith(r + "/") or r.startswith(src + "/") for r in reals)

    out = []
    ps = run(["docker", "ps", "-q", "--no-trunc"], timeout=10)
    if docker_unanswered(ps):
        return [DOCKER_SILENT]
    ids = ps.split()
    if not ids:
        return out
    ins = run(["docker", "inspect", "--format", "{{.Name}} {{json .Mounts}}", *ids], timeout=10)
    if docker_unanswered(ins):
        return [DOCKER_SILENT]
    for ln in ins.splitlines():
        name, _, mounts = ln.partition(" ")
        try:
            srcs = [m.get("Source") for m in json.loads(mounts) if isinstance(m, dict)]
        except ValueError:
            continue
        if any(s and mounted(s) for s in srcs):
            out.append(f"the container {name.lstrip('/')}")
    return out


def repo_keep(repo_id: str, reg: dict) -> tuple[list, list]:
    """The part of a repository a lane loads alone, kept by its Delete while that lane's checkpoint is whole here:
    MiniMax-H3's text_encoder/, which MiniMax-H3-Image loads (the cleanup of 2026-11-16 kept it by hand). (patterns,
    why)"""
    whole = {t["target"] for t in reg.get("targets", []) if t.get("state") == "complete"}
    keep, why = [], []
    for t, dvar in TARGET_DRAFT_PIN.items():
        allow = TARGET_DRAFT_ALLOW.get(t)
        if allow and rg.PIN_MODELS.get(dvar) == repo_id and rg.PIN_MODELS.get(TARGET_PIN[t]) != repo_id and t in whole:
            keep += [p for p in allow if p not in keep]
            why.append(f"{', '.join(allow)}, which the {t} lane loads")
    return keep, why


def repo_reloads(repo_id: str) -> list[str]:
    """The installed targets whose next Load downloads this repository again: its checkpoint, or its drafter's."""
    out = []
    for t, var in TARGET_PIN.items():
        if repo_id in (rg.PIN_MODELS.get(var), rg.PIN_MODELS.get(TARGET_DRAFT_PIN.get(t, ""))) and target_unit(t).exists():
            out.append(t)
    return list(dict.fromkeys(out))


def hub_verdict(repo_id: str, snap: Path) -> dict:
    """registry.upstream_verdict of one cached revision against the Hub's file list for it, or {"error": why}: a
    revision the Hub no longer has, a gated or vanished repository, no network."""
    try:
        j = _get_json(f"https://huggingface.co/api/models/{repo_id}/revision/{snap.name}?blobs=true",
                      timeout=HUB_TIMEOUT_S)
    except urllib.error.HTTPError as e:
        return {"error": {401: "the Hub asks for a login to list it (gated or private)",
                          403: "the Hub asks for a login to list it (gated or private)",
                          404: "the Hub no longer has this revision"}.get(e.code, f"the Hub answered {e.code}")}
    except Exception as e:  # noqa: BLE001
        return {"error": f"the Hub could not be asked: {str(e)[:80]}"}
    return rg.upstream_verdict(snap, j.get("siblings") or [])


def repo_delete_plan(cache: str, repo_id: str, hub: bool = True) -> dict:
    """What Library's Delete of one repository does, as the page shows it before and the job does it after: the
    bytes it frees on which disk, what it keeps and why, who reads it now (each a refusal), the installed lanes whose
    next Load downloads it again, and for each cached revision whether the Hub still serves it as it is here."""
    reg = registry_snapshot(max_age=0.0)
    if (cache, repo_id) not in {(m["cache"], m["repo_id"]) for m in reg.get("models", []) + reg.get("other_models", [])}:
        return {"refused": "not a repository of the caches the lanes read"}
    if reg.get("partial"):
        # a scan that missed anything concludes nothing here either: without a pin read, the part a lane loads alone
        # (MiniMax-H3's text_encoder/, which MiniMax-H3-Image reads) would read as deletable, as job_delete_strays
        # refuses too (revue of v1.51.0, 2026-11-19)
        return {"refused": "this scan missed something (" + ", ".join(reg["partial"][:3]) + "): nothing is deleted "
                           "until a scan reads the clone whole"}
    who = kept_for([repo_id])
    if who:
        return {"refused": f"kept for {who} (library-keep)"}
    d = _repo_dir(cache, repo_id)
    keep, why = repo_keep(repo_id, reg)
    plan = rg.repo_deletion_plan(d, keep or None)
    if "refused" in plan:
        return plan
    out = {"repo": repo_id, "cache": cache, "plan": plan, "bytes": plan["bytes"], "mount": plan["mount"],
           "kept_bytes": plan["kept_bytes"], "kept_why": why,
           "readers": repo_readers(repo_id, os.path.realpath(d), plan["shared"]),
           "reloads": repo_reloads(repo_id), "revisions": []}
    snaps = d / "snapshots"
    snaps = sorted(snaps.iterdir()) if snaps.is_dir() else []
    # the Hub asked for each revision at once: one after the other, a slow Hub held the page's "Checking..." up to
    # 20 s a revision (code review of v1.51.0)
    verdicts = [{}] * len(snaps)
    if hub and snaps:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(snaps))) as ex:
            verdicts = list(ex.map(lambda s: hub_verdict(repo_id, s), snaps))
    out["revisions"] = [{"rev": s.name, **v} for s, v in zip(snaps, verdicts)]
    out["identical"] = bool(out["revisions"]) and all(r.get("identical") for r in out["revisions"])
    return out


def disk_free(path) -> int:
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize
    except OSError:
        return -1


def job_delete_repo(job: Job):
    """Library's Delete of one repository, planned again now: refused while anything reads it, and, when the Hub does
    not serve every cached revision as it is here, unless the page said the loss was seen (lose=yes). Then the plan,
    and the disk's free space before and after."""
    p = job.params
    plan = repo_delete_plan(p["cache"], p["repo"])
    if "refused" in plan:
        return False, [f"kept {p['repo']}: {plan['refused']}"], {"ok": False}
    if plan["readers"]:
        return False, [f"kept {p['repo']}: read now by " + "; ".join(plan["readers"])], {"ok": False}
    if not plan["identical"] and p["lose"] != "yes":
        why = "; ".join(f"{r['rev'][:10]}: " + (r.get("error") or ", ".join(
            (r.get("differs") or []) + (r.get("absent") or []) + (r.get("unverified") or []))[:200])
            for r in plan["revisions"] if not r.get("identical")) or "no revision to compare"
        return False, [f"kept {p['repo']}: the Hub does not serve it as it is here ({why}); its Delete says so and "
                       "asks again"], {"ok": False}
    # the readers were read before the Hub's verdicts (up to 20 s a batch of four): read again just before anything
    # goes, a lane started in between must not lose what it loads (revue of v1.51.0, 2026-11-19)
    readers = repo_readers(p["repo"], os.path.realpath(_repo_dir(p["cache"], p["repo"])), plan["plan"]["shared"])
    if readers:
        return False, [f"kept {p['repo']}: read now by " + "; ".join(readers)], {"ok": False}
    # each disk it touches: the repository's folder can be on one, the cache's shared store on another (code review
    # of v1.51.0)
    mounts = list(dict.fromkeys([plan["mount"]] + [rg.mount_of(os.path.dirname(s)) for s in plan["plan"]["shared"]]))
    before = {m: disk_free(m) for m in mounts}
    rg.apply_repo_deletion(plan["plan"])
    after = {m: disk_free(m) for m in mounts}
    with REGISTRY_LOCK:
        REGISTRY_CACHE.update(ts=0.0, data=None)
    # a disk whose statvfs failed is in no total: never a "-2.0 GB more free" (revue of v1.51.0, 2026-11-19)
    read_disks = [m for m in mounts if before[m] >= 0 and after[m] >= 0]
    freed = sum(after[m] - before[m] for m in read_disks)
    lines = [f"deleted {p['repo']} from {p['cache']}: {plan['bytes'] / 1e9:.2f} GB planned, "
             + (", ".join(f"{(after[m] - before[m]) / 1e9:.2f} GB more free on {m} ({after[m] / 2**30:.0f} GiB free)"
                          for m in read_disks)
                or "its disk could not be read, what it freed is not said")]
    if plan["kept_why"]:
        lines.append(f"kept {plan['kept_bytes'] / 1e9:.2f} GB of it: " + "; ".join(plan["kept_why"]))
    if plan["reloads"]:
        lines.append("the next Load of " + ", ".join(plan["reloads"]) + " downloads it again")
    audit({"kind": "repo_deleted", "repo": p["repo"], "cache": p["cache"], "bytes": plan["bytes"],
           "freed": freed, "lose": p["lose"], "identical": plan["identical"]})
    return True, lines, {"ok": True, "bytes": plan["bytes"], "freed": freed}


# ---- Library's Delete of an engine image ---------------------------------------------------------------------------
# An image of this stack (registry.ENGINE_IMAGE_RE, or a lane's local tag qwen38-pinned:<lane>-<12 hex>, lanes.sh), with
# every name it has here: two lanes can run one image (Qwen3.8 Flash-Next FP4-Local and Ornith), and docker rmi of one
# name only takes that name away. What it frees is what docker counts as its own (system df's unique size: the layers
# no other image has; 194 GB were announced for the cleanup of 2026-11-16 and 153.5 freed, by adding sizes shared).
IMAGE_BUILT_HERE = ("qwen38-kolibri:", "qwen38-nemotron:")


def image_plan(image: str, registry_check: bool = True) -> dict:
    """What Library's Delete of one engine image does: its names here, the bytes only it holds, the containers that
    start from it (each a refusal, a stopped one too: docker keeps its layers), the lane units that run it (one that
    serves is a refusal; the others' next Load pulls or builds it again), and whether the registry still serves each
    of its digests, or its lane builds it here."""
    line = run(["docker", "image", "inspect", "--format", "{{.Id}}|{{json .RepoTags}}|{{json .RepoDigests}}", image],
               timeout=10).strip()
    if line.count("|") != 2:
        return {"refused": "no such image on this box"}
    full, tags, digests = line.split("|")
    try:
        tags, digests = json.loads(tags) or [], json.loads(digests) or []
    except ValueError:
        return {"refused": "docker did not say its names"}
    names = tags + digests
    if not any(rg.ENGINE_IMAGE_RE.match(n) or n.startswith("qwen38-pinned:") for n in names):
        return {"refused": "not an engine image of this stack"}
    who = kept_for(names, full)
    if who:
        return {"refused": f"kept for {who} (library-keep)"}
    out = {"image": image, "id": full, "names": names, "bytes": None, "containers": [], "units": [], "reloads": [],
           "registry": []}
    out["containers"] = [ln for ln in run(["docker", "ps", "-a", "--filter", f"ancestor={full}", "--format",
                                           "{{.Names}} ({{.State}})"], timeout=10).splitlines() if ln.strip()]
    hexes = {d.split("@sha256:", 1)[1] for d in digests if "@sha256:" in d}
    for unit in UNITS:
        try:
            text = (UNIT_DIR / unit).read_text(errors="replace")
        except OSError:
            continue
        if any(n in text for n in names) or any(h in text for h in hexes):
            running = units_running([unit])
            out["units"] += running
            if not running:
                out["reloads"].append(unit)
    try:
        for r in json.loads(run(["docker", "system", "df", "-v", "--format", "{{json .Images}}"], timeout=180) or "[]"):
            if r.get("ID") == full:
                out["bytes"] = rg.parse_docker_size(r.get("UniqueSize", ""))
                break
    except ValueError:
        pass
    built = [n for n in tags if n.startswith(IMAGE_BUILT_HERE)]
    if built:
        out["registry"].append({"name": built[0], "served": True, "how": "built here by its lane's preparation"})
    elif registry_check:
        for d in digests:
            ok = answered(run(["docker", "buildx", "imagetools", "inspect", "--format", "{{json .Manifest.Digest}}", d],
                              timeout=60))
            out["registry"].append({"name": d, "served": bool(ok)})
    out["obtainable"] = any(r["served"] for r in out["registry"])
    out["mount"] = rg.mount_of(run(["docker", "info", "--format", "{{.DockerRootDir}}"], timeout=10).strip() or "/")
    return out


def engine_image_ids() -> set:
    """The ids of the engine images the last scan listed (Library's images): what an image's Delete may name."""
    return {i["id"] for i in registry_snapshot().get("images", [])}


def job_delete_image(job: Job):
    """Library's Delete of one engine image, planned again now: refused while a container starts from it or a lane
    that runs it serves; refused when no registry serves it and no lane builds it, unless the page said so and that
    was confirmed (lose=yes). Then docker rmi of each of its names (never -f), and the disk's free space after."""
    p = job.params
    plan = image_plan(p["image"])
    if "refused" in plan:
        return False, [f"kept {p['image']}: {plan['refused']}"], {"ok": False}
    if plan["containers"] or plan["units"]:
        return False, [f"kept {p['image']}: used by " + "; ".join(plan["units"] + [f"the container {c}" for c in
                                                                                   plan["containers"]])], {"ok": False}
    if not plan["obtainable"] and p["lose"] != "yes":
        return False, [f"kept {p['image']}: no registry serves it now and no lane builds it; its Delete says so and "
                       "asks again"], {"ok": False}
    before = disk_free(plan["mount"])
    # one name at a time: untagging an image's last tag takes its digest references with it, and a docker rmi that
    # named them too ended in "No such image" with the image gone (code review of v1.51.0). Done when it is gone.
    lines = []
    for name in plan["names"]:
        lines += [ln for ln in str(run(["docker", "rmi", name], timeout=600, merge_err=True)).splitlines() if ln.strip()]
    check = run(["docker", "image", "inspect", "--format", "{{.Id}}", plan["id"]], timeout=10)
    if not answered(check) and getattr(check, "rc", None) is None:
        # docker did not answer (daemon down, a timeout): never read as "the image is gone", and no audit says so
        # (revue of v1.51.0, 2026-11-19)
        return False, lines[-12:] + ["docker did not answer after the rmi: the image is not confirmed deleted, "
                                     "nothing was audited"], {"ok": False}
    gone = not answered(check)
    after = disk_free(plan["mount"])
    with REGISTRY_LOCK:
        REGISTRY_CACHE.update(ts=0.0, data=None)
    lines = lines[-12:]
    # a disk whose statvfs failed is in no total: never a "-2.0 GB more free" (revue of v1.51.0, 2026-11-19)
    freed = after - before if before >= 0 and after >= 0 else None
    said = (f"{freed / 1e9:.2f} GB more free on {plan['mount']} ({after / 2**30:.0f} GiB free)" if freed is not None
            else "its disk could not be read, what it freed is not said")
    if not gone:
        return False, lines + [f"the image is still here after docker rmi of each of its names: {said}"], {"ok": False}
    lines.append(f"deleted the image {plan['id'][7:19]} ({', '.join(plan['names'])}): {said}")
    if plan["reloads"]:
        lines.append("the next Load of " + ", ".join(u.replace(".service", "") for u in plan["reloads"])
                     + " pulls or builds it again")
    audit({"kind": "image_deleted", "id": plan["id"], "names": plan["names"], "bytes": plan["bytes"],
           "freed": freed, "lose": p["lose"]})
    return True, lines, {"ok": True, "bytes": plan["bytes"], "freed": freed}


ACTIONS["delete_image"] = {
    "danger": "medium",
    "params": {"image": _Scanned(lambda: engine_image_ids()), "lose": ["no", "yes"]},
    "argv": None,
    "timeout": 900,
}


# ---- Library's Delete of a lane's runtime, of the flash lanes' tables, or of the diffusion runtime's caches ------------
# The image, MiniMax-H3-Image and video lanes run a venv of their own (8 to 17 GiB), built as the user at their first Load
# (prepare-lane.sh); the diffusion runtime writes two caches at its first start, outside the lanes' folders (lanes.sh,
# video_first_start_caches: 30 GB on the reference box, 2026-11-17). Deleted, the runtime is "not prepared" and the
# lane's next Load builds it again (lane_prepared); the caches are written again at the next start, which takes longer.
# Only what the lane's installer put there goes, as uninstall.sh removes it: the folder (IMAGE_LANE_DIR and the
# others) can be shared with other work, and removing the rest of it took that work with it (found in review,
# 2026-09-24; code review of v1.51.0). What a lane made stays: its outputs/ (the images and videos generated).
# The flash lanes' tables were the largest files Library did not list (discussion 78, 2026-11-30): the flash lane's
# (PLE, 47.7 GiB), which its launcher removes and writes again at each start, and the FP4-Local lane's copies of its own
# (32 GB), which its Load makes again when they are missing (lane_startable, then its switch's --stage).
# Two kinds are listed and not deleted here, each saying why. A lane's compile cache (~/.config/qwen38/<name>, 12 GB in all
# on the reference box) is written by its engine as root, in its container, in folders the cockpit's user may not empty:
# its row gives the command a terminal runs. The speech lane's models and runtime have no Load to bring them back.
RUNTIME_ENTRIES = ("venv", "sglang", "sglang-wheel", "sglang-source", "runtime-changed")
# each compile cache with the unit whose engine writes it (a test holds them to the folders the units mount)
COMPILE_CACHES = {"sglang-cache": "qwen38-sglang.service", "lfm25-cache": LFM25_UNIT, "inkling-cache": INKLING_UNIT,
                  "qwen4-35b-cache": QWEN4_35B_UNIT,
                  "kolibri-cache": KOLIBRI_UNIT, "nemotron-cache": NEMOTRON_UNIT, "nemotron-super-cache": NEMOTRON_SUPER_UNIT,
                  "flash-local-cache": FLASH_LOCAL_UNIT, "ornith-122b-cache": ORNITH_UNIT, "lfm3-cache": LFM3_UNIT,
                  "ocr-cache": OCR_UNIT}
COMPILE_CACHE_MIN = 100 * 2**20      # under it, a cache is no row: nothing to win
DIFFUSION_UNITS = ("qwen38-image.service", "qwen38-image-h3.service", "qwen38-video.service")
# each item in a job's line and in the feed (the page has its own names, base.js RUNTIME_NAME)
RUNTIME_LABEL = {"image": "image runtime", "image-h3": "image-h3 runtime", "video": "video runtime",
                 "diffusion-caches": "diffusion caches", "flash-table": "flash lane's PLE table",
                 "flash-local-table": "Qwen3.8 Flash-Next FP4-Local lane's copies of its n-gram table",
                 **{name: f"{'27b' if name == 'sglang-cache' else name[:-6]} lane's compile cache" for name in COMPILE_CACHES},
                 "speech": "speech lane's models and runtime"}
RUNTIME_ITEMS = tuple(RUNTIME_LABEL)
RUNTIME_DELETABLE = tuple(i for i in RUNTIME_ITEMS if i != "speech")
# what brings each back, said by its plan and by its job
RUNTIME_BACK = {i: f"The {i} lane's next Load builds it again, as the user (prepare-lane.sh). What the lane made, in its "
                   "outputs folder, stays." for i in ("image", "image-h3", "video")}
RUNTIME_BACK["diffusion-caches"] = ("The diffusion runtime writes them again at the next start of an image or video lane, "
                                    "which then takes longer.")
RUNTIME_BACK["flash-table"] = ("The flash lane removes it and writes it again at each of its starts: the next one takes no "
                               "longer, and needs that room free again on this disk.")
RUNTIME_BACK["flash-local-table"] = ("The Qwen3.8 Flash-Next FP4-Local lane's next Load copies them again from its "
                                     "checkpoint, each checked by its sha256. Until then the lane does not start.")
RUNTIME_BACK.update({name: "Its engine builds it again at the lane's next start, which then takes longer, as its first did."
                     for name in COMPILE_CACHES})
# the items without which their lane does not start, until its Load: said when that lane starts with the box
RUNTIME_STOPS_ITS_LANE = ("image", "image-h3", "video", "flash-local-table")
# a process that works on an item whatever its command line names: the tool that makes the copies, whose default folder
# is in none of its arguments
RUNTIME_WORKER = {"flash-local-table": re.compile(r"/ple-table\.py(?=\s|$)")}
TABLE_COPIES = ".qwen38-ple-copies"     # ple-table.py's list of the copies it keeps in a folder, one name a line


def folders_once(dirs) -> list:
    """These folders, each once by where it really is (a home with a trailing slash, a link), in their order."""
    out: dict = {}
    for d in dirs:
        if d:
            out.setdefault(os.path.realpath(d), Path(d))
    return list(out.values())


def flash_table_files() -> list:
    """The flash lane's table: the files its launcher removes before each start (qwen38-flash-launch.sh.template), in the
    folder it mounts (PLE_DIR) and in the default one. Never another file there: PLE_DIR can be a person's own folder."""
    try:
        text = UNIT_PATHS["qwen38-flash.service"].read_text(errors="replace")
    except OSError:
        text = ""
    out: list = []
    for d in folders_once([*re.findall(r"-v\s+([^\s:]+):/ple(?=[\s:]|$)", text), Path.home() / "flashnext-ple"]):
        table = sorted(d.glob("ple_table_*.bin"))
        out += table + sorted(d.glob("ple_table_*.bin.complete")) if table else []
    return out


def flash_local_copies() -> list:
    """The FP4-Local lane's copies of its n-gram table, by the list ple-table.py keeps in their folder, the list last (cut
    short, a Delete leaves it naming what is left); none without one of them. The folders are those its installer's
    --uninstall reads: the one its unit mounts them from, the one chosen (FLASH_LOCAL_PLE_DIR, kept) and the default.
    Never another file there, whatever its name: the folder can be a person's own."""
    try:
        text = (UNIT_DIR / FLASH_LOCAL_UNIT).read_text(errors="replace")
    except OSError:
        text = ""
    try:
        chosen = (CONFIG_DIR / "flash-local-ple-dir").read_text(errors="replace").split("\n", 1)[0].strip()
    except OSError:
        chosen = ""
    dirs = [os.path.dirname(src) for src in
            re.findall(r"-v\s+(\S+?):/root/\.cache/huggingface/hub/\S+/blobs/[0-9a-f]{64}:ro", text)]
    out: list = []
    for d in folders_once([*dirs, chosen if chosen != "none" else "", Path.home() / "flash-local-ple"]):
        try:
            names = [n for n in dict.fromkeys((d / TABLE_COPIES).read_text().split()) if re.fullmatch(r"[0-9a-f]{64}", n)]
        except (OSError, UnicodeDecodeError):
            continue
        files = [f for n in names for f in (d / n, d / (n + ".part")) if f.is_file() and not f.is_symlink()]
        out += files + [d / TABLE_COPIES] if files else []
    return out


def compile_cache_entries(name: str) -> list:
    """What a lane's engine wrote in its compile cache: everything there but the folders its unit mounts, which the
    installer makes as this user and which stay (docker makes a missing one as root)."""
    top = CONFIG_DIR / name
    try:
        text = (UNIT_DIR / COMPILE_CACHES[name]).read_text(errors="replace")
    except OSError:
        text = ""
    mounted = {Path(s) for s in re.findall(rf"-v\s+({re.escape(str(top))}(?:/[^\s:]+)?):", text)}
    ours = {top} | {d for m in mounted for d in (m, *m.parents) if top in d.parents}
    out, stack = [], [top]
    while stack:
        try:
            entries = sorted(stack.pop().iterdir())
        except OSError:
            continue
        for e in entries:
            (stack if e in ours else out).append(e)
    return out


def speech_paths() -> list:
    """What the speech lane's installer put in its folder (install-speech.sh, SPEECH_LANE_DIR)."""
    d = Path.home() / ".local/share/qwen38-speech"
    try:
        m = re.search(r"^WorkingDirectory=(.+)$", (UNIT_DIR / SPEECH_UNIT).read_text(errors="replace"), re.M)
        d = Path(m.group(1).strip()) if m else d
    except OSError:
        pass
    return [d / "models", d / "venv", d / "llama.cpp"]


def runtime_refusal(item: str, paths) -> tuple:
    """(why Library does not delete an item, or None; the command a terminal deletes it with, or None)."""
    if item == "speech":
        return "this lane has no Load to bring them back: ./install-speech.sh does, as an update does", None
    folder = rg.unwritable(paths)
    if folder and item in COMPILE_CACHES:
        # what is not this user's, below the folders that are
        return ("its engine wrote it as root, in its container",
                f"sudo find {shlex.quote(str(CONFIG_DIR / item))} -mindepth 1 ! -user {pwd.getpwuid(os.getuid()).pw_name} -delete")
    return (f"this user may not change {folder} (another user's, root's?)" if folder else None), None


def runtime_what(item: str, paths) -> str:
    """What a Delete of item removes, as its sheet and its job say it: the paths, a table's files by their folder, or a
    cache by its own."""
    folders = ", ".join(dict.fromkeys(str(p.parent) for p in paths))
    if item in COMPILE_CACHES:
        return f"what its engine wrote in {CONFIG_DIR / item}"
    if item == "flash-table":
        return f"ple_table_*.bin in {folders}"
    if item == "flash-local-table":
        n = sum(1 for p in paths if re.fullmatch(r"[0-9a-f]{64}", p.name))
        return f"the {n} copies its {TABLE_COPIES} lists in {folders}"
    return ", ".join(str(p) for p in paths)


def runtime_paths(item: str) -> tuple[list, tuple]:
    """(the paths a Delete of item removes, the units that must not run meanwhile)."""
    if item == "diffusion-caches":
        home = Path.home()
        return [home / ".cache/sglang/diffusion/host_spill", home / ".cache/sgl_diffusion/decode_dtype_store"], DIFFUSION_UNITS
    if item == "flash-table":
        return flash_table_files(), ("qwen38-flash.service",)
    if item == "flash-local-table":
        return flash_local_copies(), (FLASH_LOCAL_UNIT,)
    if item in COMPILE_CACHES:
        return compile_cache_entries(item), (COMPILE_CACHES[item],)
    if item == "speech":
        return speech_paths(), (SPEECH_UNIT,)
    unit = {"image": IMAGE_UNIT_PATH, "image-h3": IMAGE_H3_UNIT_PATH, "video": VIDEO_UNIT_PATH}[item]
    d = Path.home() / ".local/share" / f"qwen38-{item}"
    try:
        m = re.search(r"^WorkingDirectory=(.+)$", unit.read_text(errors="replace"), re.M)
        d = Path(m.group(1).strip()) if m else d
    except OSError:
        pass
    return [d / e for e in RUNTIME_ENTRIES], (unit.name,)


def tree_bytes(paths) -> int:
    """The disk the paths hold (blocks, each inode once), links not followed."""
    seen, n = set(), 0
    for p in paths:
        stack = [p]
        while stack:
            q = stack.pop()
            try:
                st = os.lstat(q)
            except OSError:
                continue
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                n += st.st_blocks * 512
            if stat.S_ISDIR(st.st_mode):
                try:
                    stack += [os.path.join(q, e) for e in os.listdir(q)]
                except OSError:
                    pass
    return n


def bytes_by_mount(paths) -> dict:
    """{mount: bytes} of these paths, each on the disk it is on (a link: the link's, as only the link goes)."""
    out: dict = {}
    for p in paths:
        out.setdefault(rg.mount_of(p.parent if p.is_symlink() else p), []).append(p)
    return {mount: tree_bytes(ps) for mount, ps in out.items()}


def disk_rows(caches: list, runtimes: list) -> list[dict]:
    """Library's disks: each one a cache, Docker or a runtime lives on, its size and what is free, and what is there of
    the models (registry.hub_bytes: a shared blob once), of Docker's images (every project's, as docker system df
    counts them) and of the lanes' runtimes and caches."""
    disks: dict = {}

    def add(mount, key, n):
        if n:
            d = disks.setdefault(mount, {"mount": mount})
            d[key] = d.get(key, 0) + n
    for cache in caches:
        for mount, n in rg.hub_bytes(Path(cache) / "hub").items():
            add(mount, "models", n)
    root = run(["docker", "info", "--format", "{{.DockerRootDir}}"], timeout=10).strip()
    for ln in run(["docker", "system", "df", "--format", "{{json .}}"], timeout=30).splitlines():
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        if row.get("Type") == "Images" and root:
            add(rg.mount_of(root), "docker", rg.parse_docker_size(row.get("Size", "")) or 0)
    for r in runtimes:
        for mount, n in r["by_mount"].items():
            add(mount, "runtimes", n)
    for d in disks.values():
        try:
            st = os.statvfs(d["mount"])
            d["total"], d["free"] = st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize
        except OSError:
            pass
    return sorted(disks.values(), key=lambda d: d["mount"])


# The kinds of row uninstall.sh --list prints, for "What this repo installed" (GET /api/inventory). Nine were named of
# its twenty-one: the runtimes, the tables and the diffusion caches, what takes the most room after the weights, showed
# nowhere in a panel that says it is the inventory (found with discussion 78, 2026-11-30).
INVENTORY_KINDS = ("unit", "drop-ins", "sudoers", "wrapper", "runtime", "weights", "backup", "config", "record", "legacy",
                   "pair", "marker", "setting", "launcher", "kept", "opencode", "image", "ple-file", "table", "spill",
                   "cache")
# Library's runtimes and disks, apart from the registry's scan: they walk the venvs (hundreds of thousands of files,
# 1.75 s on the reference box) and ask docker, which every Delete's plan, rescanning the registry, did again under its
# lock (code review of v1.51.0). Read by Library's view only, kept STORAGE_TTL.
STORAGE_CACHE: dict = {"ts": 0.0, "data": None}
STORAGE_LOCK = threading.Lock()
STORAGE_TTL = 120.0


def storage_snapshot(max_age: float = STORAGE_TTL) -> dict:
    with STORAGE_LOCK:
        if STORAGE_CACHE["data"] is not None and time.time() - STORAGE_CACHE["ts"] < max_age:
            return STORAGE_CACHE["data"]
        rows = runtime_rows()
        data = {"runtimes": rows, "disks": disk_rows(lane_caches(), rows)}
        STORAGE_CACHE.update(ts=time.time(), data=data)
        return data


def registry_view(fresh: bool) -> dict:
    """Library's registry: the scan, and the runtimes and disks beside it."""
    data = dict(registry_snapshot(max_age=0.0 if fresh else 300.0))
    data.update(storage_snapshot(max_age=0.0 if fresh else STORAGE_TTL))
    # what library-keep keeps, said on its row: read now, as another project may have just written it
    keep = library_keep()
    for key in ("models", "other_models"):
        data[key] = [{**m, "keep": kept_for([m["repo_id"]], keep=keep)} for m in data.get(key, [])]
    data["images"] = [{**i, "keep": kept_for([i["ref"]], i.get("id"), keep=keep)} for i in data.get("images", [])]
    return data


def runtime_rows() -> list[dict]:
    """Library's runtimes, tables and caches, the largest first: each item's bytes and disk, for its table, and why it has
    no Delete for the kinds that have none (a venv's every folder is read by its plan, when its Delete is asked)."""
    rows = []
    for item in RUNTIME_ITEMS:
        paths = [p for p in runtime_paths(item)[0] if os.path.lexists(p)]
        disks = bytes_by_mount(paths)
        n = sum(disks.values())
        if not paths or (item in COMPILE_CACHES and n < COMPILE_CACHE_MIN):
            continue
        kept, command = runtime_refusal(item, paths) if item in COMPILE_CACHES or item not in RUNTIME_DELETABLE else (None, None)
        rows.append({"item": item, "bytes": n, "mount": ", ".join(disks), "by_mount": disks,
                     "paths": [str(p) for p in paths], "kept": kept, "command": command})
    return sorted(rows, key=lambda r: -r["bytes"])


def runtime_users(item: str, paths, units) -> tuple[list, list]:
    """What uses these paths of an item now, each a refusal: (the units that run and the processes that run from them or
    read them, a lane started by hand from its venv included (code review of v1.51.0); the containers that mount them,
    another project's too, whatever their user may read of /proc (revue of v1.51.0, 2026-11-19))."""
    under = [re.compile(re.escape(str(p)) + r"(?=/|\s|$)") for p in paths]
    under += [RUNTIME_WORKER[item]] if item in RUNTIME_WORKER else []
    return (units_running(units) + processes_reading(lambda s: any(u.search(s) for u in under)),
            containers_mounting(paths))


def runtime_plan(item: str) -> dict:
    """What Library's Delete of a runtime, a table or the caches does, as the page shows it before and the job does it after:
    what it removes and the bytes that frees on which disk, what uses it now (users, mounted: each a refusal), what
    brings it back, and the lanes that start with the box and would not without it (boot). {"refused": why} when this
    user may not remove it: a deletion that met a folder of root's half way would leave a runtime broken."""
    paths, units = runtime_paths(item)
    paths = [p for p in paths if os.path.lexists(p)]
    out = {"item": item, "paths": [str(p) for p in paths], "what": runtime_what(item, paths), "bytes": 0, "mount": "",
           "by_mount": {}, "users": [], "mounted": [], "back": RUNTIME_BACK[item], "boot": []}
    if not paths:
        return out
    out["users"], out["mounted"] = runtime_users(item, paths, units)
    why, command = runtime_refusal(item, paths)
    if why:
        out["refused"] = why + (f"; with the lane stopped, in a terminal: {command}" if command else "")
    disks = bytes_by_mount(paths)
    out.update(bytes=sum(disks.values()), mount=", ".join(disks), by_mount=disks)
    if item in RUNTIME_STOPS_ITS_LANE:
        out["boot"] = [u for u in units if run(["systemctl", "is-enabled", u]).strip() == "enabled"]
    return out


def runtime_kept(plan: dict) -> str | None:
    """Why a runtime_plan removes nothing, None when it may."""
    if plan["users"]:
        return "used by " + "; ".join(plan["users"])
    if plan["mounted"]:
        return "mounted by " + "; ".join(plan["mounted"])
    return plan.get("refused")


def job_delete_runtime(job: Job):
    """Library's Delete of a lane's runtime (its outputs/ kept), of a flash lane's table or of the diffusion runtime's
    caches, planned again now: refused while a lane that runs it serves or starts, a process reads it or a container
    mounts it."""
    item = job.params["item"]
    label = RUNTIME_LABEL[item]
    plan = runtime_plan(item)
    paths = [Path(p) for p in plan["paths"]]
    if not paths:
        return True, [f"nothing of the {label} is on this box"], {"ok": True, "bytes": 0}
    why = runtime_kept(plan)
    if not why:
        # read again just before anything goes: its size was counted in between (seconds for a venv), and a lane started
        # meanwhile must not lose what it loads, as a repository's Delete does it (revue of v1.51.0, 2026-11-19)
        plan["users"], plan["mounted"] = runtime_users(item, paths, runtime_paths(item)[1])
        why = runtime_kept(plan)
    if why:
        return False, [f"kept the {label}: {why}"], {"ok": False}
    size, mounts = plan["bytes"], list(plan["by_mount"])
    before = {m: disk_free(m) for m in mounts}
    for p in paths:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink(missing_ok=True)
    after = {m: disk_free(m) for m in mounts}
    # a disk whose statvfs failed is in no total: never a "-2.0 GB more free" (revue of v1.51.0, 2026-11-19)
    read_disks = [m for m in mounts if before[m] >= 0 and after[m] >= 0]
    freed = sum(after[m] - before[m] for m in read_disks) if read_disks else None
    audit({"kind": "runtime_deleted", "item": item, "paths": [str(p) for p in paths], "bytes": size,
           "freed": freed})
    said = (", ".join(f"{(after[m] - before[m]) / 1e9:.2f} GB more free on {m}" for m in read_disks)
            or "its disk could not be read, what it freed is not said")
    return True, [f"deleted {plan['what']}: {size / 1e9:.2f} GB counted, {said}", plan["back"]], \
        {"ok": True, "bytes": size}


# the lanes whose waiting unit the cockpit puts in place: the 27B's (its exact sudoers line from its fixed staging path)
# and the flash lane's launcher (the user's file). Their switch rewrites only the target; a lane beside them takes its
# new unit from its switch, which renders it and fetches its checkpoint (code review of v1.52.0)
PENDING_UNITS = ("qwen38-sglang.service", "qwen38-flash.service")
# and the lanes beside every lane, which no switch drives: their Load prepares what their new unit
# reads, then this puts that unit in place the same way, from its own fixed staging path by its exact sudoers line.
# They read their snapshot as it is, so they are none of PENDING_UNITS, whose checkpoint the pose patches (code review of
# v1.60.0: the action refused it, 400 "invalid unit", and the embeddings lane's Load stopped there)
ACTIONS["apply_pending"] = {
    "danger": "medium",
    "params": {"unit": list(PENDING_UNITS) + [EMBED_UNIT, CLIPSTRAL_UNIT, OCR_UNIT]},
    "argv": None,
    "timeout": 180,
}
ACTIONS["delete_runtime"] = {
    "danger": "medium",
    "params": {"item": list(RUNTIME_DELETABLE)},
    "argv": None,
    "timeout": 900,
}


# lose: "yes" once the page showed that the Hub does not serve it as it is here, and that was confirmed
ACTIONS["delete_repo"] = {
    "danger": "medium",
    "params": {"repo": _Scanned(lambda: {r for _c, r in scanned_repos()}), "cache": _Scanned(lambda: lane_caches()),
               "lose": ["no", "yes"]},
    "argv": None,
    "timeout": 1800,
}


def job_gpu_clock(job: Job):
    """Cap the GPU clock at one of the caps the cockpit offers, or lift the cap: the cap's exact argv
    (GPU_CLOCK_ARGV), then, once nvidia-smi has done it, the choice kept for the cockpit's next start
    (none: the file goes). A refusal changes nothing kept: the cap set before still holds. A call that did
    not answer changes nothing kept either, and the view says the cap in effect is not known. On a machine
    without nvidia-smi, None runs nothing and forgets the cap kept, which each start tried again in vain.
    The job's log names the command it ran, its exit code is the job's (1 when it ended 0 and the job failed
    after it, on the file the cap is kept in: its 0 is in the log), and the Machine view reads the outcome
    before the job is seen to end."""
    cap = job.params["cap"]
    if os.access(NVIDIA_SMI, os.X_OK):
        job.argv = list(GPU_CLOCK_ARGV[cap])     # named only when it runs: a log never shows a call not made
    ok, error, said, lines, rc = gpu_clock_run(cap)
    if error == "absent" and cap == "none":
        why = gpu_clock_keep("none")
        if why is None:
            ok, error, said = True, None, (f"this machine has no {NVIDIA_SMI}, so nothing was lifted: the cockpit "
                                           "forgot the cap it kept")
        else:
            said += f", and the cockpit could not forget the cap it kept ({why})"
    elif ok:
        # a cap its file already names is not written again: the start that has just read it rewrote it, and a write
        # refused there (a full disk) made a cap set and kept read as one that was not. None always removes the file,
        # one the cockpit cannot read included (the final review of v1.47.0, 2026-11-12)
        kept, _ = gpu_clock_kept()
        why = None if cap != "none" and kept == cap else gpu_clock_keep(cap)
        if why:
            # done, and not kept as asked: what holds now is said, and what the next start sets, read from the file,
            # which a failed write (a temp file, then a rename) or removal leaves as it was. Said from the change asked,
            # it was "nothing" of a file left whole, and a cap set again of a folder that names none (the final review
            # of v1.47.0, 2026-11-12)
            ok, error = False, "keep"
            if cap == "none" and kept != "none":
                said += (f", but the cockpit could not forget the cap it kept, {gpu_clock_mhz(kept)} ({why}): its next "
                         "start sets that cap again")
            elif cap == "none":
                said += f", but the cockpit could not remove its file ({why}), which names no cap: nothing sets one again then"
            elif kept != "none":
                # the cockpit's next start, a reboot or not, sets the cap its file still names over this one
                said += (f", but the cockpit could not keep it for its next start ({why}): it holds until that start, "
                         f"which sets {gpu_clock_mhz(kept)}, the cap its file still names")
            else:
                said += (f", but the cockpit could not keep it for its next start ({why}): it holds until the next "
                         "reboot, and nothing sets it again then")
    now = time.time()
    with GPU_CLOCK_LOCK:
        GPU_CLOCK.update(tried=cap, error=error, said=said)
        if ok or error == "keep":
            GPU_CLOCK.update({"set": cap, "at": now, "origin": job.origin})
    audit({"kind": "gpu_clock", "cap": cap, "argv": job.argv, "origin": job.origin, "ok": ok, "error": error})
    snap = collect_gpu()
    with STATE_LOCK:
        STATE["gpu"] = {"data": snap, "ts": time.time()}
    if error == "keep" and rc == 0:
        # the call ended 0 and the job failed after it, on its file: the job ends 1, and the call's 0 stays in its log.
        # Ended 0, the dock and the Logs view said "failed (exit code 0)" (the final review of v1.47.0, 2026-11-12)
        lines = lines + ["[cockpit] the call ended with exit code 0: what failed after it is the file the cockpit keeps "
                         "its cap in"]
        rc = 1
    return ok, lines + [said], {"ok": ok, "cap": cap, "error": error, "said": said, "rc": rc}


def gpu_clock_at_start():
    """The cap the cockpit keeps, set again: a reboot lost it, and this cockpit starts at boot. Nothing
    when none is kept, the factory clocks needing no call (a cap set by hand outside the cockpit is left
    alone). A job like every other, audited, in the dock and in the timeline; none can run before it, as
    this runs before the samplers start. The start code of the job, or None when there was nothing to set."""
    cap, _ = gpu_clock_kept()
    if cap == "none":
        return None
    try:
        code, out = start_action("gpu_clock", {"cap": cap}, origin="boot")
    except Exception as e:  # noqa: BLE001 (the cockpit starts whatever happens here: systemd would restart it forever)
        code, out = 500, {"error": f"{type(e).__name__}: {e}"}
    if code != 202:
        why = out.get("message") or out.get("error")
        # the job that sets it never ran, so nothing said how it ended: the view kept "being set" for good. Said as
        # a try that failed (the code review of v1.47.0, 2026-11-12)
        with GPU_CLOCK_LOCK:
            GPU_CLOCK.update(tried=cap, error="failed", said=f"the cockpit could not start the job that sets it again: {why}")
        add_event("error", f"the GPU clock cap kept by the cockpit ({gpu_clock_mhz(cap)}) could not be set "
                           f"again at its start: {why}")
    return code


JOB_FUNCS = {"flush_cache": job_flush_cache, "abort_all": job_abort_all,
             "smoke": job_smoke, "diag_bundle": job_diag_bundle,
             "delete_strays": job_delete_strays, "delete_repo": job_delete_repo,
             "delete_image": job_delete_image, "delete_runtime": job_delete_runtime, "apply_pending": job_apply_pending,
             "gpu_clock": job_gpu_clock}





def start_action(name: str, params: dict, origin: str = "ui") -> tuple[int, dict]:
    spec = ACTIONS.get(name)
    if not spec:
        return 404, {"error": "unknown action"}
    # The caller is the HTTP layer or the autoheal, so the shape is checked here
    # too: a JSON list or scalar in "params" reached .get() and raised.
    if not isinstance(params, dict):
        return 400, {"error": "params must be an object"}
    # closed-enum validation of every parameter
    clean = {}
    for key, allowed in spec["params"].items():
        val = params.get(key)
        if val not in allowed:
            return 400, {"error": f"invalid {key}"}
        clean[key] = val
    if name == "unit" and clean["verb"] in ("enable", "disable") and clean["unit"] not in ENABLE_UNITS:
        return 400, {"error": "invalid verb"}
    # lifecycle gates: the server refuses what the UI also disables
    if name in KOLIBRI_CANNOT and kolibri_serving():
        audit({"kind": "action_blocked", "action": name, "params": clean, "reasons": [KOLIBRI_CANNOT[name]]})
        return 409, {"error": "blocked", "reasons": [KOLIBRI_CANNOT[name]]}
    why_not = b12x_cannot(name) or llamacpp_cannot(name)
    if why_not:
        audit({"kind": "action_blocked", "action": name, "params": clean, "reasons": [why_not]})
        return 409, {"error": "blocked", "reasons": [why_not]}
    # the transcribe lane serves no text: while it holds the GPU, the text port is closed and a
    # text action has no engine to answer it (the page refuses it too, base.js's NEEDS_ENGINE)
    if name in ("flush_cache", "abort_all", "smoke") and transcribe_serving():
        why = ("The NVIDIA Nemotron Transcribe lane is serving: it answers on its own port, and this "
               f"talks to the text engine on :{ENGINE_PORT}, which is not running.")
        audit({"kind": "action_blocked", "action": name, "params": clean, "reasons": [why]})
        return 409, {"error": "blocked", "reasons": [why]}
    warnings = []
    if name in ("unit", "switch", "prepare"):
        with LIFE_LOCK:
            states = dict(LIFE.get("states", {}))
        reasons = lc.blocked_reasons(name, clean, states)
        if reasons:
            audit({"kind": "action_blocked", "action": name,
                   "params": clean, "reasons": reasons})
            return 409, {"error": "blocked", "reasons": reasons}
        warnings = lc.warn_reasons(name, clean, states, proxy_port=PROXY_PORT)
    # one job at a time: the second click, the second tab, the autoheal, all wait
    if not JOB_LOCK.acquire(blocking=False):
        cur = JOBS.get(JOB_CURRENT["id"]) if JOB_CURRENT["id"] else None
        return 409, {"error": "busy",
                     "running": cur.summary() if cur else None,
                     "message": "another action is already running"
                                + (f": {cur.action}" if cur else "") + "; wait for it to finish"}
    try:
        argv = spec["argv"](clean) if spec["argv"] else None
        job = Job(name, argv, spec["timeout"], params=clean, fn=JOB_FUNCS.get(name), origin=origin, idle=spec.get("idle"))
        with JOBS_MUTEX:
            JOBS[job.id] = job
            JOB_CURRENT["id"] = job.id
        audit({"kind": "job_start", "action": name, "params": clean,
               "argv": argv, "id": job.id, "origin": origin, "dry_run": DRY_RUN})
        add_event("job", f"{job_phrase(name, clean)}: started"
                  + (" [dry run]" if DRY_RUN else ""))
        threading.Thread(target=run_job, args=(job,), daemon=True).start()
    except Exception as e:  # noqa: BLE001 (the lock must never leak)
        JOB_LOCK.release()
        return 500, {"error": f"could not start: {type(e).__name__}: {str(e)[:120]}"}
    return 202, {"job": job.id, "argv": argv, "warnings": warnings, "dry_run": DRY_RUN}


# ── Sessions / auth ──────────────────────────────────────────────────────────
def _session_secret() -> bytes:
    """Persist the HMAC secret (0600) so a cockpit restart keeps sessions.

    Field lesson: an in-memory secret logged every browser out at each
    service restart. Falls back to an ephemeral secret if the config dir
    is unwritable (degraded, never broken).
    """
    f = CONFIG_DIR / "cockpit-secret"
    try:
        raw = f.read_bytes()
        if len(raw) >= 32:
            return raw[:32]
    except OSError:
        pass
    raw = secrets.token_bytes(32)
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
    except OSError:
        pass
    return raw


SESSION_SECRET = _session_secret()

UPSTREAM_CACHE: dict = {"ts": 0.0, "data": None}
UPSTREAM_LOCK = threading.Lock()


def _get_json(url: str, timeout: float = 5.0):
    req = urllib.request.Request(url, headers={
        "User-Agent": "alzeo-cockpit/" + VERSION, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def upstream_snapshot(max_age: float = 3600.0) -> dict:
    """Are our pins behind their upstreams? Cached 1h, offline-tolerant:
    every remote failure degrades to status offline for that row only."""
    with UPSTREAM_LOCK:
        up = UPSTREAM_CACHE["data"]
        # built on a scan that lost a pin, it lacks that pin's rows: kept UPSTREAM_PARTIAL_TTL, not the hour
        if up and time.time() - UPSTREAM_CACHE["ts"] < (min(max_age, UPSTREAM_PARTIAL_TTL) if up.get("pins_lost") else max_age):
            return up
        reg = registry_snapshot()
        rows, asked = [], set()
        for var, model_id in rg.PIN_MODELS.items():
            pin = reg["pins"].get(var)
            if not pin or (model_id, pin) in asked:
                continue        # one row, and one question to the Hub, for a checkpoint two lanes pin alike (v1.50)
            asked.add((model_id, pin))
            row = {"model": model_id, "pin": pin[:10], "var": var}
            try:
                j = _get_json("https://huggingface.co/api/models/"
                              f"{model_id}/revision/main")
                sha = j.get("sha", "")
                row["upstream"] = sha[:10]
                row["status"] = "same" if sha == pin else "moved"
            except Exception as e:  # noqa: BLE001
                row["status"] = "offline"
                row["detail"] = str(e)[:80]
            rows.append(row)
        rel = {"local": installed_release() or ""}
        try:
            j = _get_json("https://api.github.com/repos/hasso5703/alzeo/releases/latest")
            rel["latest"] = j.get("tag_name", "")
        except Exception as e:  # noqa: BLE001
            try:
                tags = _get_json("https://api.github.com/repos/hasso5703/alzeo/tags")
                rel["latest"] = tags[0]["name"] if tags else ""
            except Exception:  # noqa: BLE001
                rel["latest"] = None
                rel["detail"] = str(e)[:80]
        # Which way, by number, as the update banner decides it: the page compared the two
        # tags as strings, and told a box ahead of the newest release that an update was out
        # (found in review, 2026-10-14).
        rel["behind"] = _newer(rel.get("latest") or "", rel["local"])
        rel["ahead"] = _newer(rel["local"], rel.get("latest") or "")
        stale = code_is_stale()
        if stale:
            rel["stale_code"] = stale
        data = {"models": rows, "release": rel, "pins_lost": bool(reg.get("pins_lost")), "ts": time.time()}
        UPSTREAM_CACHE.update(ts=time.time(), data=data)
        return data


RECIPES_CACHE: dict = {"ts": 0.0, "data": None}
RECIPES_LOCK = threading.Lock()
def pinned_pool(unit: str) -> int | None:
    """The --max-total-tokens the installed launcher or unit asks for, if any: the 27B's and the flash's, the two whose
    invocation the recipes write. Any other unit read the 27B's, and a boot of the Liquid AI LFM2.5 24B-A2B lane was
    measured against the 27B's pin."""
    lane = {"qwen38-flash.service": "flash", "qwen38-sglang.service": "27b"}.get(unit)
    if lane is None:
        return None
    try:
        prof = rp.profile_from_text(INSTALLED_INVOCATION[lane].read_text())
    except (OSError, KeyError):
        return None
    v = prof.get("serve", {}).get("max_total_tokens")
    return v if isinstance(v, int) else None


INSTALLED_INVOCATION = {"27b": SYSTEMD_DIR / "qwen38-sglang.service",
                        "flash": CONFIG_DIR / "launch-flash.sh"}


def recipes_snapshot(max_age: float = 60.0) -> dict:
    """Built-in recipes (from the repo's own pins and templates), custom ones
    (JSON files), and for each: what is on the box and where the installed
    invocation drifts from it. Read-only; cached briefly."""
    with RECIPES_LOCK:
        if RECIPES_CACHE["data"] and time.time() - RECIPES_CACHE["ts"] < max_age:
            return RECIPES_CACHE["data"]
        assigns = rp.parse_assignments((REPO_DIR / "install.sh").read_text())
        templates = rp.load_templates(REPO_DIR)
        installed = {}
        for lane, path in INSTALLED_INVOCATION.items():
            try:
                installed[lane] = rp.profile_from_text(path.read_text())
            except OSError:
                installed[lane] = None
        reg = registry_snapshot()

        def enrich(rec):
            inst = installed.get(rec["lane"])
            return {"recipe": rec, "presence": rp.presence(rec, reg),
                    "drift": rp.drift(rec, inst) if inst else None,
                    "installed": bool(inst) and inst["model"].get("revision") == rec["model"]["revision"]
                    and inst["model"].get("repo") == rec["model"]["repo"]}

        # derive the 27B recipes from the unit template this box actually runs: on a 64 GB DGX
        # Spark the native window is the unit sized for it
        mode = rp.context_mode_of(installed.get("27b"))
        if mode == "native" and box_info().get("cls") == "64":
            mode = "64"
        builtin = [enrich(r) for r in rp.builtins(assigns, templates, mode)]
        custom = []
        for item in rp.load_custom(CONFIG_DIR / "recipes"):
            row = {"file": item["file"], "errors": item["errors"]}
            if item["recipe"] and not item["errors"]:
                row.update(enrich(item["recipe"]))
            else:
                row["recipe"] = item["recipe"]
            custom.append(row)
        data = {"builtin": builtin, "custom": custom, "installed": installed,
                "custom_dir": str(CONFIG_DIR / "recipes"), "ts": time.time()}
        RECIPES_CACHE.update(ts=time.time(), data=data)
        return data


REGISTRY_CACHE: dict = {"ts": 0.0, "data": None}
PARTIAL_TTL = 15.0     # s a scan that missed a pin is kept (registry_snapshot)
UPSTREAM_PARTIAL_TTL = 60.0     # s the upstream view built on a scan that lost a pin is kept (upstream_snapshot)
REGISTRY_LOCK = threading.Lock()


def lane_caches() -> list[str]:
    """Every cache a lane reads, as its unit names it (install.sh takes HF_CACHE), once each by
    where it really is: ~/.cache/huggingface alone left a box installed with another cache an
    empty Library (found in review, 2026-10-14)."""
    caches, real = [], set()
    for d in rg.cache_dirs(_lane_unit_texts()) + [str(Path.home() / ".cache/huggingface")]:
        r = os.path.realpath(d)
        if r not in real and os.path.isdir(os.path.join(r, "hub")):
            real.add(r)
            caches.append(d)
    return caches


def video_variant():
    """The weights the video lane's unit serves (--model-variant), None when it names none."""
    try:
        m = re.search(r"--model-variant\s+(\S+)", VIDEO_UNIT_PATH.read_text(errors="replace"))
    except OSError:
        return None
    return m.group(1) if m else None


def registry_snapshot(max_age: float = 300.0) -> dict:
    """Local registry, cached; the scan is metadata-only but not free."""
    with REGISTRY_LOCK:
        cached = REGISTRY_CACHE["data"]
        # a scan that missed a pin is kept a few seconds only: the checkout that caused it is over by then
        if cached and time.time() - REGISTRY_CACHE["ts"] < (min(max_age, PARTIAL_TTL) if cached["partial"] else max_age):
            return cached
        # What it could not read even when read again is said in "partial" and concludes nothing of the repositories
        # and targets it touches: none of their revisions is called stray or offered for deletion, none of those
        # targets absent (read_pins)
        read = read_pins()
        pins, partial = read["pins"], read["missed"]
        caches = lane_caches()
        models = []
        for d in caches:
            try:
                models += [{**m, "cache": d} for m in rg.classify(rg.scan_hf_cache(Path(d) / "hub"), pins)]
            except OSError:
                pass
        # What the models view's delete would free for each stray revision, or why it keeps
        # it (an installed unit or launcher names it, or a ref does): job_delete_strays acts
        # on exactly this, scanned again.
        named = "\n".join(_lane_unit_texts())
        for m in models:
            for r in m["revisions"]:
                if r.get("status") != "stray":
                    continue
                if m["repo_id"] in read["why"]:
                    # what it missed of this repository: a revision of it would read stray only for that
                    r["status"] = "unknown"
                    r["delete"] = {"refused": "this scan could not read its pins (" + ", ".join(read["why"][m["repo_id"]][:3])
                                   + "); scan again"}
                    continue
                if partial:
                    # stray, but a scan that missed anything deletes nothing: a checkout in progress shows first as a
                    # file not read, while what it did read may mix two releases
                    r["delete"] = {"refused": "this scan missed something (" + ", ".join(partial[:3]) + "): nothing "
                                   "is deleted until a scan reads the clone whole"}
                    continue
                if r["rev"] in named:
                    r["delete"] = {"refused": "an installed unit or launcher names it"}
                    continue
                plan = rg.deletion_plan(Path(m["cache"]) / "hub" / ("models--" + m["repo_id"].replace("/", "--")),
                                        r["rev"])
                r["delete"] = {"refused": plan["refused"]} if "refused" in plan else {"bytes": plan["bytes"]}
        # Both shapes: a tag is how a built image is named, a digest is how a
        # pinned one is. The flash lane serves a digest since v1.8, and asking
        # docker only for repo:tag reported it as missing. The digest pass needs
        # -a: an image pulled by digest carries no tag, and docker hides
        # untagged images from the default listing (verified on docker 29.2.1).
        images = rg.parse_docker_images(
            run(["docker", "images", "--format",
                 "{{.Repository}}:{{.Tag}} {{.Size}} {{.ID}}"],
                timeout=10).splitlines()
            + run(["docker", "images", "-a", "--digests", "--format",
                   "{{.Repository}}@{{.Digest}} {{.Size}} {{.ID}}"],
                  timeout=10).splitlines())
        # Each target a Load can switch to: its checkpoint whole (for what its lane serves),
        # begun or absent in the caches the lanes read, and whether its lane is installed.
        # The video lane fetches the revision its refs/main names, the pin when there is none,
        # and serves one partition of it, as switch-model.sh does.
        switch_text = read["texts"].get("switch-model.sh", "")
        variant = video_variant()
        targets = []

        def ckpt_state(t, repo, rev, allow=None, files=None):
            """complete, incomplete or absent: the checkpoint at its pin in the caches the lanes read. files: the paths
            a target serves of a repository that holds others (TARGET_FILES), of which none there is no download
            begun, whatever the others' files."""
            state = "absent"
            for d in caches:
                repo_dir = Path(d) / "hub" / ("models--" + repo.replace("/", "--"))
                r = rev
                if t == "video":
                    try:
                        ref = (repo_dir / "refs" / "main").read_text().strip()
                        r = ref if rg.REV_RE.match(ref) else rev
                    except OSError:
                        pass
                if r and (repo_dir / "snapshots" / r).is_dir():
                    snap = repo_dir / "snapshots" / r
                    if files is not None and not any((snap / f).is_symlink() or (snap / f).exists() for f in files):
                        continue
                    state = "complete" if rg.snapshot_complete(snap, allow) else "incomplete"
                    if state == "complete":
                        break
            return state

        for t in ACTIONS["switch"]["params"]["target"]:
            var = TARGET_PIN[t]
            repo, rev = rg.PIN_MODELS[var], pins.get(var, "")
            allow = rg.video_allow(switch_text, variant or "fl2va") if t == "video" else (
                rg.image_h3_allow(read["texts"].get("install-image-h3.sh", "")) if t == "image-h3" else None)
            files = read["files"].get(t)
            dvar = TARGET_DRAFT_PIN.get(t)
            if not rev or (dvar and not pins.get(dvar)) or t in read["targets"]:
                # its pin, its draft's, the parts its installer pins or the video lane's patterns, not read: not
                # "absent", which offers a Download of what may be on the disk
                targets.append({"target": t, "repo": repo, "rev": rev, "state": "unknown",
                                "installed": target_unit(t).exists()})
                continue
            state = ckpt_state(t, repo, rev, files or allow, files)
            if dvar:
                # whole with its drafter whole, absent with none of the two, begun otherwise; a target of
                # TARGET_FILES with none of its files is absent whatever its drafter, which the lane's other target
                # loads too (the Unsloth GGUF lane's DFlash2 draft, v1.49)
                dstate = ckpt_state(t, rg.PIN_MODELS[dvar], pins.get(dvar, ""), TARGET_DRAFT_ALLOW.get(t))
                if t == "image-h3" and dstate != "complete" and any(
                        h3_encoder_whole(Path(d) / "hub" / ("models--" + rg.PIN_MODELS[dvar].replace("/", "--"))
                                         / "snapshots" / pins.get(dvar, "")) for d in caches if pins.get(dvar)):
                    dstate = "complete"     # its Load links the encoder's blobs already there: nothing to download
                # an encoder that needs no download says nothing of the image lane's own checkpoint: its state is that one's
                if not (t == "image-h3" and dstate == "complete"):
                    state = state if state == dstate or (files is not None and state == "absent") else "incomplete"
            targets.append({"target": t, "repo": repo, "rev": rev, "state": state,
                            "installed": target_unit(t).exists()})
        data = {"pins": pins, "managed_repos": sorted(set(rg.PIN_MODELS.values())), "caches": caches,
                "targets": targets,
                "models": [m for m in models if m["managed"]],
                "other_models": [{"repo_id": m["repo_id"], "cache": m["cache"],
                                  "disk_bytes": m["disk_bytes"]}
                                 for m in models if not m["managed"]],
                "images": rg.engine_images(images),
                "partial": partial,
                "pins_lost": read["pins_lost"],
                "ts": time.time()}
        REGISTRY_CACHE.update(ts=time.time(), data=data)
        return data


def load_plan(target: str) -> dict:
    """What the Load sheet asks before it says what a Load downloads: Library's own word on the target's checkpoint
    (complete, incomplete, absent or unknown), and the room on the disk its lane's cache keeps it on."""
    row = next((t for t in registry_snapshot()["targets"] if t["target"] == target), {})
    try:
        caches = rg.cache_dirs([target_unit(target).read_text(errors="replace")])
    except OSError:
        caches = []
    hub = Path(caches[0] if caches else Path.home() / ".cache/huggingface") / "hub"
    repo = hub / ("models--" + str(row.get("repo", "")).replace("/", "--"))     # it can be on a disk of its own
    out = {"target": target, "state": row.get("state", "unknown"), "mount": rg.mount_of(repo if repo.exists() else hub), "free": None}
    try:
        st = os.statvfs(out["mount"])
        out["free"] = st.f_bavail * st.f_frsize
    except OSError:
        pass
    return out


LOGIN_FAILS: dict[str, list] = {}
LOGIN_LOCK = threading.Lock()


def make_token(kind: str) -> str:
    raw = f"{kind}:{int(time.time())}"
    sig = hmac.new(SESSION_SECRET, raw.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{raw}:{sig}"


def check_token(tok: str, kind: str, max_age: int = 12 * 3600) -> bool:
    try:
        k, ts, sig = tok.split(":")
        good = hmac.new(SESSION_SECRET, f"{k}:{ts}".encode(),
                        hashlib.sha256).hexdigest()[:32]
        return (k == kind and hmac.compare_digest(sig, good)
                and time.time() - int(ts) < max_age)
    except (ValueError, AttributeError, TypeError):
        # TypeError: compare_digest refuses a non-ASCII str, and a cookie is anyone's to set
        return False


def session_cookie(value: str, max_age: int | None = None) -> str:
    # The login writes it and the logout expires it: both read the name and the path here, so a
    # change to either cannot leave a sign-out deleting a cookie the login no longer sets.
    parts = [f"cockpit={value}", "HttpOnly", "SameSite=Strict", "Path=/"]
    if max_age is not None:
        parts += [f"Max-Age={max_age}", "Expires=Thu, 01 Jan 1970 00:00:00 GMT"]
    return "; ".join(parts)



# The Logs view's lines carry the engine's own time: the serving containers run in UTC, and
# their lines read two hours behind every other time on the page in Luxembourg (16:37 shown
# at 18:37, 2026-10-02). Each line's instant comes from its transport, docker's
# --timestamps or the journal's __REALTIME_TIMESTAMP, and a leading [YYYY-MM-DD HH:MM:SS]
# that is that instant written in UTC is rewritten in this box's local time. A stamp that
# is not (local already, a lane that runs natively, another time quoted in the line) stays
# as it was: what is compared is the instant, so no time zone of the container is assumed.
_DOCKER_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?Z (.*)$")
_APP_TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)((?: [A-Z][A-Z0-9 ]*)?)\]")      # and SGLang's " PID135"
LOG_STAMP_SLACK_S = 300     # a line's stamp and its transport's instant: well under 1 s apart


def docker_log_entries(txt):
    """[(instant or None, line)] from `docker logs --timestamps`, which puts the instant
    docker received each line, in UTC, before it. A line with no such prefix (docker's own
    error) comes back whole, with no instant."""
    out = []
    for ln in txt.splitlines():
        m = _DOCKER_TS.match(ln)
        out.append((calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")), m.group(2))
                   if m else (None, ln))
    return out


def journal_log_entries(txt):
    """[(instant or None, line)] from `journalctl -o json`: every line of an entry's MESSAGE
    shares the entry's instant. A MESSAGE the journal stored as bytes (not UTF-8) is decoded
    with replacement; a line that is not an entry comes back whole, with no instant."""
    out = []
    for ln in txt.splitlines():
        try:
            e = json.loads(ln)
        except ValueError:
            e = None
        if not isinstance(e, dict):
            out.append((None, ln))
            continue
        msg = e.get("MESSAGE")
        if isinstance(msg, list):
            try:
                msg = bytes(msg).decode("utf-8", "replace")
            except (TypeError, ValueError):
                msg = None
        if not isinstance(msg, str):
            continue
        try:
            at = int(e.get("__REALTIME_TIMESTAMP")) / 1e6
        except (TypeError, ValueError):
            at = None
        out.extend((at, part) for part in (msg.splitlines() or [""]))
    return out


def local_log_stamp(line, at):
    """(line, rewritten): its leading [YYYY-MM-DD HH:MM:SS] in this box's local time, when
    that stamp is the line's own instant `at` written in UTC; otherwise the line as it was."""
    m = _APP_TS.match(line) if at is not None else None
    if not m:
        return line, False
    try:
        stamped = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return line, False
    if abs(stamped - at) > LOG_STAMP_SLACK_S:
        return line, False
    local = "[" + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamped)) + m.group(2) + "]"
    return local + line[m.end():], local != m.group(0)

# ── HTTP layer ───────────────────────────────────────────────────────────────
class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "AlzeoCockpit/" + VERSION
    protocol_version = "HTTP/1.1"
    # a client silent this long is let go, as on the relay (see ar.CLIENT_TIMEOUT); the
    # event stream writes every 2 s, so only a reader that stopped reading reaches it
    timeout = ar.CLIENT_TIMEOUT

    # ---- plumbing ----
    def log_message(self, fmt, *args):  # quiet by default, errors still surface
        pass

    def security_headers(self):
        # Zero external origins by construction; say so to the browser too. The one
        # frame the page may hold is the agent relay, on this same host as the
        # browser named it (cookies are per host, so that is also the only host on
        # which the relay accepts the session), and the one other origin it may ask
        # is that relay, who it is before the frame is made.
        relay = relay_sources(self.headers.get("Host")) if AGENT_PORT > 0 else []
        if AGENT_PUBLIC_URL and AGENT_PUBLIC_URL not in relay:
            # the proxied page frames the proxied relay (proxy.md)
            relay = [*relay, AGENT_PUBLIC_URL]
        connect, frames = " ".join(["'self'", *relay]), " ".join(relay) or "'none'"
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; "
                         "style-src 'self' 'unsafe-inline'; "
                         "script-src 'self'; "
                         f"connect-src {connect}; frame-src {frames}; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")

    def send_json(self, obj, code=200):
        return self.send_json_text(json.dumps(obj), code)

    def _linger(self, idle_s=2.0, total_s=10.0):
        """After an answer sent before the request's body was read: end our side, then read
        and drop what the client is still sending, for a while. Closed at once, the socket
        answered that data with a reset, which a client that stops at its failed write met
        before the answer: a broken pipe five times in five instead of the 413 or the 401
        (found 2026-10-02; the proxy does the same since 2026-09-24)."""
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(idle_s)
            end = time.time() + total_s
            while time.time() < end and self.connection.recv(65536):
                pass
        except OSError:
            pass

    def send_bytes(self, body: bytes, ctype: str, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.security_headers()
        self.end_headers()
        self.wfile.write(body)

    def send_media(self, body: bytes, ctype: str):
        """A video's bytes, by the range its player asks: Safari plays none of a server without them, and a player seeks
        with them (2026-11-30). No validator is sent, so a Range under If-Range is ignored."""
        asked = self.headers.get("Range")
        rng = byte_range(asked, len(body)) if asked and not self.headers.get("If-Range") else None
        part = body if rng is None else body[rng[0]:rng[1] + 1] if rng else b""
        self.send_response(200 if rng is None else 206 if rng else 416)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(part)))
        self.send_header("Accept-Ranges", "bytes")
        if rng is not None:
            self.send_header("Content-Range", f"bytes {rng[0]}-{rng[1]}/{len(body)}" if rng else f"bytes */{len(body)}")
        self.send_header("Cache-Control", "no-store")
        self.security_headers()
        self.end_headers()
        self.wfile.write(part)

    def send_json_text(self, text, code=200):
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.security_headers()
        self.end_headers()
        self.wfile.write(body)

    def authed(self) -> bool:
        ok = cookie_authed(self.headers.get("Cookie")) or magic_authed(self.headers)
        if ok:
            saw_at(self.headers.get("Host"))
        return ok

    _here = {"ts": 0, "data": None}

    def here(self) -> dict:
        """How this very connection came in, which no collector can know: the address of the box it arrived at, the
        one it came from, whether a proxy passed it on, and what the cockpit listens on. From it the page says why the
        agent's relay is out of reach and what opens it, and that an address the cockpit was given is not there. The
        same object while nothing of it changed, so that the stream sends it once (state_changes)."""
        try:
            local = self.connection.getsockname()[0]
        except OSError:
            local = None
        data = {"local": local, "peer": self.client_address[0],
                "proxied": any(self.headers.get(h) for h in ("X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto",
                                                             "Forwarded", "Via")),
                "listeners": [dict(ln.state) for ln in COCKPIT_LISTENERS]}
        if data != self._here["data"]:
            self._here = {"ts": 0, "data": data}        # no sample has its age read from it
        return self._here

    def state_text(self) -> str:
        """The state, with what this connection says of itself first: the page draws the rest with it."""
        here = self.here()
        with STATE_LOCK:
            return json.dumps({"here": here, **STATE})

    # ---- routes ----
    def from_another_site(self) -> bool:
        """Whether a browser says this request comes from another site's page: one open in the same browser locked the
        cockpit's own login out for a minute with five tries of its own, again and again (2026-12-01). Sec-Fetch-Site says
        it, which no page can write: "same-site" too is another page's, that of another port of localhost. A browser sends
        none over plain HTTP to another address than its own loopback, where its Origin has to be the host it asked (review
        of v1.60.0). No client but a browser sends either."""
        site = self.headers.get("Sec-Fetch-Site")
        if site is not None:
            return site not in ("same-origin", "none")
        return not ar.origin_allowed(self.headers.get("Origin"), self.headers.get("Host"))

    def sent_on_to_localhost(self, path: str) -> bool:
        """A page asked at http://[::1] is the same cockpit's at localhost: a content policy has no name for an IPv6 address,
        so nothing of the Agent view opens under it."""
        host = (self.headers.get("Host") or "").lower()
        if not host.startswith("[::1]") or path not in ("/", "/login"):
            return False
        self.send_response(302)
        self.send_header("Location", f"http://localhost{host[5:]}{path}")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return True

    def do_GET(self):
        if (self.headers.get("Content-Length") or "0").strip() != "0" or self.headers.get("Transfer-Encoding"):
            self.close_connection = True        # a body nothing here reads: never this connection's next request
        path, _, query = self.path.partition("?")
        fresh = "refresh=1" in query
        if path == "/api/health":
            out = {"ok": True, "version": VERSION}
            asked = self.headers.get("X-Alzeo-Prove") or ""
            if self.client_address[0] in (ar.LOOPBACK, ar.LOOPBACK6) and re.fullmatch(r"[0-9a-f]{32}", asked):
                # to this box's proxy, which sends this box's key to its cockpit alone: a tunnel to another box's may hold
                # the port (review of v1.60.0)
                out["proof"] = hmac.new(api_key().encode(), b"alzeo cockpit " + asked.encode(), "sha256").hexdigest()
            return self.send_json(out)
        if self.sent_on_to_localhost(path):
            return None
        if path == "/login" or path == "/favicon.ico" or path.startswith("/static/"):
            return self.serve_static(path)
        if not self.authed():
            if path == "/":
                return self.serve_static("/login")
            return self.send_json({"error": "auth"}, 401)
        if path == "/":
            return self.serve_static("/index")
        if path == "/api/state":
            # Serialised under the lock, written outside it, as the event stream does: the
            # write waits on the client, and every sampler takes this lock to publish, the
            # 1 s tier's memory floor included. A reader that stops reading mid-answer (a
            # phone that loses its network: nothing ACKs, and Linux retries for about 15
            # minutes with tcp_retries2=15) held them all that long (found in review,
            # 2026-09-24).
            return self.send_json_text(self.state_text())
        if path == "/api/actions":
            return self.send_json({n: {"danger": s["danger"],
                                       "params": s["params"]}
                                   for n, s in ACTIONS.items()})
        if path == "/api/upstream":
            try:
                return self.send_json(upstream_snapshot(max_age=0.0 if fresh else 3600.0))
            except Exception as e:  # noqa: BLE001
                return self.send_json({"error": str(e)[:200]}, 500)
        if path == "/api/registry":
            try:
                # "scan" has to mean scan: the button sends refresh=1 and bypasses the cache
                return self.send_json(registry_view(fresh))
            except Exception as e:  # noqa: BLE001 (isolated endpoint)
                return self.send_json({"error": str(e)[:200]}, 500)
        if path == "/api/load-plan":
            target = urllib.parse.parse_qs(query).get("target", [""])[0]
            if target not in ACTIONS["switch"]["params"]["target"]:
                return self.send_json({"error": "unknown target"}, 400)
            try:
                return self.send_json(load_plan(target))
            except Exception as e:  # noqa: BLE001 (isolated endpoint)
                return self.send_json({"error": str(e)[:200]}, 500)
        if path == "/api/registry/plan":
            # what Library's Delete of one repository would do, the Hub asked: shown before it is confirmed
            q = urllib.parse.parse_qs(query)
            repo, cache = q.get("repo", [""])[0], q.get("cache", [""])[0]
            try:
                plan = repo_delete_plan(cache, repo)
            except Exception as e:  # noqa: BLE001 (isolated endpoint)
                return self.send_json({"error": str(e)[:200]}, 500)
            plan.pop("plan", None)
            return self.send_json(plan, 200 if "refused" not in plan else 409)
        if path == "/api/registry/image-plan":
            # what Library's Delete of one engine image would do, the registry asked: shown before it is confirmed
            iid = urllib.parse.parse_qs(query).get("id", [""])[0]
            if iid not in engine_image_ids():
                return self.send_json({"refused": "not an engine image the last scan listed"}, 409)
            try:
                plan = image_plan(iid)
            except Exception as e:  # noqa: BLE001 (isolated endpoint)
                return self.send_json({"error": str(e)[:200]}, 500)
            return self.send_json(plan, 200 if "refused" not in plan else 409)
        if path == "/api/registry/runtime-plan":
            # what Library's Delete of one runtime or of the caches would do: shown before it is confirmed
            item = urllib.parse.parse_qs(query).get("item", [""])[0]
            if item not in RUNTIME_DELETABLE:
                return self.send_json({"refused": "not one of Library's runtimes and caches"}, 409)
            try:
                plan = runtime_plan(item)
            except Exception as e:  # noqa: BLE001 (isolated endpoint)
                return self.send_json({"error": str(e)[:200]}, 500)
            return self.send_json(plan, 200 if "refused" not in plan else 409)
        if path == "/api/recipes":
            try:
                if fresh:
                    registry_snapshot(max_age=0.0)   # recipes read the registry for presence
                return self.send_json(recipes_snapshot(max_age=0.0 if fresh else 60.0))
            except Exception as e:  # noqa: BLE001 (isolated endpoint)
                return self.send_json({"error": str(e)[:200]}, 500)
        if path == "/api/inventory":
            # uninstall.sh --list is read-only by design; parse its rows.
            out = run(["bash", str(REPO_DIR / "uninstall.sh"), "--list"],
                      timeout=30)
            items = []
            for line in out.splitlines():
                m = re.match(r"\s{2}(\S+)\s+(.*)", line)
                if m and m.group(1) in INVENTORY_KINDS:
                    items.append({"kind": m.group(1), "what": m.group(2)})
            return self.send_json({"items": items})
        if path.startswith("/api/logs/"):
            name = path.rsplit("/", 1)[1]
            if name in CONTAINERS:
                entries = docker_log_entries(run(["docker", "logs", "--timestamps", "--tail", "120", name],
                                                 timeout=8, merge_err=True))
            elif name in JOURNAL_UNITS:
                entries = journal_log_entries(run(["journalctl", "-u", name, "-n", "120", "--no-pager",
                                                   "-o", "json", "--all", "--output-fields=MESSAGE"], timeout=8))
            else:
                return self.send_json({"error": "unknown source"}, 404)
            # The key's value, masked as the bundle masks it: SGLang prints its ServerArgs at
            # boot, 'api_key' included, and for the first minutes of a boot that line was in
            # what this tab showed (found in review, 2026-09-24).
            # The video lane's container logs in colour and the journal keeps the escape
            # bytes; in a <pre> they are noise (QA of the live page, 2026-09-28). Stripped
            # BEFORE the key is masked: a key printed across two colour runs is split by
            # the escapes, and masking first would let the strip weld the halves back into
            # a whole key (found by the branch's security review the same day).
            # The stamp is read once the escapes are gone (a coloured line starts with one),
            # and the key is masked last, on the whole text, as before.
            lines, local = [], 0
            for at, ln in entries:
                ln, rewritten = local_log_stamp(re.sub(r"\x1b\[[0-?;]*[@-~]", "", ln), at)
                lines.append(ln)
                local += rewritten
            txt = "\n".join(lines)
            key = api_key()
            if key:
                txt = txt.replace(key, "<masked>")
            return self.send_json({"name": name, "lines": txt.splitlines()[-120:],
                                   "local_stamps": local, "tz": time.strftime("%Z")})
        if path.startswith("/api/jobs/"):
            job = JOBS.get(path.rsplit("/", 1)[1])
            if not job:
                return self.send_json({"error": "no such job"}, 404)
            return self.send_json(job.summary(tail=200))
        if path == "/api/systemone":
            return self.send_json(systemone_available(max_age=0.0 if fresh else 60.0))
        if path == "/api/image":
            return self.send_json(image_status())
        if path == "/api/experts":
            # the counter's whole file, as the plugin wrote it (dashboard/experts.py): the view parses
            # it in the browser, so nothing here re-encodes 98 KB a second
            data, age = ex.read_frame(EXPERTS_FILE)
            if data is None:
                return self.send_json({"error": "no routing counter: the serving engine writes none"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Experts-Age", f"{age:.1f}")
            self.security_headers()
            self.end_headers()
            return self.wfile.write(data)
        if path == "/api/video":
            return self.send_json(video_status())
        if path == "/api/transcribe":
            return self.send_json(transcribe_status())
        if path == "/api/ocr":
            return self.send_json(ocr_status())
        if path == "/api/video/content":
            vid = urllib.parse.parse_qs(query).get("id", [""])[0].strip()
            code, body, ctype = video_content(vid)
            if code != 200:
                return self.send_json({"error": "no such video"}, code)
            return self.send_media(body, ctype or "video/mp4")
        if path == "/api/stream":
            return self.stream(urllib.parse.parse_qs(query).get("changes") == ["1"])
        return self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path.split("?", 1)[0] == "/api/ocr" and self.authed():
            if not OCR_SLOTS.acquire(blocking=False):
                self.close_connection = True
                self.send_json({"error": "two documents are being read through this cockpit already: this one waits for one of them",
                                "busy": True}, 429)
                return self._linger()
            try:
                return self._do_post()
            finally:
                OCR_SLOTS.release()
        return self._do_post()

    def _do_post(self):
        path = self.path.split("?", 1)[0]
        # Digits only, as RFC 9110 has it, and checked before anything is read. int()
        # took "-1", `-1 > cap` was false, and rfile.read(-1) reads until the client
        # hangs up: with no session at all, a client could make this process hold as
        # much memory as it cared to send (256 MiB took it from 22 to 281 MiB on the
        # reference box, 2026-09-24), and running out of unified memory is a power
        # cycle on this machine. A value int() refused killed the handler thread with
        # no answer at all.
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            self.send_json({"error": "a body is sent with its Content-Length here"}, 411)
            return self._linger()
        declared = (self.headers.get("Content-Length") or "0").strip()
        if not (declared.isascii() and declared.isdigit()):
            self.close_connection = True
            self.send_json({"error": "bad Content-Length"}, 400)
            return self._linger()
        length = int(declared)
        # Ten reference images do not fit in 64 KiB and never will; two keyframes of
        # a prompt fit in 10 MiB, which is what the video route's cap is for (found
        # in review, 2026-09-28: it used to ride the image lane's 40 MiB through a
        # max()). The cap is raised for these routes and for nothing else; a login
        # is a key in a JSON object.
        raised = path in ("/api/image/edit", "/api/image/generate")
        video = path == "/api/video/generate"
        transcribe = path == "/api/transcribe"
        cap = (ocr_view.MAX_POST if path == "/api/ocr" else ocr_view.MAX_SAVE + 65536 if path == "/api/ocr/save"
               else IMAGE_MAX_POST if raised else VIDEO_MAX_POST if video else TRANSCRIBE_MAX_POST if transcribe
               else SYSTEMONE_MAX_POST if path == "/api/systemone" else 4096 if path == "/api/login" else 65536)
        if length > cap:
            self.close_connection = True
            self.send_json({"error": "body too large" + (f": at most {SYSTEMONE_MAX_STATE} characters of state, with its questions"
                                                         if path == "/api/systemone" else "")}, 413)
            return self._linger()
        # Authenticate BEFORE reading the body, on every route but the login: a body is
        # read only for someone who may send one. Checked on the raised-cap routes alone,
        # the others read up to 64 KiB for anyone first (found in review, 2026-09-24).
        if path != "/api/login" and not self.authed():
            self.close_connection = True
            self.send_json({"error": "auth"}, 401)
            return self._linger()
        if path == "/api/login" and self.from_another_site():
            self.close_connection = True
            self.send_json({"error": "a login from another site's page is refused (a proxy in front has to pass the Host header "
                                     "as it came)"}, 403)
            return self._linger()
        raw = self.rfile.read(length) if length else b""
        if path == "/api/login":
            # Rate limit: after 5 failures from one address, lock 60 s. The attempt is counted
            # before it is judged, under a lock, and given back when it succeeds: counted after
            # its reply, 200 attempts at once had 107 judged and 5 counted (found in review,
            # 2026-09-24).
            ip = self.client_address[0]
            now = time.time()
            with LOGIN_LOCK:
                fails = [t for t in LOGIN_FAILS.get(ip, []) if now - t < 60]
                locked = len(fails) >= 5
                if not locked:
                    fails.append(now)
                LOGIN_FAILS[ip] = fails
            if locked:
                return self.send_json({"error": "too many attempts, wait a minute"}, 429)
            # Shape before content: a body that is valid JSON but not an object
            # ({"key": null}, [], "x", 5) used to reach .get() and compare_digest()
            # and raise, which killed the handler thread and dropped the connection
            # with no answer, on the ONE route that is reachable before auth.
            # 21 such inputs were found by tests/test_cockpit_http.py.
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                body = {}
            key = body.get("key") if isinstance(body, dict) else None
            if not isinstance(key, str):
                key = ""
            expected = api_key()
            # as bytes: compare_digest raises on a str with non-ASCII in it, and {"key": "é"}
            # ended the thread before the attempt was counted or audited (found in review,
            # 2026-09-24)
            if not (expected and hmac.compare_digest(key.encode("utf-8", "replace"), expected.encode())):
                audit({"kind": "login_fail", "ip": ip})
                return self.send_json({"error": "bad key"}, 403)
            with LOGIN_LOCK:
                try:
                    LOGIN_FAILS[ip].remove(now)
                except (KeyError, ValueError):
                    pass
            tok = make_token("sess")
            body = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Set-Cookie", session_cookie(tok))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self.authed():
            return self.send_json({"error": "auth"}, 401)
        # CSRF: any mutating POST must echo the token bound to the session.
        if path == "/api/csrf":
            return self.send_json({"token": make_token("csrf")})
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return self.send_json({"error": "bad json"}, 400)
        if not isinstance(payload, dict):
            return self.send_json({"error": "bad json"}, 400)
        # CSRF: any mutating POST must echo the token bound to the session. A request
        # let in by the proxy's secret is exempt: the token exists because a cookie is
        # sent by a browser to any page on the host, while a custom header is set only
        # by script on a page the server's own CORS answers allow, and this server
        # allows no other origin. Possession of the secret is its own unforgeable proof.
        if not magic_authed(self.headers) and not check_token(payload.get("csrf", ""), "csrf", max_age=3600):
            return self.send_json({"error": "csrf"}, 403)
        if path == "/api/logout":
            # The cookie is the session: expire it on the browser, and the next visit to /
            # lands on the login page. The signed token itself stays stateless, so a copy
            # taken before the logout is still bounded by its own 12 h age, as it always was.
            audit({"kind": "logout", "ip": self.client_address[0]})
            body = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Set-Cookie", session_cookie("", max_age=0))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/action":
            code, out = start_action(str(payload.get("name", "")),
                                     payload.get("params") or {})
            return self.send_json(out, code)
        if path == "/api/job/stop":
            code, out = stop_job(str(payload.get("id", "")))
            return self.send_json(out, code)
        if path == "/api/systemone":
            code, out = systemone_call(payload)
            return self.send_json(out, code)
        if path in ("/api/image/generate", "/api/image/edit"):
            code, out = image_call(payload, editing=path.endswith("edit"))
            return self.send_json(out, code)
        if path == "/api/video/generate":
            code, out = video_call(payload)
            return self.send_json(out, code)
        if path == "/api/transcribe":
            code, out = transcribe_call(payload)
            return self.send_json(out, code)
        if path == "/api/ocr":
            if not ocr_status()["available"]:
                return self.send_json({"error": "the OvisOCR3 lane is not running: load it from the Lanes view"}, 409)
            code, body = ocr_view.request_of(payload)
            del payload, raw
            if code != 200:
                return self.send_json({"error": body}, code)
            audit({"kind": "ocr", "ip": self.client_address[0], "mode": body["mode"]})
            return ocr_view.relay(self, ocr_port(), body)
        if path == "/api/ocr/save":
            code, out = ocr_view.save(payload)
            if code == 200:
                audit({"kind": "ocr_save", "ip": self.client_address[0], "path": out["path"]})
            return self.send_json(out, code)
        return self.send_json({"error": "not found"}, 404)

    # ---- helpers ----
    def serve_static(self, path: str):
        name = {"/login": "login.html", "/index": "index.html",
                "/favicon.ico": "favicon.svg"}.get(path)
        if name is None and path.startswith("/static/"):
            name = path[len("/static/"):]
        if name and "\x00" in name:
            # an embedded NUL makes resolve() raise, before the session check (found in
            # review, 2026-09-24)
            return self.send_json({"error": "not found"}, 404)
        target = (STATIC_DIR / (name or "")).resolve()
        # by path components: a string prefix let a sibling such as static.bak/ pass for
        # this directory, served with no session (found in review, 2026-09-24)
        if not name or not target.is_relative_to(STATIC_DIR.resolve()) \
                or not target.is_file():
            return self.send_json({"error": "not found"}, 404)
        # every kind of file under static/ has its type here: application/octet-stream says nothing of
        # what a file is, and a browser saves a licence served so instead of showing it (v1.44.1, the
        # Qwen4 card's art; v1.44.2, the licences and notices)
        ctype = {"html": "text/html; charset=utf-8", "css": "text/css",
                 "js": "text/javascript", "svg": "image/svg+xml",
                 "woff2": "font/woff2", "webp": "image/webp",
                 "txt": "text/plain; charset=utf-8", "md": "text/plain; charset=utf-8"}.get(
                     target.suffix.lstrip("."), "application/octet-stream")
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # a redeploy must reach every open browser at its next load: revalidate always
        self.send_header("Cache-Control", "no-cache")
        self.security_headers()
        self.end_headers()
        self.wfile.write(body)

    def stream(self, changes=False):
        """The state, at each sample: whole, or what changed since this connection's last frame (?changes=1)."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        # an nginx proxy manager in front buffers a response it is not told not to,
        # and the live view would then watch events arrive in batches, or never
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        sent: dict = {}
        try:
            while True:
                with EVENT:
                    EVENT.wait(timeout=2.0)
                here = self.here()
                with STATE_LOCK:
                    state = {"here": here, **STATE}
                    payload = json.dumps(state_changes(state, sent) if changes else state)
                self.wfile.write(b"data: " + payload.encode() + b"\n\n")
                self.wfile.flush()
        except OSError:
            # gone, reset, or no longer reading (the write timed out): nothing to answer
            self.close_connection = True
            return


class ProxyHandler(Handler):
    """The proxy-facing listener (COCKPIT_PROXY_PORT, dashboard/proxy.md): the same
    page and action surface as the main one, but it opens only to requests carrying
    the secret header nginx proxy manager injects after its Basic-auth. There is no
    cookie path and no login here, by design: the edge holds the credentials, and a
    session cookie minted on the LAN port is worth nothing on this one. With no
    secret configured every request answers 401, so a proxy port enabled without
    COCKPIT_MAGIC_SECRET is dead, never open. /api/health stays public for the
    proxy's own health checks. COCKPIT_PROXY_OPEN=1 opens it without the header for
    the moment of wiring the proxy up; nothing else about it changes."""

    def authed(self) -> bool:
        return PROXY_OPEN or magic_authed(self.headers)

    def do_GET(self):
        if not (PROXY_OPEN or magic_authed(self.headers)) and self.path.split("?", 1)[0] != "/api/health":
            return self.send_json({"error": "auth"}, 401)
        return Handler.do_GET(self)

    def do_POST(self):
        if not (PROXY_OPEN or magic_authed(self.headers)):
            # as on the main port: refuse before the body is read, linger for what
            # the client is still sending so it reads the 401 and not a reset
            self.close_connection = True
            self.send_json({"error": "auth"}, 401)
            return self._linger()
        return Handler.do_POST(self)


class Server(ar.BoundedThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True


class Server6(ar.OnIPv6, Server):
    pass


COCKPIT_LISTENERS: list = []      # the cockpit's own, one per address (main)


def cockpit_listeners() -> list:
    # port 0 is the kernel's own pick, and another one at each bind
    return [ar.Listener(lambda addr, port: (Server6 if ":" in addr else Server)((addr, port), Handler), PORT, lambda addr=addr: addr)
            for addr in ([BIND] if PORT == 0 else ar.listen_on(BIND))]


def _sweep_staged_frames() -> None:
    """A cockpit killed mid-call leaves that call's staged keyframes behind, and no
    hand-off watcher outlives the process that made it. But the lane outlives a
    cockpit restart, and a job still queued there names its staged files: sweeping
    blind would fail it. So the sweep stands down while the lane shows a live job
    (a down lane holds none), and the admission check above refuses new calls
    until that job is done (found in review, 2026-09-29)."""
    if _video_lane_busy():
        return
    # the config dir too: they were staged there up to v1.59.0
    for folder in (_frames_dir(), CONFIG_DIR):
        for stale in folder.glob("qwen38-*-frame-*.png") if folder else ():
            try:
                stale.unlink()
            except OSError:
                pass


def start_samplers(tiers=None, first="engine_fast", wait_s=None, spawn=None) -> None:
    """One sampler thread per tier, the tier that samples engine health first.

    The lifecycle tier derives every engine's state from that health. Started together,
    its first pass ran before the first health sample existed, read "no sample yet" as
    "unhealthy", drew a serving engine as warming up, and logged a "warming-up -> ready"
    two seconds after every cockpit restart (five in the event log of 2026-09-29/30). The
    other tiers now start once that sample is in, or after wait_s, from a thread of their
    own: the HTTP server does not wait for them."""
    tiers = TIERS if tiers is None else tiers
    wait_s = FIRST_HEALTH_WAIT_S if wait_s is None else wait_s
    spawn = spawn or (lambda period, cols: threading.Thread(target=sampler, args=(period, cols),
                                                            daemon=True).start())
    head = [t for t in tiers if first in t[1]]
    rest = [t for t in tiers if first not in t[1]]
    for period, cols in head:
        spawn(period, cols)

    def _rest():
        deadline = time.time() + wait_s
        while head and time.time() < deadline:
            with STATE_LOCK:
                if first in STATE:
                    break
            time.sleep(0.05)
        for period, cols in rest:
            spawn(period, cols)
    threading.Thread(target=_rest, daemon=True).start()


def main():
    load_events()
    _sweep_staged_frames()
    if not shutil.which("nvidia-smi"):
        print("note: nvidia-smi not found, GPU panel will degrade")
    # the GPU clock cap kept from the Machine view, set again (a reboot lost it), before any other job can run
    gpu_clock_at_start()
    start_samplers()
    if AGENT_PORT > 0:
        threading.Thread(target=agent_relay_thread, daemon=True).start()
    if DASH_PROXY_PORT > 0:
        if DASH_PROXY_PORT == PORT:
            raise SystemExit(f"COCKPIT_PROXY_PORT cannot share the cockpit port {PORT}")
        if DASH_PROXY_PORT == AGENT_PORT:
            raise SystemExit(f"COCKPIT_PROXY_PORT cannot share the agent relay port {AGENT_PORT}")
        # bound like the main server: nginx proxy manager reaches it on the same
        # address it reaches the page on; the secret header is what opens it
        psrv = Server((BIND, DASH_PROXY_PORT), ProxyHandler)
        threading.Thread(target=psrv.serve_forever, daemon=True).start()
        print(f"proxy listener on http://{BIND}:{DASH_PROXY_PORT} "
              + ("(COCKPIT_PROXY_OPEN=1: NO SECRET REQUIRED, every page on this port "
                 "is open to the network \u2014 close it with DASH_PROXY_OPEN=0)" if PROXY_OPEN else
                 ("(secret header required)" if MAGIC_SECRET else
                  "(NO COCKPIT_MAGIC_SECRET: this port answers 401 to everything)")))
    COCKPIT_LISTENERS[:] = cockpit_listeners()
    said: dict = {}
    ar.sync_all(COCKPIT_LISTENERS, said, say=lambda line: None)
    states = [ln.state for ln in COCKPIT_LISTENERS]
    on, off = [s for s in states if s["listening"]], [s for s in states if not s["listening"]]
    if all(s["addr"] == ar.LOOPBACK6 for s in on):
        # no address at all (the port is taken), or the loopback's IPv6 one alone, which is nobody's way in: ended, as it
        # always was, and the unit starts it again
        raise SystemExit("cockpit: " + "; ".join(s["error"] for s in off))
    say(f"Alzeo cockpit {VERSION} on " + ", ".join(f"http://{ar.literal(s['addr'])}:{PORT}" for s in on) + f" (repo: {REPO_DIR})"
        + ("  [DRY RUN: nothing is executed]" if DRY_RUN else ""))
    for s in off:
        # an address that is not there yet (Tailscale slower than the cockpit at boot) ended the process, which the
        # unit started again every 3 s until it was, with no page anywhere, the box's own screen included (2026-11-30)
        say(f"cockpit: {s['error']}; retrying")
    if BIND not in ("127.0.0.1", "localhost", "::1"):
        # Say it in the journal too: an action surface that reaches off the box
        # should never be a surprise found later in ss output.
        say(f"note: bound to {BIND}, so the cockpit is reachable from other "
            "machines. The API key is the only gate; keep this on a private "
            "network (a tailnet, a LAN you trust), not the open internet.")
    ar.keep_listening(COCKPIT_LISTENERS, lambda line: say(f"cockpit: {line}"), said=said)


if __name__ == "__main__":
    main()
