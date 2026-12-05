#!/usr/bin/env python3
"""A lane's checkpoint, made whole in the cache: the one copy of the fetch that install.sh,
install-image.sh, install-video.sh, install-kolibri.sh and switch-model.sh run, the text lanes
and Kolibri inside their serving image, the image and video lanes in their venv.

Until v1.31 there were seven copies, and they had drifted (found in review, 2026-10-14): only
the Kolibri ones checked that every shard an index names is in the cache before trusting a
snapshot, a switch to the image or video lane gave up at the first network error where every
installer retried, the image switch counted the room in GiB and Kolibri's in GB, and the Xet
exception the flash checkpoint needs lived in the text lanes' copies alone.

    ckpt-fetch.py REPO REV [--allow "PATTERN ..."] [--offline-first] [--need-gb N --free-gb N]
                           [--refs-main pin|fill] [--sha256 PATH=SHA256 ...]

--offline-first asks the cache before the network, and a snapshot every shard of which is there
answers without a single request (a cockpit Load on a box whose cache is complete, offline or
throttled). Without it the Hub is asked, which finds and fetches any missing file. A fetch is
refused before the first byte when the disk has no room for what it lacks of the revision, by the
Hub's own sizes, or, when the Hub does not give them, when --need-gb, less what the cache holds
of the repo, is over --free-gb. Five attempts, each resuming from the files already
whole, with the byte count of hf-progress.py when it is beside this file. --refs-main says what
becomes of refs/main, which a download by commit never writes and an offline unit that names
the repo resolves: pin points it at the commit fetched (the image and video installers and the
image switch: those units serve the repo by name, so refs/main is what they serve), fill writes
it only where it is missing or holds no commit and never moves one the box serves (the text
lanes, whose units name their revision and whose 1m unit resolves "main" offline, and the
video switch). Kolibri's units name their revision: neither. --sha256 pins files of the
revision by their sha256, each verified on the snapshot as it stands, fetched or whole in the
cache already: a file that does not hash to its pin is refused, whatever put it there (a pin
that moved upstream, a damaged cache). The snapshot's path is the last line printed.
"""
import argparse
import contextlib
import fnmatch
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import time

from huggingface_hub import constants, snapshot_download

ATTEMPTS = 5
# What a lane loads that nothing of its repository names, Inkling 2 Mini's draft head: the same table as lanes.sh's and
# the cockpit's registry.py (tests/test_ckpt_whole.py).
UNINDEXED = {"models--thinkingmachines--Inkling-2-Mini": "mtp.safetensors"}


def progress():
    """hf-progress.py, beside this file where the caller mounted it."""
    spec = importlib.util.spec_from_file_location(
        "hf_progress", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf-progress.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reporting(*args, **kwargs):
    """hf-progress.py's byte count while the rest comes; a progress line is never worth a download."""
    try:
        return progress().reporting(*args, **kwargs)
    except Exception:
        return contextlib.nullcontext()


def allowed(rel, allow):
    """huggingface_hub's own rule for allow_patterns (utils/_paths.py, filter_repo_objects):
    fnmatchcase on the path relative to the snapshot, a pattern ending in / meaning its content."""
    return not allow or any(fnmatch.fnmatchcase(rel, p + "*" if p.endswith("/") else p) for p in allow)


def complete(path, allow=None):
    """Every shard each index of the snapshot names is there (a file appears in a snapshot only
    once its blob is whole, and a link to a blob that is not counts as missing). huggingface_hub's
    own offline check sees a missing file only when it cached the repo's tree, which a download
    made with another tool or an older hub never wrote, and the engine then dies at every start.
    A snapshot without any index holds its weights in single files: one at least must be there.
    Only what the allow patterns cover counts: a snapshot keeps the index of a part a full pull
    began, as the reference box's MiniMax-H3 keeps Ref2VA's transformer index with none of its 13
    shards, beside the whole FL2VA partition its lane serves (found by the proof on the box,
    2026-10-14). What no index names is asked for as lanes.sh's ckpt_cached and the cockpit's
    registry.snapshot_complete ask for it (tests/test_ckpt_whole.py holds the three to one
    answer on every pinned layout): the other parts of a split whose index, which comes after
    them, is not there yet, and, in a diffusion repository (model_index.json), the weights of
    each folder that holds a config.json, a VAE in one file, and those it names by itself."""
    root = pathlib.Path(path)

    def served(name):
        return [p for p in root.rglob(name) if allowed(p.relative_to(root).as_posix(), allow)]
    indexes, weights = served("*.safetensors.index.json"), served("*.safetensors")
    for part in weights:
        m = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.safetensors", part.name)
        if m and not (part.parent / (m[1] + ".safetensors.index.json")).is_file() and not all(
                (part.parent / f"{m[1]}-{i:05d}-of-{m[2]}.safetensors").exists() for i in range(1, int(m[2]) + 1)):
            return False
    extra = [UNINDEXED[root.parent.parent.name]] if root.parent.parent.name in UNINDEXED else []
    if (root / "model_index.json").is_file():
        # the weights it names by itself (MiniMax-H3-Image's fused heads)
        extra += re.findall(r'"([^"\\]+\.safetensors)"', (root / "model_index.json").read_text(errors="replace"))
        for config in served("config.json"):
            files = list(config.parent.rglob("*.safetensors"))
            if config.parent != root and not (files and all(f.exists() for f in files)):
                return False
    if any(allowed(n, allow) and not (root / n).exists() for n in extra):
        return False
    if not indexes:
        return any(p.exists() for p in weights)
    for index in indexes:
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
        if not shards or not all((index.parent / s).exists() for s in shards):
            return False
    return True


def download(repo, rev, kw):
    """snapshot_download, with the one exception to the Xet ban (HF_HUB_DISABLE_XET=1, which every
    caller sets: the Xet backend stalled silently on the reference box, 0-8 MB/s against 89 on
    the classic CDN). The classic CDN refuses any single file over MAX_HTTP_DOWNLOAD_SIZE
    (50,000,000,000 bytes) and says so in a ValueError naming hf_xet. One target ships such a
    file: nvidia/Qwen3.8-Flash-Next-NVFP4 carries its n-gram table as one 53.7 GB safetensors.
    Without this, that target cannot be fetched at all (seen 2026-09-18, 74 GB of the 124 left
    in cache). Xet is turned back on only for the repo the CDN just refused, and off again right
    after, so every other file keeps the transfer path that measured 89 MB/s against its 0-8."""
    try:
        return snapshot_download(repo, revision=rev, **kw)
    except Exception as e:
        if "too large to be downloaded" not in str(e) or not getattr(constants, "HF_HUB_DISABLE_XET", False):
            raise
        print("a file is over the classic CDN limit; retrying this repo with Xet", flush=True)
        constants.HF_HUB_DISABLE_XET = False
        try:
            return snapshot_download(repo, revision=rev, **kw)
        finally:
            constants.HF_HUB_DISABLE_XET = True


def whole_here(repo, rev, kw):
    """The revision's folder in the cache when it is whole there, None otherwise."""
    try:
        path = snapshot_download(repo, revision=rev, local_files_only=True, **kw)
        return path if complete(path, kw.get("allow_patterns")) else None
    except Exception:
        return None


def left_to_fetch(repo, rev, kw):
    """The bytes of this revision's files that the cache does not hold, by the sizes the Hub gives; None when it does not
    answer, or gives no size for one of them: never what a fetch waits on."""
    try:
        mod = progress()
        sizes, unsized, blobs = mod.revision_sizes(repo, rev, kw.get("allow_patterns"), timeout=20)
        return max(sum(sizes.values()) - mod.bytes_here(blobs, sizes), 0) if sizes and not unsized else None
    except Exception:
        return None


def disk_left(path):
    """What the disk of a path has left, in bytes, at the nearest folder of it that exists; None when it cannot be read."""
    while not os.path.exists(path) and os.path.dirname(path) != path:
        path = os.path.dirname(path)
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize
    except OSError:
        return None


def room(repo, rev, kw, need_gb, free_gb, known=False):
    """Refused before the first byte rather than stopped by a full disk halfway. First by what this
    revision lacks (left_to_fetch), with a twentieth more, 1 GB at most, on the disk as it is: the
    blobs of the repository's other revisions do not count, as they did for a pin that moved, whose
    old revision was whole (2026-11-30). Without the Hub's sizes, what the cache
    already holds of the repo comes off the need: a fetch that stopped resumes from there. In
    bytes: the need is the callers' GB (10^9, as the Hub states repository sizes) and the free
    side df -BG's GiB. The copies before subtracted what the cache held in GB in one (Kolibri's)
    and in GiB in the other (the image switch's), against the same GiB of df."""
    lacks = left_to_fetch(repo, rev, kw)
    if lacks is not None:
        free = free_gb * 2**30 if free_gb else disk_left(constants.HF_HUB_CACHE)
        if lacks and free is not None and free < lacks + min(lacks // 20, 10**9):
            # refused, unless it is whole (known: looked for already): in a cache with no links (exFAT, a share), the blobs
            # say nothing of it
            if not known and whole_here(repo, rev, kw) is not None:
                return
            raise SystemExit(f"{free // 2**30} GiB free in the cache, and {repo} needs about {-(-lacks // 10**9)} GB more: "
                             "free some space first")
        return
    if not free_gb:
        return
    blobs = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "blobs")
    have = sum(e.stat().st_size for e in os.scandir(blobs) if e.is_file()) if os.path.isdir(blobs) else 0
    rest = max(need_gb * 10**9 - have, 10**9)
    if free_gb * 2**30 < rest:
        if not known and whole_here(repo, rev, kw) is not None:
            return
        raise SystemExit(f"{free_gb} GiB free in the cache, and {repo} needs about {-(-rest // 10**9)} GB more: "
                         "free some space first")


def pinned(path, specs):
    """Each PATH=SHA256 of the snapshot, verified: a file that does not hash to its pin is refused
    whatever put it in the cache (a pin that moved upstream, a damaged blob), with both digests
    said. The digest is of the file's bytes, the whole file, as the Hub's LFS pointers carry it."""
    for spec in specs:
        rel, _, want = spec.partition("=")
        if not re.fullmatch(r"[0-9a-f]{64}", want):
            raise SystemExit(f"--sha256 {spec}: SHA256 must be 64 lowercase hexadecimal characters")
        f = os.path.join(path, rel)
        if not os.path.isfile(f):
            raise SystemExit(f"--sha256: {rel} is not in the snapshot at {path}: the pin names a file the revision does not hold")
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        got = h.hexdigest()
        if got != want:
            raise SystemExit(f"{rel}: sha256 {got}, the pin says {want}: refused, the file is not the one pinned")


def refs_main(path, rev, mode):
    """refs/main, which an offline unit naming the repo resolves and a download by commit never
    writes: pin points it at the commit fetched, fill writes it where it is missing or holds no
    commit and never moves one that does."""
    if not mode:
        return
    sha = os.path.basename(path.rstrip("/"))
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return
    ref = os.path.join(os.path.dirname(os.path.dirname(path.rstrip("/"))), "refs", "main")
    old = open(ref).read().strip() if os.path.exists(ref) else ""
    if mode == "pin":
        if rev != sha or old == sha:
            return
    elif re.fullmatch(r"[0-9a-f]{40}", old):
        return
    os.makedirs(os.path.dirname(ref), exist_ok=True)
    with open(ref, "w") as f:
        f.write(sha)
    print(f"refs/main -> {sha[:12]}" + (f" (was {old[:12]})" if old else ""), flush=True)


def gb(value):
    """A whole number of GB, and none when the caller's df could not answer (an empty value):
    no room check then, as before."""
    return int(value) if value.strip() else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("repo")
    ap.add_argument("rev")
    ap.add_argument("--allow", default="", help="allow patterns, space separated (the whole repo when empty)")
    ap.add_argument("--offline-first", action="store_true")
    ap.add_argument("--need-gb", type=gb, default=0)
    ap.add_argument("--free-gb", type=gb, default=0)
    ap.add_argument("--refs-main", choices=("pin", "fill"))
    ap.add_argument("--sha256", action="append", default=[], metavar="PATH=SHA256",
                    help="a file of the revision pinned by its sha256, verified on the snapshot as it stands")
    a = ap.parse_args()
    kw = {"allow_patterns": a.allow.split()} if a.allow.split() else {}
    path = None
    if a.offline_first:
        path = whole_here(a.repo, a.rev, kw)
        if path is None:
            print("not complete in the cache, fetching the rest", flush=True)
    if path is None:
        room(a.repo, a.rev, kw, a.need_gb, a.free_gb, known=a.offline_first)
        with reporting(a.repo, revision=a.rev, **kw):
            for attempt in range(1, ATTEMPTS + 1):  # a new attempt keeps every file already whole
                try:
                    path = download(a.repo, a.rev, kw)
                    break
                except Exception as e:
                    if attempt == ATTEMPTS:
                        raise
                    print(f"download interrupted ({type(e).__name__}), resuming ({attempt}/{ATTEMPTS})...", flush=True)
                    time.sleep(10)
    pinned(path, a.sha256)
    refs_main(path, a.rev, a.refs_main)
    print(path, flush=True)


if __name__ == "__main__":
    main()
