#!/usr/bin/env python3
"""Where the Flash FP4-Local lane's engine reads its n-gram (PLE) table from, and the copy that puts
it there.

The table of nvidia/Qwen3.8-Flash-Next-FP4-Local (26.8 GiB) lives inside seven of the checkpoint's
21 files, and vLLM reads it in place at every token, rows at random over io_uring. Read from a USB
SSD (the reference box's cache, 2026-10-19), a request alone got 15.7 tokens a second and eight
together 15.6 in all; with the same seven files on the internal NVMe, 23.4 and 77.7, and the first
token of a 1,024-token prompt came twice as fast (1.49 s against 0.75). The weights the engine loads once at boot can stay
where the cache is: only the table is read at every token. Hasan's choice (2026-10-20): the table is
read where the cache is when the cache is on the disk of the home directory (a new box's default),
and otherwise from copies of those files in a folder of the home directory, which the unit mounts
over the cache's own, file by file. The cache itself is never touched.

    ple-table.py HF_CACHE REPO REV --home HOME [--dir DIR] [--replace BLOB REPO REV FILE] plan     what goes where, in bytes
    ple-table.py HF_CACHE REPO REV --home HOME [--dir DIR] [--replace BLOB REPO REV FILE] copy     make the copies whole
    ple-table.py HF_CACHE REPO REV --home HOME [--dir DIR] [--replace BLOB REPO REV FILE] mounts   the unit's -v arguments, one line
    ple-table.py HF_CACHE REPO REV --home HOME [--dir DIR] [--replace BLOB REPO REV FILE] named    the same line, the copies there or not
    ple-table.py HF_CACHE REPO REV --home HOME [--dir DIR] check    the folder refused or not, no checkpoint needed
    ple-table.py HF_CACHE REPO REV --home HOME [--dir DIR] --need-gb N room
                                                                   the copies' room on their disk, before any download

--dir is FLASH_LOCAL_PLE_DIR: a folder for the copies whatever disk the cache is on, or "none" to
read the table where the cache is, never a folder inside the cache, and its path one a unit can carry
(install.sh's rule). Without it, HOME/flash-local-ple
when the cache is on another disk than HOME. A copy is made as NAME.part, checked against its blob's
name (the sha256 of its content, as the Hub's cache names every large file) and only then renamed: a
copy cut short is never mounted. A copy already there is checked the same way at every copy. The
folder's .qwen38-ple-copies lists the copies this tool keeps there, and copy removes those of them no
file of the table names any more (an earlier revision's), and nothing else: a file named like a blob
that it did not make stays, whatever its name (found in review, 2026-10-20: it removed every such
file, the blobs of a model included). Exit status 2: the checkpoint is not whole in the cache.

--replace BLOB REPO REV FILE: another repository's file served over one of the checkpoint's blobs
(the retrained MTP head of diffbot's repository, over the checkpoint's own shard that holds it): the
copy made for that blob is this file, named by its own sha256, on the same disk as the table's other
copies, and the mount's target stays the checkpoint's blob, its source is replaced, no second mount.
Read where the cache is, the replaced blob gets its one mount too, its source the file in the cache
itself. Exit status 2: the replacing file is not in the cache either.
"""
import argparse
import errno
import hashlib
import json
import os
import pathlib
import pwd
import re
import shutil
import sys

BLOB = re.compile(r"^[0-9a-f]{64}$")
CONTAINER_HUB = "/root/.cache/huggingface/hub"
# the copies this tool keeps in the folder, one name a line: the only files it ever removes there
OURS = ".qwen38-ple-copies"
# install.sh's rule for every path a unit carries: in a docker -v inside a quoted bash -c line, and in
# systemd's own syntax, a space, a colon, a quote, a $ or a % broke the unit it went into
PLAIN = re.compile(r"/[A-Za-z0-9._/+@-]*")


def table_files(snapshot: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    """(the file's path in the snapshot, its blob), for every file holding a tensor of the table."""
    index = snapshot / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    names = sorted({f for t, f in weight_map.items() if ".ngram_embedding." in t})
    if not names:
        raise SystemExit(f"{index} names no n-gram table: is this the FP4-Local checkpoint?")
    out = []
    for name in names:
        link = snapshot / name
        blob = link.resolve()
        if not blob.is_file() or not BLOB.match(blob.name):
            print(f"{link} is not in the cache as a blob: fetch the checkpoint first", file=sys.stderr)
            sys.exit(2)
        out.append((name, blob))
    return out


def where(args, blobs_dir: pathlib.Path) -> pathlib.Path | None:
    """The folder of the copies, or None: the table is read where the cache is."""
    if args.dir == "none":
        return None
    if args.dir:
        folder = pathlib.Path(args.dir)
        if not PLAIN.fullmatch(args.dir):
            raise SystemExit(f"FLASH_LOCAL_PLE_DIR={args.dir}: the lane's unit cannot carry that path. Use an absolute"
                             " path of letters, digits and . _ / + @ - only, as for HF_CACHE.")
        # inside the cache, the copies would be the cache's own files (its blobs folder), or files the
        # Hub's tools take for the cache's
        cache = pathlib.Path(args.hf_cache).resolve()
        if folder.resolve() == cache or cache in folder.resolve().parents:
            raise SystemExit(f"FLASH_LOCAL_PLE_DIR={args.dir} is inside the Hugging Face cache ({args.hf_cache}):"
                             " the copies go in a folder outside it, or FLASH_LOCAL_PLE_DIR=none reads the table"
                             " where the cache is")
        return folder
    if os.stat(blobs_dir).st_dev == os.stat(args.home).st_dev:
        return None
    return pathlib.Path(args.home) / "flash-local-ple"


def kept(folder: pathlib.Path) -> set[str]:
    """The names of the copies this tool keeps in the folder."""
    try:
        return {n for n in (folder / OURS).read_text().split() if BLOB.match(n)}
    except OSError:
        return set()


def keep_list(folder: pathlib.Path, names: set[str]) -> None:
    part = folder / (OURS + ".part")
    part.write_text("".join(n + "\n" for n in sorted(names)))
    part.rename(folder / OURS)


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def existing(path: pathlib.Path) -> pathlib.Path:
    while not path.exists():
        path = path.parent
    return path


def whole_copy(copy: pathlib.Path, blob: pathlib.Path) -> bool:
    """A copy is there when it is a file of its original's size: an empty one, which the unit's
    check refuses at every start, or one cut short, was taken for there and mounted (found in
    review, 2026-10-20); its sha256 is the copy's own check, too slow for a mount line."""
    try:
        return copy.is_file() and copy.stat().st_size == blob.stat().st_size
    except OSError:
        return False


def writable_folder(folder: pathlib.Path) -> None:
    """The copies' folder, made when missing; one this user cannot make or write into is said with
    what gives it back. A start of v1.37.0 that found the whole folder missing made it, as root,
    and every Load ended in a traceback, or in advice that did not fit its cause (found in review,
    2026-10-20)."""
    user = pwd.getpwuid(os.getuid()).pw_name
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f"{folder} could not be made ({e.strerror}): set FLASH_LOCAL_PLE_DIR to a folder {user} can"
                         " write into, or FLASH_LOCAL_PLE_DIR=none to read the table where the cache is") from None
    if os.access(folder, os.W_OK | os.X_OK):
        return
    try:
        read_only = bool(os.statvfs(folder).f_flag & os.ST_RDONLY)
    except OSError:
        read_only = False
    if read_only:
        remedy = "its disk is mounted read-only: mount it read-write"
    elif folder.stat().st_uid != os.getuid():
        remedy = f"a start that found it missing may have made it, as root: give it back with sudo chown {user}: {folder}"
    else:
        remedy = f"it is {user}'s, without the right to write: chmod u+w {folder}"
    raise SystemExit(f"{folder} is not writable by {user}: {remedy}, then Load the lane again")


def replacement(args):
    """(the checkpoint blob replaced, the folder of the replacing repository, its blob) or None, from
    --replace BLOB REPO REV FILE: the file must be in the cache as a blob of that repository (the sha256
    of its content, as the Hub names every large file), else exit 2, as a checkpoint not fetched yet."""
    if not args.replace:
        return None
    rblob, rrepo, rrev, rfile = args.replace
    if not BLOB.fullmatch(rblob):
        raise SystemExit(f"--replace: {rblob} is not a blob name (64 hexadecimal characters)")
    rdir = pathlib.Path(args.hf_cache) / "hub" / ("models--" + rrepo.replace("/", "--"))
    link = rdir / "snapshots" / rrev / rfile
    if not link.is_file():
        if args.replace_sha256 and args.action in ("mounts", "named"):
            # not fetched yet, its sha256 pinned (--replace-sha256): where its Load puts it, the blob the Hub's cache
            # names by that sha256. An update renders the unit before it (--units-only): rendered without it, the unit
            # lacked nothing, and the update went on to the install whole and downloaded its 4.86 GB (proof of v1.61.0
            # on the reference box, 2026-12-03, against decisions 1404 and 1408 to 1410); named, the new unit lacks it
            # (lanes.sh's unit_needs) and waits for the Load, which fetches it (mounts refuses: a copy is missing)
            return rblob, rdir, (rdir / "blobs").resolve() / args.replace_sha256
        print(f"no {rfile} of {rrepo} @ {rrev[:12]} in {args.hf_cache}: fetch it first", file=sys.stderr)
        sys.exit(2)
    blob = link.resolve()
    # the cache may be reached through a link (on another disk: ~/.cache/huggingface -> /mnt/ssd/huggingface):
    # the blob resolves past it, so the folder it must be in is resolved too (proof of v1.61.0, 2026-12-03)
    if not blob.is_file() or not BLOB.fullmatch(blob.name) or (rdir / "blobs").resolve() not in blob.parents:
        raise SystemExit(f"{link} does not resolve to a blob of {rrepo}'s cache: fetch it again")
    return rblob, rdir, blob


def room(args, repo_dir: pathlib.Path) -> None:
    """The room the copies need on their folder's disk, said before anything is downloaded: the copy
    refused only after the checkpoint's 102 GB were fetched (found in review, 2026-10-20). With the
    checkpoint in the cache, the copies missing; before it, --need-gb, the table's size."""
    folder = where(args, existing(repo_dir / "blobs"))
    if folder is None:
        print("the table is read where the cache is: no copy to make room for")
        return
    need = args.need_gb * 10 ** 9
    snapshot = repo_dir / "snapshots" / args.rev
    if (snapshot / "model.safetensors.index.json").is_file():
        try:
            need = sum(b.stat().st_size for _, b in table_files(snapshot) if not whole_copy(folder / b.name, b))
        except SystemExit:
            pass              # not whole yet: the table's size, as before the download
    free = shutil.disk_usage(existing(folder)).free
    if free < need + (1 << 30):
        raise SystemExit(f"{free // 10 ** 9} GB free under {folder}, and the copies of the n-gram table need about"
                         f" {need // 10 ** 9 + 1} GB there: free some space, set FLASH_LOCAL_PLE_DIR to a folder on a"
                         " disk with the room, or FLASH_LOCAL_PLE_DIR=none to read the table where the cache is"
                         " (slower, docs/external-disk.md)")
    print(f"room for the table's copies under {folder}: {free // 10 ** 9} GB free, about {need // 10 ** 9 + 1} GB needed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("hf_cache")
    ap.add_argument("repo")
    ap.add_argument("rev")
    ap.add_argument("--home", required=True)
    ap.add_argument("--dir", default="")
    ap.add_argument("--replace", nargs=4, metavar=("BLOB", "REPO", "REV", "FILE"), default=None,
                    help="serve another repository's FILE over the checkpoint's blob BLOB")
    ap.add_argument("--replace-sha256", default=None, metavar="SHA256",
                    help="with --replace, FILE's pinned sha256: before it is fetched, mounts and named name where it goes")
    ap.add_argument("--need-gb", type=int, default=0)
    ap.add_argument("action", choices=("plan", "copy", "mounts", "named", "check", "room"))
    args = ap.parse_args()
    if args.replace and not BLOB.fullmatch(args.replace[0]):
        raise SystemExit(f"--replace: {args.replace[0]} is not a blob name (64 hexadecimal characters)")
    if args.replace_sha256 and (not args.replace or not BLOB.fullmatch(args.replace_sha256)):
        raise SystemExit("--replace-sha256 takes the 64 hexadecimal characters of --replace's FILE, with --replace")
    repo_dir = pathlib.Path(args.hf_cache) / "hub" / ("models--" + args.repo.replace("/", "--"))
    if args.action == "check":
        # the folder chosen, refused before the installer keeps it for the runs after; no checkpoint needed
        if args.dir and args.dir != "none":
            where(args, repo_dir / "blobs")
        return
    if args.action == "room":
        room(args, repo_dir)
        return
    snapshot = repo_dir / "snapshots" / args.rev
    if not (snapshot / "model.safetensors.index.json").is_file():
        print(f"no snapshot of {args.repo} @ {args.rev[:12]} in {args.hf_cache}: fetch the checkpoint first",
              file=sys.stderr)
        sys.exit(2)
    files = table_files(snapshot)
    rep = replacement(args)
    # (the blob mounted over, the blob served for it): the replaced one is the other repository's file
    serving = [(b, rep[2]) if rep and b.name == rep[0] else (b, b) for _, b in files]
    folder = where(args, repo_dir / "blobs")
    # the size of what is served, which plan and copy say: mounts and named may name a file not fetched yet, of no size
    total = sum(src.stat().st_size for _, src in serving) if args.action in ("plan", "copy") else 0
    if args.action == "plan":
        if folder is None:
            print(f"in place: {len(files)} files, {total} bytes, read from {repo_dir / 'blobs'}")
            return
        missing = sum(src.stat().st_size for _, src in serving if not whole_copy(folder / src.name, src))
        print(f"copies: {len(serving)} files, {total} bytes, {missing} to copy into {folder}")
        return
    if args.action in ("mounts", "named"):
        mount = f"{CONTAINER_HUB}/{repo_dir.name}/blobs"
        if folder is None:
            # read where the cache is: the replaced blob alone gets a mount, its source the file that
            # replaces it, in the cache itself, on the same disk as the table
            if rep:
                print(f"-v {rep[1] / 'blobs' / rep[2].name}:{mount}/{rep[0]}:ro")
            return
        absent = [src.name for _, src in serving if not whole_copy(folder / src.name, src)]
        if absent and args.action == "mounts":
            print(f"{len(absent)} copies are not in {folder}: run the copy first", file=sys.stderr)
            sys.exit(1)
        print(" ".join(f"-v {folder / src.name}:{mount}/{tgt.name}:ro" for tgt, src in serving))
        return
    if folder is None:
        print(f"the table is read in place, from {repo_dir / 'blobs'}: no copy")
        return
    writable_folder(folder)
    keep = {src.name for _, src in serving}
    ours = kept(folder)
    for (name, _), (_, src) in zip(files, serving):
        dest = folder / src.name
        # A start of v1.37.0 with this copy missing made Docker create a folder in its place, owned by
        # root (proved on the reference box, 2026-10-20), and the rename below then failed on every
        # Load, after copying gigabytes. An empty one goes, the folder around it being the user's; one
        # holding files is no copy to overwrite (found in the series' second review, 2026-10-20).
        if dest.is_dir() and not dest.is_symlink():
            try:
                dest.rmdir()
            except OSError as e:
                if e.errno in (errno.ENOTEMPTY, errno.EEXIST):
                    raise SystemExit(f"{dest} is a folder, not a copy of {name}, and it holds files: remove it"
                                     f" (sudo rm -r {dest}), then Load the lane again") from None
                raise SystemExit(f"{dest} is a folder, not a copy of {name}, and it could not be removed"
                                 f" ({e.strerror}): remove it (sudo rmdir {dest}), then Load the lane again") from None
            print(f"removed the empty folder {src.name[:12]}... left in a copy's place", flush=True)
        # listed before it is written: a copy cut short is this tool's to finish or remove
        ours.add(src.name)
        keep_list(folder, ours)
        # a copy already there is checked again (15 s for the seven on the reference box): one that
        # changed since would feed the model wrong embeddings without a single error
        if dest.is_file() and dest.stat().st_size == src.stat().st_size and sha256(dest) == src.name:
            continue
        part = folder / (src.name + ".part")
        free = shutil.disk_usage(folder).free
        if free < src.stat().st_size + (1 << 30):
            raise SystemExit(f"{free // 10**9} GB free under {folder}, {name} needs {src.stat().st_size // 10**9 + 1} GB:"
                             " free some space, or set FLASH_LOCAL_PLE_DIR")
        print(f"copying {name} ({src.stat().st_size / 10**9:.1f} GB) into {folder}", flush=True)
        shutil.copyfile(src, part)
        # on the disk before it takes its name, the folder's entry too: a power cut (this box has had
        # them) could leave a renamed copy empty or cut short, which a start then read (found in
        # review, 2026-10-20)
        with open(part, "rb") as f:
            os.fsync(f.fileno())
        if sha256(part) != src.name:
            part.unlink()
            raise SystemExit(f"the copy of {name} does not match its sha256: the cache's file may be damaged"
                             " (fetch it again), or the disk of the copy is failing")
        part.rename(dest)
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    for stale in sorted(ours - keep):
        for p in (folder / stale, folder / (stale + ".part")):
            if p.is_file():
                p.unlink()
                print(f"removed {p.name[:12]}..., a copy no file of this table names any more")
    keep_list(folder, keep)
    print(f"the table is read from {folder}: {len(serving)} files, {total / 10**9:.1f} GB, checked")


if __name__ == "__main__":
    main()
