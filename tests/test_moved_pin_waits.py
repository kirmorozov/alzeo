#!/usr/bin/env python3
"""A checkpoint pin that moves in the image and video lanes waits for the lane's Load, like every lane's.

Their units serve a repository by its name, offline, so refs/main is what they serve and no revision is in the unit: an
update whose pin had moved saw nothing missing and downloaded 34 or 145 GB on the spot ("An update downloads nothing
large"), and a Load, which reads refs/main before the pin, never fetched the new one (found in an audit, 2026-11-30, with no
pin moved since the waits came in, v1.52.0). The unit names its revision now, in a line of its own that systemd and the
engine do not read (X-Checkpoint=). lanes.sh's own functions and switch-model.sh's own lines run here."""
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dashboard"))
import registry as rg  # noqa: E402

OLD, NEW = "1" * 40, "2" * 40
SWITCH = (REPO / "switch-model.sh").read_text()
BASE, TURBO, H3 = "Qwen/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1-Turbo", "MiniMaxAI/MiniMax-H3"
LANE = {BASE: "image", TURBO: "image", H3: "video"}


class Box:
    def __init__(self):
        self.d = pathlib.Path(tempfile.mkdtemp(prefix="moved-pin-"))
        self.hf, self.cfg, self.bin = self.d / "hf", self.d / "config", self.d / "bin"
        for p in (self.hf, self.cfg, self.bin):
            p.mkdir()
        for name, body in (("sudo", 'exec "$@"'), ("docker", "exit 0")):
            (self.bin / name).write_text(f"#!/bin/bash\n{body}\n")
            (self.bin / name).chmod(0o755)

    def snapshot(self, repo, rev, refs_main=True):
        base = self.hf / "hub" / ("models--" + repo.replace("/", "--"))
        part = "FL2VA/" if repo == H3 else ""
        (base / "snapshots" / rev / part / "transformer").mkdir(parents=True)
        for f, text in (("model_index.json", "{}"), (part + "transformer/config.json", "{}"),
                        (part + "transformer/diffusion_pytorch_model.safetensors", "w")):
            (base / "snapshots" / rev / f).write_text(text)
        if refs_main:
            (base / "refs").mkdir(exist_ok=True)
            (base / "refs" / "main").write_text(rev)

    def unit(self, repo, rev):
        """The lane's unit as its installer renders it: the substitutions of its own sed."""
        lane = LANE[repo]
        text = (REPO / f"install-{lane}.sh").read_text()
        block = text[text.index('sed -e "s|__USER__|'):]
        block = block[:block.index('"$HERE/$UNIT.template" > "$RENDER"') + len('"$HERE/$UNIT.template" > "$RENDER"')]
        out = self.d / f"rendered-{rev[:4]}-{lane}"
        script = (f'set -euo pipefail\nHERE="{REPO}"; UNIT=qwen38-{lane}.service; RENDER="{out}"; MODEL="{repo}"; MODEL_REV="{rev}"; HF_CACHE="{self.hf}"\n'
                  f'LANE_DIR="{self.d}/lane"; VENV="{self.d}/lane/venv"; PORT=30020; VARIANT=fl2va; HOME="{self.d}"\n'
                  + "".join(f"{v}=127.0.0.1; {v.replace('BIND', 'IP_DENY')}=any; {v.replace('BIND', 'IP_ALLOW')}=localhost\n" for v in ("IMAGE_BIND", "VIDEO_BIND"))
                  + block + "\n")
        self.bash(script)
        return out

    def bash(self, script, **env):
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                           env={"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.d), "CONFIG_DIR": str(self.cfg), **env})
        assert r.returncode == 0, r.stderr + r.stdout
        return r.stdout

    def needs(self, unit):
        out = self.bash(f'set -euo pipefail; . "{REPO}/lanes.sh"; unit_needs "{unit}"')
        return [ln for ln in out.splitlines() if ln.startswith("checkpoint ")]

    def put(self, new, installed, **env):
        return self.bash(f'set -euo pipefail; . "{REPO}/lanes.sh"; unit_put "{new}" "{installed}"', PENDING_PUT="1", **env).split()[-1]


class AMovedPinWaits(unittest.TestCase):
    def test_the_unit_says_the_revision_it_serves(self):
        for repo in LANE:
            with self.subTest(repo=repo):
                b = Box()
                b.snapshot(repo, OLD)
                self.assertEqual(b.needs(b.unit(repo, OLD)), [])
                self.assertEqual(b.needs(b.unit(repo, NEW)), [f"checkpoint {repo}@{NEW}"])
                b.snapshot(repo, NEW, refs_main=False)
                self.assertEqual(b.needs(b.unit(repo, NEW)), [])

    def test_an_update_with_a_moved_pin_leaves_the_lane_as_it_is(self):
        for repo in LANE:
            with self.subTest(repo=repo):
                b = Box()
                b.snapshot(repo, OLD)
                installed = b.d / f"qwen38-{LANE[repo]}.service"
                installed.write_text(b.unit(repo, OLD).read_text())
                before = installed.read_text()
                self.assertEqual(b.put(b.unit(repo, NEW), installed), "pending")
                self.assertEqual(installed.read_text(), before)
                pend = b.cfg / "pending" / installed.name
                self.assertIn(f"X-Checkpoint={repo}@{NEW}", pend.read_text())
                self.assertEqual(pathlib.Path(str(pend) + ".needs").read_text(), f"checkpoint {repo}@{NEW}\n")
                b.snapshot(repo, NEW, refs_main=False)
                self.assertEqual(b.put(b.unit(repo, NEW), installed), "new", "here: it goes in place, and its restart is owed")

    def test_the_line_alone_owes_no_restart(self):
        # the update that brings the line in: the engine reads none of it and the revision is the one refs/main names
        b = Box()
        b.snapshot(BASE, OLD)
        new = b.unit(BASE, OLD)
        text = new.read_text()
        note = text[text.index("# The revision it serves"):text.index("ExecStart=")]
        installed = b.d / "qwen38-image.service"
        installed.write_text(text.replace(note, ""))            # a unit of v1.59.0: neither the line nor what says it
        os.utime(installed, (1_700_000_000, 1_700_000_000))
        self.assertEqual(b.put(new, installed), "deps")
        self.assertEqual((installed.read_text(), int(installed.stat().st_mtime)), (text, 1_700_000_000))
        self.assertEqual(b.put(new, installed), "same")
        installed.write_text(text.replace(note, "").replace("--performance-mode speed", "--performance-mode quality"))
        self.assertEqual(b.put(new, installed), "new", "a change the engine reads beside it is one")

    def test_a_line_that_names_another_repository_is_not_read(self):
        b = Box()
        b.snapshot(BASE, OLD)
        u = b.unit(BASE, NEW)
        u.write_text(u.read_text().replace(f"X-Checkpoint={BASE}@", f"X-Checkpoint={TURBO}@"))
        self.assertEqual(b.needs(u), [], "refs/main of what it serves")

    def test_systemd_does_not_read_the_line(self):
        for lane in ("image", "video"):
            text = (REPO / f"qwen38-{lane}.service.template").read_text()
            self.assertEqual(len(re.findall(r"^X-[A-Za-z]+=", text, re.M)), 1)     # a key of the X- prefix is an extension


class TheLoadFetchesWhatWaits(unittest.TestCase):
    """The revision a switch fetches, by its own lines: the waiting unit's when one waits, else what refs/main names."""

    def rev(self, repo, waits, refs=OLD, names=NEW, fetch_only=0):
        b = Box()
        if refs:
            b.snapshot(repo, refs)
        lane = LANE[repo]
        src = b.unit(repo, names)
        if lane == "image":
            start, end = SWITCH.index('  IMG_REV=""\n'), SWITCH.index('  if [ "$IMG_MODEL" = "$IMAGE_TURBO_PIN" ]; then', SWITCH.index('  IMG_REV=""\n'))
            head = (f'IMG_MODEL="{repo}"; IMAGE_UNIT="{b.d}/in-place"; IMG_SRC="{src if waits else b.d / "in-place"}"; '
                    f'IMG_MODEL_DIR="{b.hf}/hub/models--{repo.replace("/", "--")}"\n'
                    f'IMAGE_MODEL_PIN={BASE}; IMAGE_MODEL_PIN_REV={"a" * 40}; IMAGE_TURBO_PIN={TURBO}; IMAGE_TURBO_PIN_REV={"b" * 40}\n')
            tail = 'echo "$IMG_REV"' + (' "$IMG_REFS"' if fetch_only else '')
        else:
            start, end = SWITCH.index('  VID_REV=""'), SWITCH.index("  # Room first, the law the text branch learned", SWITCH.index('  VID_REV=""'))
            head = (f'VID_MODEL="{repo}"; VIDEO_UNIT="{b.d}/in-place"; VID_SRC="{src if waits else b.d / "in-place"}"; REPO_DIR="{REPO}"\n'
                    f'VID_MODEL_DIR="{b.hf}/hub/models--{repo.replace("/", "--")}"; die(){{ echo "DIE $*"; exit 1; }}\n')
            tail = 'echo "$VID_REV ${VID_REFS:-}"'
        return b.bash(f'set -euo pipefail; FETCH_ONLY={fetch_only}\n. "{REPO}/lanes.sh"\n' + head + SWITCH[start:end] + tail).split()

    def test_the_waiting_units_revision_comes_before_refs_main(self):
        self.assertEqual(self.rev(BASE, True), [NEW])
        self.assertEqual(self.rev(TURBO, True), [NEW])
        self.assertEqual(self.rev(H3, True), [NEW, "pin"], "and refs/main, which the unit serves, is moved to it")

    def test_a_download_moves_nothing_the_unit_in_place_serves(self):
        """Library's Download of a lane whose update waits: the revision comes, refs/main stays (found in review, 2026-11-30)."""
        self.assertEqual(self.rev(BASE, True, fetch_only=1), [NEW, "fill"])
        self.assertEqual(self.rev(H3, True, fetch_only=1), [NEW, "fill"])

    def test_with_nothing_waiting_the_box_keeps_what_refs_main_names(self):
        self.assertEqual(self.rev(BASE, False), [OLD])
        self.assertEqual(self.rev(H3, False), [OLD, "fill"], "never moved")

    def test_a_waiting_unit_that_names_a_branch_leaves_refs_main_to_say(self):
        # IMAGE_MODEL_REV=main, or VIDEO_MODEL_REV=main: the box's own commit of it
        self.assertEqual(self.rev(BASE, True, names="main"), [OLD])
        self.assertEqual(self.rev(H3, True, names="main"), [OLD, "fill"])

    def test_with_no_refs_main_the_pin(self):
        self.assertEqual(self.rev(BASE, False, refs=None), ["a" * 40])
        pin = rg.parse_pins((REPO / "install-video.sh").read_text())["VIDEO_MODEL_PIN_REV"]
        self.assertEqual(self.rev(H3, False, refs=None), [pin, "fill"])

    def test_the_video_fetch_passes_the_mode(self):
        self.assertIn('--offline-first --refs-main "$VID_REFS"', SWITCH)

    def test_a_switch_between_the_two_checkpoints_moves_the_line_too(self):
        b = Box()
        b.snapshot(BASE, OLD)
        start = SWITCH.index("  # The unit names one checkpoint; a switch between the lane's two rewrites that name and")
        block = SWITCH[start:SWITCH.index("  # Which text lane this box served", start)]
        unit = b.d / "qwen38-image.service"
        unit.write_text(b.unit(BASE, OLD).read_text())
        b.bash(f'set -euo pipefail\n. "{REPO}/lanes.sh"\nIMAGE_UNIT="{unit}"; IMAGE_UNIT_NAME=qwen38-image.service; IMG_STAGE="{b.d}/stage"\n'
               f'IMG_CUR={BASE}; IMG_MODEL={TURBO}; IMG_REV={NEW}; IMAGE_MODEL_PIN={BASE}; IMAGE_TURBO_PIN={TURBO}; IMG_BEFORE_TURBO="{b.d}/note"\n'
               'systemctl(){ :; }\nsudo(){ [ "$1" = systemctl ] || "$@"; }\n' + block)
        text = unit.read_text()
        self.assertIn(f"--model-path {TURBO} ", text)
        self.assertIn(f"\nX-Checkpoint={TURBO}@{NEW}\n", text)
        self.assertNotIn(f"{BASE}@", text)


if __name__ == "__main__":
    unittest.main()
