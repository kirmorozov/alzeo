#!/usr/bin/env python3
"""A plain install installs every lane (v1.20).

Both text lanes (the one MODEL_CHOICE names serves; the other is installed beside it by
this same script, started again for that lane with QWEN38_SECONDARY), the image lane and
the video lane. Each one a run installs for the first time proves it serves, all of them
together at the end, with the served lane stopped once and proved again after. Each can
be left out with --no-<lane>, remembered in a marker file like --no-cockpit.

These run install.sh's own lines under its own shell options, against stubs and from a
throwaway HOME, or a copy of the whole script that ends before step 1: nothing reaches
the box the suite runs on.
"""
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import installer_wall as wall  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
TEXT = (REPO / "install.sh").read_text()


def between(start, end):
    s = TEXT.index(start)
    return TEXT[s:TEXT.index(end, s)]


def tmp(prefix):
    return pathlib.Path(tempfile.mkdtemp(prefix=prefix))


def stub(path, body):
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(0o755)


class EachLaneIsWantedUnlessLeftOut(unittest.TestCase):
    """lane_wanted, run as written: on by default, --no-<lane> turns it off for its run and writes
    nothing (a choice kept in a marker left the lane out of every later update, behind and unsaid:
    Hasan, 2026-10-22), an older release's marker brings it back once, said, and is removed (but by
    --plan), --with-<lane> wants it."""
    FUNC = (between("lane_title(){", "\n}\n") + "\n}\n"
            + between("lane_wanted(){", "\n}\n") + "\n}\n")

    def want(self, no, with_, marker=False, plan=0):
        cfg = tmp("lane-want-") / ".config" / "qwen38"
        if marker:
            cfg.mkdir(parents=True)
            (cfg / "image.off").write_text("left out\n")
        # PLAN_ONLY=0 and RECOMMENDED=0 as install.sh sets them before its flags (--plan leaves the
        # markers alone, --recommended removes them), and MEM_CLASS as its top reads it, here a 128 GB box
        script = (f'set -euo pipefail\nRECOMMENDED=0\nMEM_CLASS=128\nCONFIG_DIR="{cfg}"\nPLAN_ONLY={plan}\n{self.FUNC}\n'
                  f'lane_wanted image {no} {with_}\necho "WANT=$WANT"\n')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                           env={"PATH": "/usr/bin:/bin"})
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout, (cfg / "image.off")

    def test_a_plain_run_wants_it(self):
        out, mark = self.want(0, 0)
        self.assertIn("WANT=1", out)
        self.assertFalse(mark.exists())

    def test_no_leaves_it_out_of_its_run_and_writes_nothing(self):
        out, mark = self.want(1, 0)
        self.assertIn("WANT=0", out)
        self.assertFalse(mark.exists())

    def test_an_old_marker_brings_it_back_says_so_and_goes(self):
        out, mark = self.want(0, 0, marker=True)
        self.assertIn("WANT=1", out)
        self.assertIn("Your earlier --no-image is no longer remembered (left out): a --no-image counts for the run "
                      "that passes it only now, so the image (Qwen-Image 2.1) lane is back in this run. Pass --no-image on each run to "
                      "keep it out.", out)
        self.assertFalse(mark.exists())

    def test_plan_says_it_and_leaves_the_marker(self):
        out, mark = self.want(0, 0, marker=True, plan=1)
        self.assertIn("WANT=1", out)
        self.assertIn("Your earlier --no-image is no longer remembered", out)
        self.assertTrue(mark.exists())

    def test_with_brings_it_back(self):
        out, mark = self.want(0, 1, marker=True)
        self.assertIn("WANT=1", out)
        self.assertFalse(mark.exists())

    def test_on_a_64_gb_box_a_lane_it_cannot_hold_takes_its_old_marker_with_it(self):
        # the lane is left out whatever was asked, and an older release's --no- marker of it goes
        # too, unsaid, but by --plan (it stayed for good, found in review, 2026-10-23)
        for plan in (0, 1):
            with self.subTest(plan=plan):
                cfg = tmp("lane-want-64-") / ".config" / "qwen38"
                cfg.mkdir(parents=True)
                (cfg / "image.off").write_text("left out\n")
                script = (f'set -euo pipefail\nRECOMMENDED=0\nMEM_CLASS=64\nCONFIG_DIR="{cfg}"\nPLAN_ONLY={plan}\n'
                          f'TOO_BIG=()\nlane_fits(){{ return 1; }}\n{self.FUNC}\n'
                          'lane_wanted image 0 0\necho "WANT=$WANT TOO_BIG=${TOO_BIG[*]}"\n')
                r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                                   env={"PATH": "/usr/bin:/bin"})
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("WANT=0 TOO_BIG=image", r.stdout)
                self.assertNotIn("no longer remembered", r.stdout)
                self.assertEqual((cfg / "image.off").exists(), bool(plan))


class TheFlags(unittest.TestCase):
    """The flags reach lane_wanted before anything is downloaded: these copies stop at the
    refusal of --no-service with CONTEXT_MODE=1m, which comes right after it."""

    def run_install(self, *args):
        home = tmp("lane-flags-home-")
        env, record = wall.fenced_env(home=home, CONTEXT_MODE="1m")
        r = subprocess.run([wall.walled(), *args, "--no-service"], capture_output=True, text=True,
                           env=env, cwd=wall.cwd(), timeout=60)
        out = r.stdout + r.stderr
        self.assertNotIn(wall.WALL, out)
        self.assertEqual(wall.reached(record), [])
        return r.returncode, out, home / ".config" / "qwen38"

    def test_no_flag_is_remembered(self):
        for lane in ("image", "video", "flash", "27b", "kolibri"):
            rc, out, cfg = self.run_install(f"--no-{lane}")
            self.assertEqual(rc, 1, out)
            self.assertIn("CONTEXT_MODE=1m", out, "stopped at the refusal after the flags")
            self.assertFalse((cfg / f"{lane}.off").exists(), lane)

    def test_contradictions_are_refused(self):
        for lane in ("flash", "27b", "kolibri"):
            rc, out, cfg = self.run_install(f"--no-{lane}", f"--with-{lane}")
            self.assertEqual(rc, 1)
            self.assertIn(f"--no-{lane} and --with-{lane} contradict each other", out)
            self.assertFalse((cfg / f"{lane}.off").exists())


def converge(units, enabled, env, home=None):
    """A copy of install.sh that prints what it resolved and exits before step 1, with its
    units read from a directory the test owns and the box's commands fenced."""
    unit_dir = tmp("lane-units-")
    for name, text in units.items():
        (unit_dir / name).write_text(text)
    probe = 'echo "RESOLVED LANE=$LANE MODEL_CHOICE=$MODEL_CHOICE INSTALLED=$INSTALLED_CHOICE CONTEXT=$CONTEXT_MODE"; exit 97\n'
    at = 'step "1/10 Preflight checks"\n'
    text = TEXT.replace(at, probe + at, 1).replace(wall.UNITS, f"{unit_dir}/")
    assert "/etc/systemd" not in text[:text.index(probe)]
    copy = tmp("lane-walled-") / "install.sh"
    copy.write_text(text)
    copy.chmod(0o755)
    # the library install.sh sources from its own directory (since v1.30), units redirected too
    (copy.parent / "lanes.sh").write_text((REPO / "lanes.sh").read_text().replace("/etc/systemd/system", str(unit_dir)))
    home = home or tmp("lane-home-")
    fenv, record = wall.fenced_env(home=home, enabled=enabled, **env)
    r = subprocess.run([str(copy)], capture_output=True, text=True, env=fenv, cwd=wall.cwd(), timeout=60)
    return r.returncode, r.stdout + r.stderr, wall.reached(record)


UNC = "edp1096/Huihui-RadixArk-Qwen3.8-27B-abliterated-NVFP4"
SGL_UNIT = ("[Service]\nExecStart=/bin/bash -c 'exec /usr/bin/docker run --rm --name qwen38-sglang "
            "-v /home/x/.cache/huggingface:/root/.cache/huggingface lmsysorg/sglang@sha256:" + "a" * 64 +
            f" python3 -m sglang.launch_server --model-path {UNC} --revision 21565d389fe573a32c1c425e0c7ade204ddb2263"
            " --context-length 1010000 --host 127.0.0.1 --port 30000'\n")
SHARED = {"PORT": "30000", "HF_CACHE": "/home/x/.cache/huggingface", "ENGINE_BIND": "127.0.0.1",
          "PROXY_BIND": "0.0.0.0", "PROXY_PORT": "30001"}


class TheOtherTextLaneConvergesOnItsOwnUnit(unittest.TestCase):
    """The run for the other lane follows that lane's unit, not the enabled one, which is
    the lane its parent serves: on the reference box, the 27B beside a serving flash."""

    def test_the_27b_beside_a_serving_flash_keeps_its_target_and_mode(self):
        rc, out, reached = converge({"qwen38-sglang.service": SGL_UNIT,
                                     "qwen38-flash.service": "[Service]\nExecStart=/bin/bash /x/launch-flash.sh\n"},
                                    enabled=("qwen38-flash.service",),
                                    env={"QWEN38_SECONDARY": "27b", **SHARED})
        self.assertEqual(rc, 97, out)
        self.assertIn("RESOLVED LANE=27b MODEL_CHOICE=uncensored INSTALLED=27b CONTEXT=1m", out)
        self.assertEqual(reached, [])

    def test_a_new_flash_lane_beside_a_serving_27b_takes_the_target_it_is_given(self):
        rc, out, _ = converge({"qwen38-sglang.service": SGL_UNIT}, enabled=("qwen38-sglang.service",),
                              env={"QWEN38_SECONDARY": "flash", "MODEL_CHOICE": "flash", **SHARED})
        self.assertEqual(rc, 97, out)
        self.assertIn("RESOLVED LANE=flash MODEL_CHOICE=flash INSTALLED= CONTEXT=native", out)

    def test_it_never_installs_the_lane_its_parent_serves(self):
        rc, out, _ = converge({"qwen38-sglang.service": SGL_UNIT}, enabled=("qwen38-sglang.service",),
                              env={"QWEN38_SECONDARY": "flash", "MODEL_CHOICE": "stock", **SHARED})
        self.assertEqual(rc, 1)
        self.assertIn("a run for the flash lane resolved the 27b lane", out)

    def test_a_box_booting_images_is_its_parents_business(self):
        rc, out, _ = converge({"qwen38-sglang.service": SGL_UNIT, "qwen38-image.service": "[Service]\n"},
                              enabled=("qwen38-image.service",),
                              env={"QWEN38_SECONDARY": "flash", "MODEL_CHOICE": "flash", **SHARED})
        self.assertEqual(rc, 97, out)
        self.assertNotIn("boot lane", out)

    def test_an_unknown_lane_is_refused(self):
        rc, out, _ = converge({}, enabled=(), env={"QWEN38_SECONDARY": "image"})
        self.assertEqual(rc, 1)
        self.assertIn("QWEN38_SECONDARY names a text lane", out)


class ATextLaneBeforeBothSideLanes(unittest.TestCase):
    """A switch to video writes down the lane it leaves, the image lane when images served
    (install-video.sh goes back to it), so the text lane is the one written before the
    images. The reference box went flash, image, video, and its update took the 27B for
    its text lane and pointed opencode at it (2026-10-06)."""

    FLASH_UNIT = "[Service]\nExecStart=/bin/bash /x/launch-flash.sh\n"
    LAUNCHER = ("docker run --rm -v /home/x/.cache/huggingface:/root/.cache/huggingface img "
                "python3 -m sglang.launch_server --model-path dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4 "
                "--revision be794b990578ef3031eccf9f28e675a289a09ee9 --port 30000 "
                "--max-running-requests 8 --context-length 262144\n")

    def resolve(self, before_image, before_video, boot):
        home = tmp("lane-sides-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "lane-before-image").write_text(before_image + "\n")
        (cfg / "lane-before-video").write_text(before_video + "\n")
        (cfg / "launch-flash.sh").write_text(self.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": self.FLASH_UNIT,
                 "qwen38-image.service": "[Service]\n", "qwen38-video.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=(boot,), env=SHARED, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_video_after_images_updates_the_text_lane_before_them(self):
        out = self.resolve("qwen38-flash.service", "qwen38-image.service", "qwen38-video.service")
        self.assertIn("RESOLVED LANE=flash", out)
        self.assertIn("INSTALLED=flash", out)

    def test_images_after_video_do_the_same(self):
        out = self.resolve("qwen38-video.service", "qwen38-flash.service", "qwen38-image.service")
        self.assertIn("INSTALLED=flash", out)

    def test_a_27b_before_them_stays_the_27b(self):
        out = self.resolve("qwen38-sglang.service", "qwen38-image.service", "qwen38-video.service")
        self.assertIn("INSTALLED=27b", out)

    def test_the_links_are_read_once_and_the_record_wins_after(self):
        # a box switched before v1.30 has only the links; the run notes their answer, and a stale
        # link left on the disk (the reference box kept lane-before-video naming the 27B from an
        # older round trip) never outvotes the record again
        home = tmp("lane-record-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text("qwen38-flash.service\n")
        (cfg / "lane-before-video").write_text("qwen38-sglang.service\n")
        stale = time.time() - 60                  # left by an older version, before the record
        os.utime(cfg / "lane-before-video", (stale, stale))
        (cfg / "launch-flash.sh").write_text(self.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": self.FLASH_UNIT,
                 "qwen38-image.service": "[Service]\n", "qwen38-video.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-video.service",), env=SHARED, home=home)
        self.assertEqual(rc, 97, out)
        self.assertIn("INSTALLED=flash", out)
        # and the migration writes the record from the links, from the side lane at boot
        out = self.resolve("qwen38-flash.service", "qwen38-image.service", "qwen38-video.service")
        self.assertIn("INSTALLED=flash", out)


class ABoxBootingKolibri(unittest.TestCase):
    """The Kolibri lane is a lane of its own (vLLM, its own unit and installer), and when it is
    the one enabled at boot a plain re-run brings the text lane it replaced up to date without
    enabling it beside it, the promise the image and the video lanes have."""

    FLASH_UNIT = ATextLaneBeforeBothSideLanes.FLASH_UNIT
    LAUNCHER = ATextLaneBeforeBothSideLanes.LAUNCHER

    def resolve(self, before_kolibri, env=None):
        home = tmp("lane-kolibri-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "lane-before-kolibri").write_text(before_kolibri + "\n")
        (cfg / "launch-flash.sh").write_text(self.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": self.FLASH_UNIT,
                 "qwen38-kolibri.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-kolibri.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Kolibri-1 lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_a_27b_before_it_stays_the_27b(self):
        self.assertIn("INSTALLED=27b", self.resolve("qwen38-sglang.service"))

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Kolibri-1 lane", out)
        self.assertNotIn("The Kolibri-1 lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        # install.sh's own lines, run: they were only looked for, and the review of 2026-10-14
        # took the disable out of the script with every test still passing
        self.assertEqual(vllm_lane_disabled(self, "kolibri", "", 0), ["sudo systemctl disable qwen38-kolibri.service"])
        self.assertEqual(vllm_lane_disabled(self, "kolibri", "", 1), [], "the run that keeps Kolibri at boot")
        self.assertEqual(vllm_lane_disabled(self, "kolibri", "flash", 0), [], "the run for the other text lane")


def vllm_lane_disabled(case, lane, secondary, lane_boot):
    """install.sh's lines that take a vLLM lane off the boot, run with that lane's unit enabled
    and its *_BOOT given: the sudo calls they make."""
    at = TEXT.index("# The Kolibri lane is the fifth, under the same rule.\n")
    block = TEXT[at:TEXT.index('KEEPALIVE_UNIT="qwen38-keepalive.service"', at)]
    d = pathlib.Path(tempfile.mkdtemp(prefix=f"{lane}-disable-"))
    log = d / "calls.log"
    (d / "sudo").write_text(f'#!/bin/bash\necho "sudo $*" >> "{log}"\n')
    (d / "systemctl").write_text(f'#!/bin/bash\n[ "$1" = is-enabled ] && [ "${{@: -1}}" = qwen38-{lane}.service ]\n')
    for f in ("sudo", "systemctl"):
        (d / f).chmod(0o755)
    boots = {"kolibri": 0, "nemotron": 0, "nemotron-super": 0, "flash-local": 0, "ornith-122b": 0, "flash-unsloth": 0,
             "image-h3": 0, "transcribe": 0, "lfm25": 0, "lfm3": 0, "inkling": 0, "qwen4-35b": 0, lane: lane_boot}
    r = subprocess.run(["bash", "-c", f'set -euo pipefail\nRECOMMENDED=0\nSECONDARY="{secondary}"; KOLIBRI_BOOT={boots["kolibri"]}; '
                        f'NEMOTRON_BOOT={boots["nemotron"]}; NEMOTRON_SUPER_BOOT={boots["nemotron-super"]}; '
                        f'FLASH_LOCAL_BOOT={boots["flash-local"]}; ORNITH_122B_BOOT={boots["ornith-122b"]}; '
                        f'FLASH_UNSLOTH_BOOT={boots["flash-unsloth"]}; IMAGE_H3_BOOT={boots["image-h3"]}; '
                        f'TRANSCRIBE_BOOT={boots["transcribe"]}; LFM25_BOOT={boots["lfm25"]}; LFM3_BOOT={boots["lfm3"]}; '
                        f'INKLING_BOOT={boots["inkling"]}; QWEN4_35B_BOOT={boots["qwen4-35b"]}\n' + block],
                       capture_output=True, text=True, timeout=30,
                       env={"PATH": f"{d}:/usr/bin:/bin"})
    case.assertEqual(r.returncode, 0, r.stderr)
    return log.read_text().splitlines() if log.exists() else []


class TheEmbeddingsLaneIsNoBootLane(unittest.TestCase):
    """The embeddings lane runs on the CPU beside whichever lane serves, and its Load enables it at
    boot beside that lane: it is never the box's boot lane, as the speech lane is not. It was
    counted as one (EMBEDDINGS_BOOT, among the side lanes' *_BOOT): on a box booting the Kolibri
    lane with the embeddings lane loaded, the run said the embeddings lane was the boot lane and
    its summary named it the serving lane; on a box whose text lane was off at boot, the run kept
    the text lane off, as for a GPU lane that had taken the boot (the review of v1.60.0)."""

    def resolve(self, enabled):
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-kolibri.service": "[Service]\n",
                 "qwen38-embed.service": "[Service]\n"}
        unit_dir = tmp("lane-units-")
        for name, text in units.items():
            (unit_dir / name).write_text(text)
        # converge's probe, with the count of the lanes that took the boot from the text lane
        probe = 'echo "RESOLVED INSTALLED=$INSTALLED_CHOICE SIDE_BOOT=$SIDE_BOOT"; exit 97\n'
        at = 'step "1/10 Preflight checks"\n'
        copy = tmp("lane-walled-") / "install.sh"
        copy.write_text(TEXT.replace(at, probe + at, 1).replace(wall.UNITS, f"{unit_dir}/"))
        copy.chmod(0o755)
        (copy.parent / "lanes.sh").write_text((REPO / "lanes.sh").read_text().replace("/etc/systemd/system", str(unit_dir)))
        fenv, _record = wall.fenced_env(home=tmp("lane-home-"), enabled=enabled, **SHARED)
        r = subprocess.run([str(copy)], capture_output=True, text=True, env=fenv, cwd=wall.cwd(), timeout=60)
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 97, out)
        return out

    def test_beside_a_lane_that_took_the_boot_that_lane_stays_the_boot_lane(self):
        out = self.resolve(("qwen38-kolibri.service", "qwen38-embed.service"))
        self.assertIn("The Kolibri-1 lane is this box's boot lane", out)
        self.assertNotIn("pplx-embed v1 0.6B lane is this box's boot lane", out)
        self.assertIn("SIDE_BOOT=1", out)

    def test_alone_at_boot_it_takes_the_boot_from_no_text_lane(self):
        out = self.resolve(("qwen38-embed.service",))
        self.assertNotIn("pplx-embed v1 0.6B lane is this box's boot lane", out)
        self.assertIn("SIDE_BOOT=0", out)
        self.assertIn("INSTALLED=27b", out)


class ABoxBootingNemotron(unittest.TestCase):
    """The Nemotron lane (vLLM, its own unit and installer) keeps the Kolibri lane's promise: when
    it is the one enabled at boot, a plain re-run brings the text lane it replaced up to date
    without enabling it beside it."""

    def resolve(self, text_lane, env=None):
        home = tmp("lane-nemotron-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text(text_lane + "\n")      # the record a switch to it wrote
        (cfg / "launch-flash.sh").write_text(ABoxBootingKolibri.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": ABoxBootingKolibri.FLASH_UNIT,
                 "qwen38-nemotron.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-nemotron.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Nemotron 3.5 Bolt lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_a_27b_before_it_stays_the_27b(self):
        self.assertIn("INSTALLED=27b", self.resolve("qwen38-sglang.service"))

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Nemotron 3.5 Bolt lane", out)
        self.assertNotIn("The Nemotron 3.5 Bolt lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "nemotron", "", 0), ["sudo systemctl disable qwen38-nemotron.service"])
        self.assertEqual(vllm_lane_disabled(self, "nemotron", "", 1), [], "the run that keeps Nemotron at boot")
        self.assertEqual(vllm_lane_disabled(self, "nemotron", "flash", 0), [], "the run for the other text lane")


class ABoxBootingNemotronSuper(unittest.TestCase):
    """The Nemotron Super lane keeps the same promise, on its own unit."""

    def resolve(self, text_lane, env=None):
        home = tmp("lane-nemotron-super-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text(text_lane + "\n")      # the record a switch to it wrote
        (cfg / "launch-flash.sh").write_text(ABoxBootingKolibri.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": ABoxBootingKolibri.FLASH_UNIT,
                 "qwen38-nemotron-super.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-nemotron-super.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Nemotron 3.5 Super VL lane is this box's boot lane", out)
        self.assertNotIn("The Nemotron 3.5 Bolt lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_a_27b_before_it_stays_the_27b(self):
        self.assertIn("INSTALLED=27b", self.resolve("qwen38-sglang.service"))

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Nemotron 3.5 Super VL lane", out)
        self.assertNotIn("The Nemotron 3.5 Super VL lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "nemotron-super", "", 0),
                         ["sudo systemctl disable qwen38-nemotron-super.service"])
        self.assertEqual(vllm_lane_disabled(self, "nemotron-super", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "nemotron-super", "flash", 0), [], "the run for the other text lane")



class ABoxBootingFlashLocal(unittest.TestCase):
    """The Qwen3.8 Flash-Next FP4-Local lane keeps the same promise, on its own unit."""

    def resolve(self, text_lane, env=None):
        home = tmp("lane-flash-local-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text(text_lane + "\n")      # the record a switch to it wrote
        (cfg / "launch-flash.sh").write_text(ABoxBootingKolibri.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": ABoxBootingKolibri.FLASH_UNIT,
                 "qwen38-flash-local.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-flash-local.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Qwen3.8 Flash-Next FP4-Local lane is this box's boot lane", out)
        self.assertNotIn("The Nemotron 3.5 Super VL lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_a_27b_before_it_stays_the_27b(self):
        self.assertIn("INSTALLED=27b", self.resolve("qwen38-sglang.service"))

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Qwen3.8 Flash-Next FP4-Local lane", out)
        self.assertNotIn("The Qwen3.8 Flash-Next FP4-Local lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "flash-local", "", 0),
                         ["sudo systemctl disable qwen38-flash-local.service"])
        self.assertEqual(vllm_lane_disabled(self, "flash-local", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "flash-local", "flash", 0), [], "the run for the other text lane")


class ABoxBootingOrnith(unittest.TestCase):
    """The Ornith 1.5 122B lane keeps the same promise, on its own unit."""

    def resolve(self, text_lane, env=None):
        home = tmp("lane-ornith-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text(text_lane + "\n")      # the record a switch to it wrote
        (cfg / "launch-flash.sh").write_text(ABoxBootingKolibri.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": ABoxBootingKolibri.FLASH_UNIT,
                 "qwen38-ornith-122b.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-ornith-122b.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Ornith 1.5 122B lane is this box's boot lane", out)
        self.assertNotIn("The Qwen3.8 Flash-Next FP4-Local lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_a_27b_before_it_stays_the_27b(self):
        self.assertIn("INSTALLED=27b", self.resolve("qwen38-sglang.service"))

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Ornith 1.5 122B lane", out)
        self.assertNotIn("The Ornith 1.5 122B lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "ornith-122b", "", 0),
                         ["sudo systemctl disable qwen38-ornith-122b.service"])
        self.assertEqual(vllm_lane_disabled(self, "ornith-122b", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "ornith-122b", "flash", 0), [], "the run for the other text lane")


class ABoxBootingFlashUnsloth(unittest.TestCase):
    """The Qwen3.8 Flash-Next Unsloth GGUF lane (llama.cpp, v1.48) keeps the same promise, on its own unit."""

    def resolve(self, text_lane, env=None):
        home = tmp("lane-flash-unsloth-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text(text_lane + "\n")      # the record a switch to it wrote
        (cfg / "launch-flash.sh").write_text(ABoxBootingKolibri.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": ABoxBootingKolibri.FLASH_UNIT,
                 "qwen38-flash-unsloth.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-flash-unsloth.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Qwen3.8 Flash-Next Unsloth GGUF lane is this box's boot lane", out)
        self.assertNotIn("The Ornith 1.5 122B lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_a_27b_before_it_stays_the_27b(self):
        self.assertIn("INSTALLED=27b", self.resolve("qwen38-sglang.service"))

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Qwen3.8 Flash-Next Unsloth GGUF lane", out)
        self.assertNotIn("The Qwen3.8 Flash-Next Unsloth GGUF lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "flash-unsloth", "", 0),
                         ["sudo systemctl disable qwen38-flash-unsloth.service"])
        self.assertEqual(vllm_lane_disabled(self, "flash-unsloth", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "flash-unsloth", "flash", 0), [], "the run for the other text lane")

class ABoxBootingMiniMaxH3Image(unittest.TestCase):
    """The MiniMax-H3-Image lane (v1.50), an engine of its own: a run that makes a text lane the boot lane takes it off
    the boot as it does every other lane, and the run that keeps it at boot or installs the other text lane does not."""

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "image-h3", "", 0), ["sudo systemctl disable qwen38-image-h3.service"])
        self.assertEqual(vllm_lane_disabled(self, "image-h3", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "image-h3", "flash", 0), [], "the run for the other text lane")


class ABoxBootingNvidiaNemotronTranscribe(unittest.TestCase):
    """The NVIDIA Nemotron Transcribe lane (v1.51), an engine of its own on its own port: a run that makes a text lane the
    boot lane takes it off the boot as it does every other lane, and the run that keeps it at boot or installs the other
    text lane does not."""

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "transcribe", "", 0), ["sudo systemctl disable qwen38-transcribe.service"])
        self.assertEqual(vllm_lane_disabled(self, "transcribe", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "transcribe", "flash", 0), [], "the run for the other text lane")


class ABoxBootingLfm25(unittest.TestCase):
    """The Liquid AI LFM2.5 24B-A2B lane, SGLang on the 27B lane's image under an installer of its own, keeps the same
    promise, on its own unit."""

    def resolve(self, text_lane, env=None):
        home = tmp("lane-lfm25-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text(text_lane + "\n")      # the record a switch to it wrote
        (cfg / "launch-flash.sh").write_text(ABoxBootingKolibri.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": ABoxBootingKolibri.FLASH_UNIT,
                 "qwen38-lfm25.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-lfm25.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Liquid AI LFM2.5 24B-A2B lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_a_27b_before_it_stays_the_27b(self):
        self.assertIn("INSTALLED=27b", self.resolve("qwen38-sglang.service"))

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Liquid AI LFM2.5 24B-A2B lane", out)
        self.assertNotIn("The Liquid AI LFM2.5 24B-A2B lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "lfm25", "", 0), ["sudo systemctl disable qwen38-lfm25.service"])
        self.assertEqual(vllm_lane_disabled(self, "lfm25", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "lfm25", "flash", 0), [], "the run for the other text lane")


class ABoxBootingLfm3(unittest.TestCase):
    """The Liquid AI LFM3 lane, vLLM's nightly under an installer of its own, keeps the same promise, on its own unit."""

    def resolve(self, text_lane, env=None):
        home = tmp("lane-lfm3-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text(text_lane + "\n")      # the record a switch to it wrote
        (cfg / "launch-flash.sh").write_text(ABoxBootingKolibri.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": ABoxBootingKolibri.FLASH_UNIT,
                 "qwen38-lfm3.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-lfm3.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Liquid AI LFM3 lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Liquid AI LFM3 lane", out)
        self.assertNotIn("The Liquid AI LFM3 lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "lfm3", "", 0), ["sudo systemctl disable qwen38-lfm3.service"])
        self.assertEqual(vllm_lane_disabled(self, "lfm3", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "lfm3", "flash", 0), [], "the run for the other text lane")


class ABoxBootingQwen4(unittest.TestCase):
    """The Qwen4 35B-A3B lane, SGLang under an installer of its own, keeps the same promise, on its own unit."""

    def resolve(self, text_lane, env=None):
        home = tmp("lane-qwen4-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text(text_lane + "\n")      # the record a switch to it wrote
        (cfg / "launch-flash.sh").write_text(ABoxBootingKolibri.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": ABoxBootingKolibri.FLASH_UNIT,
                 "qwen38-qwen4-35b.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-qwen4-35b.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Qwen4 35B-A3B lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Qwen4 35B-A3B lane", out)
        self.assertNotIn("The Qwen4 35B-A3B lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "qwen4-35b", "", 0), ["sudo systemctl disable qwen38-qwen4-35b.service"])
        self.assertEqual(vllm_lane_disabled(self, "qwen4-35b", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "qwen4-35b", "flash", 0), [], "the run for the other text lane")


class ABoxBootingInkling(unittest.TestCase):
    """The Inkling 2 Mini lane, SGLang under an installer of its own, keeps the same promise, on its own unit."""

    def resolve(self, text_lane, env=None):
        home = tmp("lane-inkling-home-")
        cfg = home / ".config" / "qwen38"
        cfg.mkdir(parents=True)
        (cfg / "text-lane").write_text(text_lane + "\n")      # the record a switch to it wrote
        (cfg / "launch-flash.sh").write_text(ABoxBootingKolibri.LAUNCHER)
        units = {"qwen38-sglang.service": SGL_UNIT, "qwen38-flash.service": ABoxBootingKolibri.FLASH_UNIT,
                 "qwen38-inkling.service": "[Service]\n"}
        rc, out, _ = converge(units, enabled=("qwen38-inkling.service",), env={**SHARED, **(env or {})}, home=home)
        self.assertEqual(rc, 97, out)
        return out

    def test_it_stays_the_boot_lane_and_the_flash_before_it_is_brought_up_to_date(self):
        out = self.resolve("qwen38-flash.service")
        self.assertIn("The Inkling 2 Mini lane is this box's boot lane", out)
        self.assertIn("INSTALLED=flash", out)

    def test_an_explicit_target_takes_the_boot_back(self):
        out = self.resolve("qwen38-flash.service", env={"MODEL_CHOICE": "flash"})
        self.assertIn("MODEL_CHOICE=flash given on a box booting the Inkling 2 Mini lane", out)
        self.assertNotIn("The Inkling 2 Mini lane is this box's boot lane", out)

    def test_the_run_that_takes_the_boot_back_disables_it(self):
        self.assertEqual(vllm_lane_disabled(self, "inkling", "", 0), ["sudo systemctl disable qwen38-inkling.service"])
        self.assertEqual(vllm_lane_disabled(self, "inkling", "", 1), [], "the run that keeps it at boot")
        self.assertEqual(vllm_lane_disabled(self, "inkling", "flash", 0), [], "the run for the other text lane")


class ItLeavesWhatIsSharedToItsParent(unittest.TestCase):
    """What the run for the other lane must not touch, read where it would."""

    def test_step_7_is_not_its(self):
        i = TEXT.index('if [ -n "$SECONDARY" ]; then\n  step "7/10 opencode: left to the run that serves')
        self.assertLess(i, TEXT.index('elif [ "$OPENCODE" -eq 0 ]; then\n  step "7/10 opencode integration: off"'))

    def test_the_boot_lane_and_the_proxy_are_not_its(self):
        for guarded in ('if [ -z "$SECONDARY" ] && [ -n "$OTHER_UNIT" ] && systemctl is-enabled',
                        'if [ -z "$SECONDARY" ] && [ "$IMAGE_BOOT" -eq 0 ] && systemctl is-enabled --quiet qwen38-image.service',
                        'if [ -z "$SECONDARY" ] && [ "$VIDEO_BOOT" -eq 0 ] && systemctl is-enabled --quiet qwen38-video.service'):
            self.assertIn(guarded, TEXT)
        ka = TEXT.index('KEEPALIVE_UNIT="qwen38-keepalive.service"\n')
        gate = TEXT.index('if [ -z "$SECONDARY" ]; then\n', ka)
        self.assertLess(gate, TEXT.index('put_whole "$REPO_DIR/keepalive-proxy.py"', ka))
        self.assertLess(gate, TEXT.index('sudo systemctl enable "$KEEPALIVE_UNIT"', ka))

    def test_it_ends_before_enabling_or_starting_anything(self):
        end = TEXT.index('if [ -n "$SECONDARY" ]; then\n  # Installed, not enabled and not started')
        self.assertLess(TEXT.rindex("sudo systemctl daemon-reload", 0, end), end)
        self.assertLess(end, TEXT.index('  sudo systemctl enable "$UNIT_NAME"'))
        self.assertIn("exit 0", TEXT[end:TEXT.index("\nfi\n", end)])   # within the block, however long


def branch_conditions(marker):
    """The conditions of the if-chain whose branch holds the line of `marker` (an if/elif/else
    chain at the indentation just under it), so a guard can be checked where it acts."""
    lines = TEXT.splitlines()
    i = next(n for n, ln in enumerate(lines) if marker in ln)
    depth = len(lines[i]) - len(lines[i].lstrip())
    j = i - 1
    while j >= 0:
        ln = lines[j]
        ind = len(ln) - len(ln.lstrip())
        if ln.strip() and ind < depth and ln.lstrip().startswith(("if ", "elif ", "else")):
            break
        j -= 1
    head_ind = len(lines[j]) - len(lines[j].lstrip())
    conds = [lines[j].strip()]
    k = j - 1
    while not lines[j].lstrip().startswith("if ") and k >= 0:      # walk up to the chain's if
        ln = lines[k]
        if len(ln) - len(ln.lstrip()) == head_ind and ln.lstrip().startswith(("if ", "elif ")):
            conds.append(ln.strip())
            if ln.lstrip().startswith("if "):
                break
        k -= 1
    return " | ".join(conds)


class TheOtherTextLaneOnDemand(unittest.TestCase):
    """The other text lane installed beside the lane that serves, on demand (QWEN38_UNITS_ONLY=1):
    its unit (and the flash lane's launcher), and none of the image, the GPU check that needs it,
    the checkpoints, the draft vocabulary, the template or the 27B's 1M configs, nor the room
    they take: its first Load brings them (prepare-lane.sh, then its switch)."""

    def test_each_heavy_step_is_behind_the_on_demand_guard(self):
        for marker in ('docker pull "$PULL_TARGET" || die "docker pull failed. Causes: no internet, Docker Hub rate limit (retry in a few minutes or \'docker login\'), or the pinned image was removed upstream, its dated tag',
                       'docker pull "$PULL_TARGET" || die "docker pull failed. Causes: no internet, Docker Hub rate limit (retry in a few minutes or \'docker login\'), or the pinned digest was removed upstream: try IMAGE',
                       'GPU_OUT="$(docker run', 'dl_fetch "$DL_MODEL_REPO" "$MODEL_REV"',
                       'flash_token_map "$FLASH_IMAGE"', 'python3 "$REPO_DIR/patch-template.py"'):
            with self.subTest(marker=marker[:40]):
                self.assertIn("UNITS_ONLY", branch_conditions(marker))

    def test_it_is_for_a_text_lane_beside_another_only(self):
        block = between('UNITS_ONLY=0\n', '\nfi\n') + "\nfi\n"
        for secondary, rc in (("flash", 0), ("27b", 0), ("", 1)):
            with self.subTest(secondary=secondary):
                r = subprocess.run(["bash", "-c", f"set -euo pipefail\nRECOMMENDED=0\nSECONDARY={secondary}\nUNITS_ONLY=0\n{block}echo UNITS_ONLY=$UNITS_ONLY"],
                                   capture_output=True, text=True, timeout=30, env={"PATH": "/usr/bin:/bin", "QWEN38_UNITS_ONLY": "1"})
                self.assertEqual(r.returncode, rc, r.stdout + r.stderr)
                if rc == 0:
                    self.assertIn("UNITS_ONLY=1", r.stdout)

    def test_the_27b_configs_wait_for_its_first_load(self):
        # no checkpoint yet: neither the draft's YaRN patch nor the target's runs now
        fn = between("apply_context_configs(){", "\n}\n") + "\n}\n"
        t = tmp("ctx-")
        stub(t / "python3", f'echo "python3 $*" >> "{t}/calls"')
        for units_only, patched, choice in ((1, False, "stock"), (0, True, "stock"), (1, False, "arete"), (0, True, "arete")):
            with self.subTest(units_only=units_only, choice=choice):
                (t / "calls").unlink(missing_ok=True)
                script = (f"set -euo pipefail\nRECOMMENDED=0\ndie(){{ echo DIE; exit 1; }}\nUNITS_ONLY={units_only}; LANE=27b; CONTEXT_MODE=1m; KEEP_MODEL_VERBATIM=0\n"
                          f'MODEL_CHOICE={choice}; REPO_DIR=/r; HF_CACHE=/hf; MODEL_REPO=m; MODEL_REV=1; DRAFT2_REPO=d; DRAFT2_REV=2\n{fn}apply_context_configs\n')
                r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30, env={"PATH": f"{t}:/usr/bin:/bin"})
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertEqual((t / "calls").exists(), patched, r.stdout)
                if patched:
                    # Arete's fp8 KV declaration after the window's configs (a YaRN restore puts back a config saved
                    # before it), on its target only; no other target's
                    calls = (t / "calls").read_text().splitlines()
                    kv = [c for c in calls if "patch-kv.py" in c]
                    self.assertEqual(kv, ["python3 /r/patch-kv.py /hf m 1"] if choice == "arete" else [], calls)
                    if kv:
                        self.assertEqual(calls[-1], kv[0], calls)

    def test_a_units_only_run_takes_no_room(self):
        # 10 GB free and no image: a whole install of either lane is refused, its units are not
        section = between('FREE_DISK_GB=$({ df -BG --output=avail "$HF_CACHE"', "\n# A secondary run shares the port")
        t = tmp("room-")
        stub(t / "df", 'printf "Avail\\n10G\\n"')
        stub(t / "docker", f'case "$1" in info) echo "{t}/docker-root" ;; *) exit 1 ;; esac')
        (t / "docker-root").mkdir(); (t / "hf").mkdir(); (t / "ple").mkdir()
        for lane in ("flash", "27b"):
            for units_only, rc in ((1, 0), (0, 1)):
                with self.subTest(lane=lane, units_only=units_only):
                    script = (f'set -euo pipefail\nRECOMMENDED=0\ndie(){{ echo "DIE $*"; exit 1; }}\nLANE={lane}; UNITS_ONLY={units_only}\n'
                              f'HF_CACHE="{t}/hf"; PLE_DIR="{t}/ple"; MODEL_REPO=org/model; MODEL_REV=abc; IMAGE=img27; FLASH_IMAGE=imgflash\n'
                              f'. "{REPO}/lanes.sh"\n' + section + '\necho ROOM-OK\n')
                    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env={"PATH": f"{t}:/usr/bin:/bin"})
                    self.assertEqual(r.returncode, rc, r.stdout + r.stderr)
                    self.assertIn("ROOM-OK" if rc == 0 else "DIE Need ~", r.stdout)

    def map_line(self, size, built, tier="--speculative-algorithm NEXTN"):
        block = between("SPEC_TOKEN_MAP_LINE=\"\"\ncase", "\nesac\n") + "\nesac\n"
        cfg = tmp("map-line-")
        if built:
            (cfg / "token-map-65536.pt").write_text("map")
        script = (f'set -euo pipefail\nRECOMMENDED=0\nCONFIG_DIR="{cfg}"; SPEC_TOKEN_MAP_SIZE={size}; TOKEN_MAP_NAME=token-map-65536.pt\n'
                  f'FLASH_TIER_ARGS="{tier}"\n' + block + 'printf "%s" "$SPEC_TOKEN_MAP_LINE"\n')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        return cfg, r.stdout

    def test_a_vocabulary_not_built_yet_is_taken_at_the_first_start_after_it_is(self):
        cfg, line = self.map_line(65536, built=False)
        self.assertEqual(line, f'[ -s "{cfg}/token-map-65536.pt" ] && TIER+=(--speculative-token-map /out/token-map-65536.pt)')
        # the launcher runs under set -e: a missing file leaves the tier as it is, a built one is taken
        for built, want in ((False, "A"), (True, "A --speculative-token-map /out/token-map-65536.pt")):
            if built:
                (cfg / "token-map-65536.pt").write_text("map")
            r = subprocess.run(["bash", "-c", f"set -euo pipefail\nRECOMMENDED=0\nTIER=(A)\n{line}\necho \"${{TIER[*]}}\""],
                               capture_output=True, text=True, timeout=30)
            self.assertEqual((r.returncode, r.stdout.strip()), (0, want), r.stderr)

    def test_a_vocabulary_built_or_none_asked_is_as_before(self):
        self.assertEqual(self.map_line(65536, built=True)[1], "TIER+=(--speculative-token-map /out/token-map-65536.pt)")
        self.assertEqual(self.map_line(0, built=False)[1], "")
        self.assertEqual(self.map_line(65536, built=False, tier="--mem-fraction-static 0.8")[1], "")


class TheWholeBoxNeedsTheFullInstall(unittest.TestCase):
    """--all-weights with --no-service did none of what it says, and with --no-start the other
    text lane alone: refused at parse time, as --with-<lane> is (found in review, 2026-10-15)."""

    def test_it_is_refused_with_no_start_or_no_service(self):
        for flag in ("--no-start", "--no-service"):
            with self.subTest(flag=flag):
                e = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(tmp("aw-home-")), "MODEL_CHOICE": "stock"}
                r = subprocess.run([str(REPO / "install.sh"), "--all-weights", flag],
                                   capture_output=True, text=True, env=e, cwd=str(REPO), timeout=60)
                self.assertNotEqual(r.returncode, 0, flag)
                self.assertIn("--all-weights needs the full install", r.stdout + r.stderr, flag)


class TheParentStartsIt(unittest.TestCase):
    """The block before step 7 that starts the run for the other lane, against a stub
    install.sh that prints what it was given."""
    BLOCK = between('SECOND_LANE=""; SECOND_UNIT=""; SECOND_FRESH=0; SECOND_NEW=0; SECOND_STATE=""; SECOND_UNITS=0; SECOND_CANNOT=""\n',
                    '\nif [ -n "$SECONDARY" ]; then\n  step "7/10')
    IMG_FLASH, IMG_27B = "lmsysorg/sglang@sha256:" + "a" * 64, "lmsysorg/sglang:v0.5.21"

    def parent(self, lane, want, unit_there, child_rc=0, no_service=0, flash_ready=False, all_weights=0, with_flash=0,
               ready_27b=False, image_27b=False, with_27b=0, map_waits=False, map_built=False, served=None, gpu="ATS"):
        """flash_ready: the image the flash launcher runs is on the box. ready_27b: the image the
        27B unit runs (a tag here, as an operator may pass) and its DFlash2 draft are; image_27b:
        the image alone. served: the checkpoint the launcher or the unit serves is whole in the
        cache it mounts (by default when the lane is ready; False: a Load stopped before its
        switch). map_built: the draft vocabulary, "" for an empty file. The launcher and the unit
        are written as their templates write them."""
        t = tmp("lane-parent-")
        (t / "cfg").mkdir()
        units = t / "units"
        units.mkdir()
        hf = t / "hf"
        present = []
        if flash_ready:
            (t / "cfg" / "launch-flash.sh").write_text(
                f"exec /usr/bin/docker run --rm \\\n  -v {hf}:/root/.cache/huggingface \\\n  {self.IMG_FLASH} \\\n"
                "  python3 -m sglang.launch_server \\\n    --model-path org/flash --tp-size 1\n"
                # a launcher of this version: it waits for its draft vocabulary
                + (f'[ -s "{t}/cfg/token-map-65536.pt" ] && TIER+=(--speculative-token-map /out/token-map-65536.pt)\n' if map_waits else ""))
            if map_built is not False:
                (t / "cfg" / "token-map-65536.pt").write_text("map" if map_built is True else map_built)
            present.append(self.IMG_FLASH)
        if ready_27b or image_27b or (unit_there and lane == "flash"):
            (units / "qwen38-sglang.service").write_text(
                f"[Service]\nExecStart=/usr/bin/docker run --rm \\\n  -v {hf}:/root/.cache/huggingface \\\n  {self.IMG_27B} \\\n"
                "  python3 -m sglang.launch_server \\\n    --model-path org/27b --tp-size 1 \\\n"
                "    --speculative-algorithm DFLASH --speculative-draft-model-path org/draft \\\n"
                "    --speculative-draft-model-revision " + "d" * 40 + " \\\n")
        if ready_27b or image_27b:
            present.append(self.IMG_27B)
        if ready_27b:
            snap = hf / "hub" / "models--org--draft" / "snapshots" / ("d" * 40)
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}")
            (snap / "model.safetensors").write_text("w")
        for repo, ready in (("org--flash", flash_ready), ("org--27b", ready_27b)):
            if served if served is not None else ready:
                (hf / "hub" / f"models--{repo}" / "refs").mkdir(parents=True)
                (hf / "hub" / f"models--{repo}" / "refs" / "main").write_text("c" * 40)
                (hf / "hub" / f"models--{repo}" / "snapshots" / ("c" * 40)).mkdir(parents=True)
                (hf / "hub" / f"models--{repo}" / "snapshots" / ("c" * 40) / "model.safetensors").write_text("w")
        (t / "present").write_text("".join(i + "\n" for i in present))
        (t / "bin").mkdir()
        stub(t / "bin" / "docker", f'[ "$1 $2" = "image inspect" ] && grep -qxF -- "$3" "{t}/present"')
        if unit_there and lane == "27b":
            (units / "qwen38-flash.service").write_text("[Unit]\n")
        repo = t / "repo"
        repo.mkdir()
        # the question the flash lane asks its GPU (issue #54), on the reference box's GPU unless
        # the test says otherwise: the copy's own check, never the host's GPU
        (repo / "flash-ats-check.sh").write_text((REPO / "flash-ats-check.sh").read_text())
        stub(t / "bin" / "nvidia-smi", f'echo "{gpu}"')
        stub(repo / "install.sh",
             'echo "CHILD SECONDARY=${QWEN38_SECONDARY:-} MODEL_CHOICE=${MODEL_CHOICE:-unset} '
             'MODEL_REV=${MODEL_REV:-unset} CONTEXT_MODE=${CONTEXT_MODE:-unset} PORT=${PORT:-} '
             'HF_CACHE=${HF_CACHE:-} ENGINE_BIND=${ENGINE_BIND:-} PROXY_BIND=${PROXY_BIND:-} PROXY_PORT=${PROXY_PORT:-} '
             'UNITS_ONLY=${QWEN38_UNITS_ONLY:-unset}"\n'
             f"exit {child_rc}")
        block = self.BLOCK.replace("/etc/systemd/system/", f"{units}/")
        script = ("set -euo pipefail\nRECOMMENDED=0\nstep(){ echo \"STEP $*\"; }\n"
                  f'SECONDARY=""; NO_SERVICE={no_service}; LANE={lane}; REPO_DIR="{repo}"; CONFIG_DIR="{t}/cfg"\n'
                  f'SGL_UNIT_PATH="{units}/qwen38-sglang.service"\n'
                  f"WANT_FLASH={want}; WANT_27B={want}; ALL_WEIGHTS={all_weights}; WITH_FLASH={with_flash}; WITH_27B={with_27b}\n"
                  f'. "{REPO}/lanes.sh"\n' +   # text_lane_prepared with it, since v1.37.7
                  'PORT=31000; HF_CACHE=/data/hf; ENGINE_BIND=127.0.0.1; PROXY_BIND=0.0.0.0; PROXY_PORT=31001\n'
                  + block + '\necho "AFTER FRESH=$SECOND_FRESH STATE=$SECOND_STATE"\necho "NEW=$SECOND_NEW"\n')
        env = {"PATH": f"{t}/bin:/usr/bin:/bin", "MODEL_CHOICE": "stock", "MODEL_REV": "main", "CONTEXT_MODE": "1m"}
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout

    def test_a_gpu_outside_ats_gives_the_flash_lane_its_units_only_however_it_was_asked_for(self):
        # issue #54: prepared, named or with every weight, run whole it stopped at the question
        # before it wrote its new launcher (found in review, 2026-10-19)
        for kw in ({"flash_ready": True, "map_waits": True, "map_built": True}, {"with_flash": 1}, {"all_weights": 1}):
            with self.subTest(**kw):
                out = self.parent("27b", 1, unit_there=True, gpu="None", **kw)
                self.assertIn("UNITS_ONLY=1", out)
                self.assertIn("AFTER FRESH=0 STATE=cannot", out)
                out = self.parent("27b", 1, unit_there=True, **kw)
                self.assertIn("UNITS_ONLY=unset", out)
                self.assertNotIn("STATE=cannot", out)

    def test_a_new_flash_lane_gets_its_default_target_and_the_shared_settings_only(self):
        # on demand: its units only, its first Load from the cockpit prepares it (2026-10-15)
        out = self.parent("27b", 1, unit_there=False)
        self.assertIn("CHILD SECONDARY=flash MODEL_CHOICE=flash MODEL_REV=unset CONTEXT_MODE=unset "
                      "PORT=31000 HF_CACHE=/data/hf ENGINE_BIND=127.0.0.1 PROXY_BIND=0.0.0.0 PROXY_PORT=31001 "
                      "UNITS_ONLY=1", out)
        self.assertIn("AFTER FRESH=1 STATE=units", out)

    def test_a_flash_lane_whose_load_stopped_after_its_pull_stays_on_demand(self):
        # its image there, the vocabulary its launcher waits for not: the cockpit reads it not
        # built, and an update gave it a whole run on the target its launcher named, the default
        # (found in review, 2026-10-15); with its vocabulary, it is updated whole as before
        out = self.parent("27b", 1, unit_there=True, flash_ready=True, map_waits=True)
        self.assertIn("UNITS_ONLY=1", out)
        out = self.parent("27b", 1, unit_there=True, flash_ready=True, map_waits=True, map_built=True)
        self.assertIn("UNITS_ONLY=unset", out)

    def test_a_load_stopped_before_its_switch_stays_on_demand(self):
        # its runtime built, the checkpoint its launcher or unit names not there (the Load fetched
        # another target, then the page closed): an update built it whole on that target, a flash
        # checkpoint of 135 GB nobody chose, or stock for a 27B Load of fp8 (found in review,
        # 2026-10-15)
        out = self.parent("27b", 1, unit_there=True, flash_ready=True, map_waits=True, map_built=True, served=False)
        self.assertIn("UNITS_ONLY=1", out)
        out = self.parent("flash", 1, unit_there=True, ready_27b=True, served=False)
        self.assertIn("UNITS_ONLY=1", out)

    def test_an_empty_vocabulary_is_none(self):
        out = self.parent("27b", 1, unit_there=True, flash_ready=True, map_waits=True, map_built="")
        self.assertIn("UNITS_ONLY=1", out)

    def test_a_lane_built_whole_from_its_units_only_is_new_to_the_proofs(self):
        # its unit there, its runtime not (installed on demand): --all-weights builds it whole and
        # the proofs at the end take it as new; one prepared is not (found in review, 2026-10-15)
        out = self.parent("27b", 1, unit_there=True, all_weights=1)
        self.assertIn("AFTER FRESH=0", out)
        self.assertIn("NEW=1", out)
        out = self.parent("27b", 1, unit_there=True, flash_ready=True)
        self.assertIn("NEW=0", out)

    def test_a_flash_lane_prepared_all_weights_or_named_is_installed_whole(self):
        for kw in ({"flash_ready": True}, {"all_weights": 1}, {"with_flash": 1}):
            with self.subTest(**kw):
                out = self.parent("27b", 1, unit_there=False, **kw)
                self.assertIn("UNITS_ONLY=unset", out)
                self.assertIn("STATE=installed", out)

    def test_an_installed_27b_beside_flash_keeps_its_own_target(self):
        # prepared (its image and its draft here): installed whole, its target kept
        out = self.parent("flash", 1, unit_there=True, ready_27b=True)
        self.assertIn("CHILD SECONDARY=27b MODEL_CHOICE=unset", out)
        self.assertIn("UNITS_ONLY=unset", out)
        self.assertIn("AFTER FRESH=0 STATE=installed", out)

    def test_a_27b_beside_flash_not_prepared_is_on_demand_too(self):
        # a new one, one whose image is not here, one whose draft is not in the cache
        for kw in ({"unit_there": False}, {"unit_there": True}, {"unit_there": True, "image_27b": True}):
            with self.subTest(**kw):
                out = self.parent("flash", 1, **kw)
                self.assertIn("CHILD SECONDARY=27b", out)
                self.assertIn("UNITS_ONLY=1", out)
                self.assertIn("STATE=units", out)
        for kw in ({"all_weights": 1}, {"with_27b": 1}):
            with self.subTest(**kw):
                out = self.parent("flash", 1, unit_there=False, **kw)
                self.assertIn("UNITS_ONLY=unset", out)
                self.assertIn("AFTER FRESH=1 STATE=installed", out)

    def test_a_lane_left_out_is_not_started(self):
        out = self.parent("27b", 0, unit_there=False)
        self.assertNotIn("CHILD", out)
        self.assertIn("STATE=off", out)

    def test_a_lane_that_fails_does_not_fail_the_run(self):
        out = self.parent("27b", 1, unit_there=False, child_rc=1)
        self.assertIn("AFTER FRESH=1 STATE=failed", out)
        self.assertIn("the 27B lane goes on", out)

    def test_no_service_installs_one_lane(self):
        out = self.parent("27b", 1, unit_there=False, no_service=1)
        self.assertNotIn("CHILD", out)


class TheOtherLanesAndTheirProofs(unittest.TestCase):
    """The end of the run as written, against stub installers and a stub prove_text_lane:
    what is installed and how (whole, or its units only, prepared at its first Load), what is
    proved, in which order, and that the served lane comes back."""
    BLOCK = between("    # ── Every other lane", "    printf '\\n\\033[1;32m✅ Installed")
    # side_install and side_waited (v1.52.0) sit between the two
    MODES = between("side_lane_dir(){", "side_mode(){") + between("side_mode(){", "\n}\n") + "\n}\n"

    def end(self, units=(), want_image=1, want_video=1, with_image=0, with_video=0, with_flash=0,
            second_state="installed", second_fresh=1, image_rc=0, video_rc=0, prove_fail="",
            want_kolibri=1, with_kolibri=0, kolibri_rc=0, prepared=(), all_weights=0, begun=(), second_new=None,
            want_nemotron=1, with_nemotron=0, nemotron_rc=0, want_super=1, with_super=0, super_rc=0,
            nemotron_image=None, want_flocal=0, with_flocal=0, flocal_rc=0, want_ornith=0, with_ornith=0, ornith_rc=0,
            want_unsloth=0, with_unsloth=0, unsloth_rc=0, want_h3=0, with_h3=0, h3_rc=0, pending_put=0, waits=(), want_tr=0, with_tr=0, tr_rc=0, want_lfm25=0, with_lfm25=0, lfm25_rc=0, want_lfm3=0, with_lfm3=0, lfm3_rc=0,
            want_inkling=0, with_inkling=0, inkling_rc=0, want_qwen4=0, with_qwen4=0, qwen4_rc=0,
            want_embed=0, with_embed=0, embed_rc=0, want_clip=0, with_clip=0, clip_rc=0, want_ocr=0, with_ocr=0, ocr_rc=0):
        t = tmp("lane-end-")
        unit_dir = t / "units"
        unit_dir.mkdir()
        hf = t / "hf"
        for u in units:
            vllm = u.removeprefix("qwen38-").removesuffix(".service")
            if vllm in ("nemotron", "nemotron-super"):
                # the two Nemotron lanes run one image, Bolt's, from the cache their unit mounts
                (unit_dir / u).write_text(f"[Unit]\nExecStart=/usr/bin/docker run -v {hf}:/root/.cache/huggingface "
                                          f"qwen38-nemotron:test org/{vllm} --revision {'a' * 40} \\\n")
            elif vllm in ("flash-local", "ornith-122b"):
                # the Flash FP4-Local and Ornith lanes run one image pulled by digest, from the cache their unit mounts
                (unit_dir / u).write_text(f"[Unit]\nExecStart=/usr/bin/docker run -v {hf}:/root/.cache/huggingface "
                                          f"org/b12x@sha256:{'b' * 64} vllm serve org/{vllm} --revision {'a' * 40} \\\n")
            elif vllm == "flash-unsloth":
                # llama.cpp's image by digest, and the GGUF files by their snapshot's path: the check of its files
                # names its model's and its draft's on one line, the cache read-only (its unit's shape)
                snap = f"{hf}/hub/models--org--flash-unsloth/snapshots/{'a' * 40}"
                draft = f"{hf}/hub/models--org--draft/snapshots/{'c' * 40}"
                (unit_dir / u).write_text(
                    f"[Unit]\nExecStart=/bin/bash -c 'check=/x/llamacpp-files.sh; \\\n"
                    f"  bash \"$$check\" {u} flash-unsloth {snap}/Q/m-00001-of-00002.gguf {snap}/Q/m-00002-of-00002.gguf "
                    f"{draft}/d.gguf /x/chat-template-flash-unsloth.jinja || exit $$?; \\\n"
                    f"  exec /usr/bin/docker run -v {hf}:/root/.cache/huggingface:ro ghcr.io/ggml-org/llama.cpp@sha256:{'d' * 64} \\\n"
                    f"    -m /root/.cache/huggingface/hub/models--org--flash-unsloth/snapshots/{'a' * 40}/Q/m-00001-of-00002.gguf'\n")
            elif vllm == "transcribe":
                # llama.cpp's image by digest, and its GGUF and its projector by their snapshot's path (its unit's shape)
                snap = f"{hf}/hub/models--org--transcribe/snapshots/{'a' * 40}"
                (unit_dir / u).write_text(
                    f"[Unit]\nExecStart=/bin/bash -c 'check=/x/llamacpp-files.sh; \\\n"
                    f"  bash \"$$check\" {u} transcribe {snap}/m.Q8_0.gguf {snap}/m.mmproj-f16.gguf || exit $$?; \\\n"
                    f"  exec /usr/bin/docker run -v {hf}:/root/.cache/huggingface:ro ghcr.io/ggml-org/llama.cpp@sha256:{'d' * 64} \\\n"
                    f"    -m /root/.cache/huggingface/hub/models--org--transcribe/snapshots/{'a' * 40}/m.Q8_0.gguf'\n")
            elif vllm == "lfm25":
                # the 27B lane's SGLang image by digest, its checkpoint and its draft at their revisions (its unit's shape)
                (unit_dir / u).write_text(f"[Unit]\nExecStart=/bin/bash -c 'exec /usr/bin/docker run -v {hf}:/root/.cache/huggingface "
                                          f"lmsysorg/sglang@sha256:{'e' * 64} python3 -m sglang.launch_server "
                                          f"--model-path org/lfm25 --revision {'a' * 40} "
                                          f"--speculative-draft-model-path org/lfm25-draft --speculative-draft-model-revision {'c' * 40}'\n")
            elif vllm == "lfm3":
                # vLLM's nightly image by digest, its checkpoint at its revision, from the cache its unit mounts
                (unit_dir / u).write_text(f"[Unit]\nExecStart=/bin/bash -c '/usr/bin/docker run -v {hf}:/root/.cache/huggingface "
                                          f"vllm/vllm-openai@sha256:{'f' * 64} org/lfm3 --revision {'a' * 40}'\n")
            elif vllm == "inkling":
                # SGLang's own image for it by digest (another than the 27B's), its checkpoint at its revision (its unit's
                # shape: the draft head is in the checkpoint)
                (unit_dir / u).write_text(f"[Unit]\nExecStart=/bin/bash -c 'exec /usr/bin/docker run -v {hf}:/root/.cache/huggingface "
                                          f"lmsysorg/sglang@sha256:{'9' * 64} python3 -m sglang.launch_server "
                                          f"--model-path org/inkling --revision {'a' * 40}'\n")
            elif vllm == "qwen4-35b":
                # SGLang's own image for Qwen4 by digest (another than the 27B's and Inkling's), its checkpoint at its revision
                # (its unit's shape: the MTP head and the tokenizer are in the checkpoint)
                (unit_dir / u).write_text(f"[Unit]\nExecStart=/bin/bash -c 'exec /usr/bin/docker run -v {hf}:/root/.cache/huggingface "
                                          f"lmsysorg/sglang@sha256:{'8' * 64} python3 -m sglang.launch_server "
                                          f"--model-path org/qwen4-35b --revision {'a' * 40}'\n")
            else:
                (unit_dir / u).write_text(f"[Unit]\nExecStart=/usr/bin/docker run qwen38-{vllm}:test\n"
                                          if vllm == "kolibri" else "[Unit]\n")
        # a Nemotron lane's own first Load fetched its checkpoint into that cache
        for lane in set(prepared) & {"nemotron", "nemotron-super", "flash-local", "ornith-122b", "flash-unsloth", "transcribe",
                                     "lfm25", "lfm3", "inkling", "qwen4-35b"}:
            (hf / "hub" / f"models--org--{lane}").mkdir(parents=True)
        # a prepared lane: its runtime is on the box (the venv and its wheel's note; a vLLM lane's image)
        for lane in prepared:
            if lane in ("image", "video", "image-h3"):
                d = t / "home" / ".local" / "share" / f"qwen38-{lane}"
                (d / "venv" / "bin").mkdir(parents=True)
                (d / "venv" / "bin" / "python").write_text("#!/bin/sh\n")
                (d / "venv" / "bin" / "python").chmod(0o755)
                (d / "sglang-wheel").write_text("0.5.21\n")
        # begun: its venv and no wheel's note (a lane installed before the note, or a first Load
        # that stopped on the way)
        for lane in begun:
            d = t / "home" / ".local" / "share" / f"qwen38-{lane}"
            (d / "venv" / "bin").mkdir(parents=True)
            (d / "venv" / "bin" / "python").write_text("#!/bin/sh\n")
            (d / "venv" / "bin" / "python").chmod(0o755)
        repo = t / "repo"
        repo.mkdir()
        log = t / "calls"
        log.write_text("")
        for name, rc in (("install-image.sh", image_rc), ("install-video.sh", video_rc),
                         ("install-kolibri.sh", kolibri_rc), ("install-nemotron.sh", nemotron_rc),
                         ("install-nemotron-super.sh", super_rc), ("install-flash-local.sh", flocal_rc),
                         ("install-ornith-122b.sh", ornith_rc), ("install-flash-unsloth.sh", unsloth_rc),
                         ("install-image-h3.sh", h3_rc), ("install-transcribe.sh", tr_rc), ("install-lfm25.sh", lfm25_rc),
                         ("install-lfm3.sh", lfm3_rc), ("install-inkling.sh", inkling_rc), ("install-qwen4-35b.sh", qwen4_rc),
                         ("install-embeddings.sh", embed_rc),
                         ("install-clipstral.sh", clip_rc), ("install-ocr.sh", ocr_rc)):
            # a lane in waits: its --units-only leaves its new unit waiting for its Load (lanes.sh's unit_put)
            lane = name[len("install-"):-len(".sh")]
            wait = (f'case "$*" in *--units-only*) mkdir -p "{t}/pending"; echo new > "{t}/pending/qwen38-{lane}.service"; '
                    f'echo "image x@sha256:1" > "{t}/pending/qwen38-{lane}.service.needs" ;; esac\n') if lane in waits else ""
            stub(repo / name, f'echo "{name} $*" >> "{log}"\n' + wait +
                              f'case "$*" in *--no-smoke*) exit {rc} ;; esac\nexit 0')
        (repo / "oc-fit-limits.py").write_text(f"open({str(log)!r}, 'a').write('oc-fit-limits\\n')\n")
        bin_ = t / "bin"
        bin_.mkdir()
        stub(bin_ / "sudo", f'echo "sudo $*" >> "{log}"')
        stub(bin_ / "curl", "exit 0")
        # docker image inspect: a vLLM lane's image is there when that lane is prepared
        # the Nemotron lanes' one image is there when either lane is prepared
        have = {"kolibri": "kolibri" in prepared,
                "nemotron": bool({"nemotron", "nemotron-super"} & set(prepared)) if nemotron_image is None else nemotron_image}
        stub(bin_ / "docker", 'case "$*" in ' + "".join(f"*qwen38-{v}:*) exit {0 if have[v] else 1} ;; "
                                                        for v in ("kolibri", "nemotron"))
             + f"*org/b12x@sha256:*) exit {0 if {'flash-local', 'ornith-122b'} & set(prepared) else 1} ;; "
             + f"*llama.cpp@sha256:*) exit {0 if {'flash-unsloth', 'transcribe'} & set(prepared) else 1} ;; "
             + f"*lmsysorg/sglang@sha256:{'9' * 64}*) exit {0 if 'inkling' in prepared else 1} ;; "
             + f"*lmsysorg/sglang@sha256:{'8' * 64}*) exit {0 if 'qwen4-35b' in prepared else 1} ;; "
             + f"*lmsysorg/sglang@sha256:*) exit {0 if 'lfm25' in prepared else 1} ;; "
             + f"*vllm/vllm-openai@sha256:*) exit {0 if 'lfm3' in prepared else 1} ;; " + "esac\nexit 1")
        block = self.BLOCK.replace("/etc/systemd/system/", f"{unit_dir}/")
        # lanes.sh first, as install.sh sources it (side_nemotron_begun reads a unit's cache through it),
        # then this test's own stale_since
        script = ("set -euo pipefail\nRECOMMENDED=0\nstep(){ echo \"STEP $*\"; }\ndie(){ echo \"DIE $*\"; exit 1; }\n"
                  + f'LANES_UNIT_DIR="{unit_dir}"; CONFIG_DIR="{t}"; . "{REPO}/lanes.sh"\n'
                  "stale_since(){ return 1; }\n" + f'HOME="{t}/home"; ALL_WEIGHTS={all_weights}; PENDING_PUT={pending_put}\n'
                  "lane_title(){ echo \"$1\"; }\n"
                  # the clients' entry follows the unit the lane's installer rendered (install.sh defines it above
                  # this block; its own behaviour is tests/test_install_unsloth_target_moves.py)
                  + f'unsloth_clients_follow(){{ echo "clients follow" >> "{log}"; }}\n'
                  + self.MODES.replace("/etc/systemd/system/", f"{unit_dir}/") +
                  f'prove_text_lane(){{ echo "prove $*" >> "{log}"; case "$1" in {prove_fail or "__none__"}) return 1 ;; esac; }}\n'
                  f'REPO_DIR="{repo}"; CONFIG_DIR="{t}"; LANE=27b; UNIT_NAME=qwen38-sglang.service; SMOKE_MODEL=qwen3.8-27b\n'
                  f'KOLIBRI_UNIT_PATH="{unit_dir}/qwen38-kolibri.service"; NEMOTRON_UNIT_PATH="{unit_dir}/qwen38-nemotron.service"\n'
                  f'NEMOTRON_SUPER_UNIT_PATH="{unit_dir}/qwen38-nemotron-super.service"\n'
                  f'FLASH_LOCAL_UNIT_PATH="{unit_dir}/qwen38-flash-local.service"\n'
                  f'ORNITH_122B_UNIT_PATH="{unit_dir}/qwen38-ornith-122b.service"\n'
                  f'FLASH_UNSLOTH_UNIT_PATH="{unit_dir}/qwen38-flash-unsloth.service"\n'
                  f'TRANSCRIBE_UNIT_PATH="{unit_dir}/qwen38-transcribe.service"\n'
                  f'LFM25_UNIT_PATH="{unit_dir}/qwen38-lfm25.service"\n'
                  f'LFM3_UNIT_PATH="{unit_dir}/qwen38-lfm3.service"\n'
                  f'INKLING_UNIT_PATH="{unit_dir}/qwen38-inkling.service"\n'
                  f'QWEN4_35B_UNIT_PATH="{unit_dir}/qwen38-qwen4-35b.service"\n'
                  f'EMBEDDINGS_UNIT_PATH="{unit_dir}/qwen38-embed.service"\n'
                  f'CLIPSTRAL_UNIT_PATH="{unit_dir}/qwen38-clipstral.service"\n'
                  f'OCR_UNIT_PATH="{unit_dir}/qwen38-ocr.service"\n'
                  'KEEPALIVE_UNIT=qwen38-keepalive.service; PORT=30000; PROXY_PORT=30001; CONTEXT_MODE=1m; OPENCODE=1; KA_CHANGED=0\n'
                  f"WANT_IMAGE={want_image}; WANT_VIDEO={want_video}; WITH_IMAGE={with_image}; WITH_VIDEO={with_video}\n"
                  f"WITH_FLASH={with_flash}; WITH_27B=0; WANT_KOLIBRI={want_kolibri}; WITH_KOLIBRI={with_kolibri}\n"
                  f"WANT_NEMOTRON={want_nemotron}; WITH_NEMOTRON={with_nemotron}\n"
                  f"WANT_NEMOTRON_SUPER={want_super}; WITH_NEMOTRON_SUPER={with_super}\n"
                  f"WANT_FLASH_LOCAL={want_flocal}; WITH_FLASH_LOCAL={with_flocal}\n"
                  f"WANT_ORNITH_122B={want_ornith}; WITH_ORNITH_122B={with_ornith}\n"
                  f"WANT_FLASH_UNSLOTH={want_unsloth}; WITH_FLASH_UNSLOTH={with_unsloth}\n"
                  f"WANT_IMAGE_H3={want_h3}; WITH_IMAGE_H3={with_h3}\n"
                  f"WANT_TRANSCRIBE={want_tr}; WITH_TRANSCRIBE={with_tr}\n"
                  f"WANT_LFM25={want_lfm25}; WITH_LFM25={with_lfm25}\n"
                  f"WANT_LFM3={want_lfm3}; WITH_LFM3={with_lfm3}\n"
                  f"WANT_INKLING={want_inkling}; WITH_INKLING={with_inkling}\n"
                  f"WANT_QWEN4_35B={want_qwen4}; WITH_QWEN4_35B={with_qwen4}\n"
                  f"WANT_EMBEDDINGS={want_embed}; WITH_EMBEDDINGS={with_embed}\n"
                  f"WANT_CLIPSTRAL={want_clip}; WITH_CLIPSTRAL={with_clip}\n"
                  f"WANT_OCR={want_ocr}; WITH_OCR={with_ocr}\n"
                  # the speech lane (v1.58.0) is no GPU lane and has its own tests (test_install_speech_default.py):
                  # left out here, so these runs stay the GPU lanes' alone
                  "WANT_SPEECH=0; WITH_SPEECH=0\n"
                  f"SECOND_LANE=flash; SECOND_UNIT=qwen38-flash.service; SECOND_STATE={second_state}; SECOND_FRESH={second_fresh}; SECOND_NEW={second_fresh if second_new is None else second_new}\n"
                  + block + '\necho "STATES second=$SECOND_STATE image=$IMAGE_STATE video=$VIDEO_STATE kolibri=$KOLIBRI_STATE'
                  ' nemotron=$NEMOTRON_STATE super=$NEMOTRON_SUPER_STATE flocal=$FLASH_LOCAL_STATE ornith=$ORNITH_122B_STATE'
                  ' unsloth=$FLASH_UNSLOTH_STATE h3=$IMAGE_H3_STATE tr=$TRANSCRIBE_STATE lfm25=$LFM25_STATE lfm3=$LFM3_STATE'
                  ' inkling=$INKLING_STATE qwen4=$QWEN4_35B_STATE'
                  ' embed=$EMBEDDINGS_STATE clip=$CLIPSTRAL_STATE ocr=$OCR_STATE"\n')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                           env={"PATH": f"{bin_}:/usr/bin:/bin"})
        return r.returncode, r.stdout + r.stderr, log.read_text().splitlines()

    def test_a_new_box_installs_the_side_lanes_on_demand_and_proves_its_text_lanes(self):
        # their units only: the cockpit's first Load of each builds it (on demand, 2026-10-14)
        rc, out, calls = self.end()
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, [
            "install-image.sh --units-only", "install-video.sh --units-only", "install-kolibri.sh --units-only",
            "install-nemotron.sh --units-only", "install-nemotron-super.sh --units-only",
            "sudo systemctl stop qwen38-sglang.service",
            "prove qwen38-flash.service qwen3.8-flash-next stop",
            "prove qwen38-sglang.service qwen3.8-27b",
            "sudo systemctl restart qwen38-keepalive.service", "oc-fit-limits"])
        self.assertIn("STATES second=proved image=units video=units kolibri=units nemotron=units super=units", out)

    def test_all_weights_prepares_then_proves_each_lane_and_its_own_last(self):
        rc, out, calls = self.end(all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, [
            "install-image.sh --no-smoke", "install-video.sh --no-smoke", "install-kolibri.sh --no-smoke",
            "install-nemotron.sh --no-smoke", "install-nemotron-super.sh --no-smoke",
            "sudo systemctl stop qwen38-sglang.service",
            "prove qwen38-flash.service qwen3.8-flash-next stop",
            "install-image.sh ", "install-video.sh ", "install-kolibri.sh ", "install-nemotron.sh ", "install-nemotron-super.sh ",
            "prove qwen38-sglang.service qwen3.8-27b",
            "sudo systemctl restart qwen38-keepalive.service", "oc-fit-limits"])
        self.assertIn("STATES second=proved image=proved video=proved kolibri=proved nemotron=proved super=proved", out)

    def test_a_lane_not_prepared_yet_stays_units_only_on_an_update(self):
        rc, out, calls = self.end(units=("qwen38-image.service", "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service", "qwen38-nemotron-super.service"),
                                  second_fresh=0)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-image.sh --units-only", "install-video.sh --units-only",
                                 "install-kolibri.sh --units-only", "install-nemotron.sh --units-only", "install-nemotron-super.sh --units-only"])
        self.assertIn("STATES second=installed image=units video=units kolibri=units nemotron=units super=units", out)

    def test_a_routine_update_proves_nothing_and_keeps_the_lane_serving(self):
        rc, out, calls = self.end(units=("qwen38-image.service", "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service", "qwen38-nemotron-super.service"),
                                  second_fresh=0, prepared=("image", "video", "kolibri", "nemotron", "nemotron-super"))
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-image.sh --no-smoke", "install-video.sh --no-smoke",
                                 "install-kolibri.sh --no-smoke", "install-nemotron.sh --no-smoke", "install-nemotron-super.sh --no-smoke"])
        self.assertIn("STATES second=installed image=installed video=installed kolibri=installed nemotron=installed super=installed", out)

    def test_an_update_of_a_lane_whose_new_unit_lacks_what_the_box_has_waits_for_its_load(self):
        # decisions 1404 and 1408 to 1410: its units first; its new unit waits, so nothing more for it this run; the
        # others, nothing waiting, are updated whole as before (nothing to download)
        rc, out, calls = self.end(units=("qwen38-image.service", "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service", "qwen38-nemotron-super.service"),
                                  second_fresh=0, prepared=("image", "video", "kolibri", "nemotron", "nemotron-super"),
                                  pending_put=1, waits=("image",))
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-image.sh --units-only",
                                 "install-video.sh --units-only", "install-video.sh --no-smoke",
                                 "install-kolibri.sh --units-only", "install-kolibri.sh --no-smoke",
                                 "install-nemotron.sh --units-only", "install-nemotron.sh --no-smoke",
                                 "install-nemotron-super.sh --units-only", "install-nemotron-super.sh --no-smoke"])
        self.assertIn("STATES second=installed image=units video=installed", out)
        self.assertIn("the image lane's update waits for its next Load, which downloads what it lacks (image x@sha256:1)", out)

    def test_a_lane_named_or_all_weights_is_updated_whole_now(self):
        for kw in ({"with_image": 1}, {"all_weights": 1}):
            with self.subTest(**kw):
                rc, out, calls = self.end(units=("qwen38-image.service",), second_fresh=0, prepared=("image",),
                                          want_video=0, want_kolibri=0, want_nemotron=0, want_super=0,
                                          pending_put=1, waits=("image",), **kw)
                self.assertEqual(rc, 0, out)
                self.assertEqual(calls[0], "install-image.sh --no-smoke")
                self.assertNotIn("install-image.sh --units-only", calls)

    def test_a_nemotron_lane_is_begun_by_its_own_load_not_by_the_image_the_two_share(self):
        # Bolt's first Load built the image the two Nemotron lanes run: Super VL, never loaded,
        # stays its units only, and the reverse (found in review, 2026-10-16: the image alone
        # called it begun, and the update installed it whole, 77 GB fetched nobody asked for)
        units = ("qwen38-image.service", "qwen38-video.service", "qwen38-kolibri.service",
                 "qwen38-nemotron.service", "qwen38-nemotron-super.service")
        for loaded, other in (("nemotron", "nemotron-super"), ("nemotron-super", "nemotron")):
            with self.subTest(loaded=loaded):
                rc, out, calls = self.end(units=units, second_fresh=0, prepared=(loaded,))
                self.assertEqual(rc, 0, out)
                self.assertIn(f"install-{loaded}.sh --no-smoke", calls)
                self.assertIn(f"install-{other}.sh --units-only", calls)
                self.assertNotIn(f"install-{other}.sh --no-smoke", calls)
        # the image there with neither checkpoint: neither lane is begun
        rc, out, calls = self.end(units=units, second_fresh=0, nemotron_image=True)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-nemotron.sh --units-only", calls)
        self.assertIn("install-nemotron-super.sh --units-only", calls)

    def test_the_flash_local_lane_comes_as_its_units_on_a_new_box_and_whole_with_all_weights(self):
        rc, out, calls = self.end(want_flocal=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls[:6], [
            "install-image.sh --units-only", "install-video.sh --units-only", "install-kolibri.sh --units-only",
            "install-nemotron.sh --units-only", "install-nemotron-super.sh --units-only", "install-flash-local.sh --units-only"])
        self.assertIn("flocal=units", out)
        rc, out, calls = self.end(want_flocal=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-flash-local.sh --no-smoke", calls)
        self.assertIn("install-flash-local.sh ", calls)              # its proof, after the others'
        self.assertLess(calls.index("install-nemotron-super.sh "), calls.index("install-flash-local.sh "))
        self.assertIn("flocal=proved", out)
        # left out (--no-flash-local): nothing of it runs
        rc, out, calls = self.end(want_flocal=0, all_weights=1)
        self.assertFalse([c for c in calls if c.startswith("install-flash-local.sh")], calls)

    def test_the_flash_local_lane_is_begun_by_its_image_and_its_checkpoint(self):
        # its first Load pulled its image and fetched its checkpoint: an update installs it whole
        units = ("qwen38-flash-local.service",)
        rc, out, calls = self.end(units=units, second_fresh=0, prepared=("flash-local",), want_image=0, want_video=0,
                                  want_kolibri=0, want_nemotron=0, want_super=0, want_flocal=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-flash-local.sh --no-smoke"])
        self.assertIn("flocal=installed", out)
        # its unit alone, never loaded: its units only, as on a new box
        rc, out, calls = self.end(units=units, second_fresh=0, want_image=0, want_video=0,
                                  want_kolibri=0, want_nemotron=0, want_super=0, want_flocal=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-flash-local.sh --units-only"])

    def test_the_ornith_lane_comes_as_its_units_on_a_new_box_and_whole_with_all_weights(self):
        rc, out, calls = self.end(want_flocal=1, want_ornith=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls[:7], [
            "install-image.sh --units-only", "install-video.sh --units-only", "install-kolibri.sh --units-only",
            "install-nemotron.sh --units-only", "install-nemotron-super.sh --units-only", "install-flash-local.sh --units-only",
            "install-ornith-122b.sh --units-only"])
        self.assertIn("ornith=units", out)
        rc, out, calls = self.end(want_flocal=1, want_ornith=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-ornith-122b.sh --no-smoke", calls)
        self.assertIn("install-ornith-122b.sh ", calls)              # its proof, after the others'
        self.assertLess(calls.index("install-flash-local.sh "), calls.index("install-ornith-122b.sh "))
        self.assertIn("ornith=proved", out)
        # left out (--no-ornith-122b): nothing of it runs
        rc, out, calls = self.end(want_flocal=1, want_ornith=0, all_weights=1)
        self.assertFalse([c for c in calls if c.startswith("install-ornith-122b.sh")], calls)

    def test_the_ornith_lane_is_begun_by_its_own_checkpoint_not_by_the_image_it_shares(self):
        # the Qwen3.8 Flash-Next FP4-Local lane loaded: the image the two run is here, Ornith's checkpoint is not;
        # read by the image alone, the next update would have fetched 78 GB nobody asked for (the
        # Nemotron lanes' lesson, 2026-10-16)
        units = ("qwen38-flash-local.service", "qwen38-ornith-122b.service")
        only = dict(second_fresh=0, want_image=0, want_video=0, want_kolibri=0, want_nemotron=0, want_super=0,
                    want_flocal=1, want_ornith=1)
        rc, out, calls = self.end(units=units, prepared=("flash-local",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-flash-local.sh --no-smoke", "install-ornith-122b.sh --units-only"])
        # its own first Load fetched its checkpoint: an update installs it whole
        rc, out, calls = self.end(units=units, prepared=("flash-local", "ornith-122b"), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-flash-local.sh --no-smoke", "install-ornith-122b.sh --no-smoke"])
        self.assertIn("ornith=installed", out)

    def test_the_unsloth_lane_comes_as_its_units_on_a_new_box_and_whole_with_all_weights(self):
        rc, out, calls = self.end(want_flocal=1, want_ornith=1, want_unsloth=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls[5:8], ["install-flash-local.sh --units-only", "install-ornith-122b.sh --units-only",
                                      "install-flash-unsloth.sh --units-only"])
        self.assertIn("unsloth=units", out)
        rc, out, calls = self.end(want_flocal=1, want_ornith=1, want_unsloth=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-flash-unsloth.sh --no-smoke", calls)
        self.assertIn("install-flash-unsloth.sh ", calls)            # its proof, after the others'
        self.assertLess(calls.index("install-ornith-122b.sh "), calls.index("install-flash-unsloth.sh "))
        self.assertIn("unsloth=proved", out)
        # left out (--no-flash-unsloth): nothing of it runs
        rc, out, calls = self.end(want_unsloth=0, all_weights=1)
        self.assertFalse([c for c in calls if c.startswith("install-flash-unsloth.sh")], calls)

    def test_the_unsloth_lane_is_begun_by_its_image_and_its_gguf_repository(self):
        # its first Load pulled its image and fetched its files: an update installs it whole. Its unit names its model's
        # snapshot and its draft's on one line: read as two folders, the lane was never begun (found writing this, v1.48)
        units = ("qwen38-flash-unsloth.service",)
        only = dict(second_fresh=0, want_image=0, want_video=0, want_kolibri=0, want_nemotron=0, want_super=0,
                    want_unsloth=1)
        rc, out, calls = self.end(units=units, prepared=("flash-unsloth",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-flash-unsloth.sh --no-smoke", "clients follow"])
        self.assertIn("unsloth=installed", out)
        # its unit alone, never loaded: its units only, as on a new box
        rc, out, calls = self.end(units=units, **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-flash-unsloth.sh --units-only", "clients follow"])

    def test_a_failed_unsloth_install_is_said_and_the_rest_goes_on(self):
        rc, out, calls = self.end(want_unsloth=1, unsloth_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: the Qwen3.8 Flash-Next Unsloth GGUF lane did not install", out)
        self.assertNotIn("install-flash-unsloth.sh ", calls)          # nothing to prove
        self.assertNotIn("clients follow", calls)                     # the unit, and so the entry, are as they were
        self.assertIn("unsloth=failed", out)

    def test_the_minimax_h3_image_lane_comes_as_its_units_on_a_new_box_and_whole_with_all_weights(self):
        # the lane on demand (v1.50), as every side lane: its unit on a new box, its first Load builds it
        rc, out, calls = self.end(want_unsloth=1, want_h3=1)
        self.assertEqual(rc, 0, out)
        # after the Unsloth lane's installer, its clients follow its unit (v1.49.0), then this lane's
        self.assertEqual(calls[5:8], ["install-flash-unsloth.sh --units-only", "clients follow", "install-image-h3.sh --units-only"])
        self.assertIn("h3=units", out)
        rc, out, calls = self.end(want_unsloth=1, want_h3=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-image-h3.sh --no-smoke", calls)
        self.assertLess(calls.index("install-flash-unsloth.sh "), calls.index("install-image-h3.sh "))   # its proof, last
        self.assertLess(calls.index("install-image-h3.sh "), calls.index("prove qwen38-sglang.service qwen3.8-27b"))
        self.assertIn("h3=proved", out)
        # left out (--no-image-h3): nothing of it runs
        rc, out, calls = self.end(want_h3=0, all_weights=1)
        self.assertFalse([c for c in calls if c.startswith("install-image-h3.sh")], calls)

    def test_the_minimax_h3_image_lane_is_begun_by_its_runtime(self):
        # its first Load built its venv and wrote its wheel's note: an update installs it whole
        only = dict(second_fresh=0, want_image=0, want_video=0, want_kolibri=0, want_nemotron=0, want_super=0, want_h3=1)
        rc, out, calls = self.end(units=("qwen38-image-h3.service",), prepared=("image-h3",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-image-h3.sh --no-smoke"])
        self.assertIn("h3=installed", out)
        rc, out, calls = self.end(units=("qwen38-image-h3.service",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-image-h3.sh --units-only"])

    def test_a_failed_minimax_h3_image_install_is_said_and_the_rest_goes_on(self):
        rc, out, calls = self.end(want_h3=1, h3_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: the MiniMax-H3-Image lane did not install", out)
        self.assertNotIn("install-image-h3.sh ", calls)              # nothing to prove
        self.assertIn("h3=failed", out)

    def test_the_nvidia_nemotron_transcribe_lane_comes_as_its_units_on_a_new_box_and_whole_with_all_weights(self):
        # the lane on demand (v1.51), as every side lane: its unit on a new box, its first Load pulls its image and
        # fetches its files
        rc, out, calls = self.end(want_h3=1, want_tr=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls[5:7], ["install-image-h3.sh --units-only", "install-transcribe.sh --units-only"])
        self.assertIn("tr=units", out)
        rc, out, calls = self.end(want_h3=1, want_tr=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-transcribe.sh --no-smoke", calls)
        self.assertLess(calls.index("install-image-h3.sh "), calls.index("install-transcribe.sh "))   # its proof, last
        self.assertLess(calls.index("install-transcribe.sh "), calls.index("prove qwen38-sglang.service qwen3.8-27b"))
        self.assertIn("tr=proved", out)
        # left out (--no-transcribe): nothing of it runs
        rc, out, calls = self.end(want_tr=0, all_weights=1)
        self.assertFalse([c for c in calls if c.startswith("install-transcribe.sh")], calls)

    def test_the_nvidia_nemotron_transcribe_lane_is_begun_by_its_image_and_its_gguf_repository(self):
        # its first Load pulled llama.cpp's image and fetched its files: an update installs it whole
        units = ("qwen38-transcribe.service",)
        only = dict(second_fresh=0, want_image=0, want_video=0, want_kolibri=0, want_nemotron=0, want_super=0, want_tr=1)
        rc, out, calls = self.end(units=units, prepared=("transcribe",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-transcribe.sh --no-smoke"])
        self.assertIn("tr=installed", out)
        # its unit alone, never loaded: its units only, as on a new box
        rc, out, calls = self.end(units=units, **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-transcribe.sh --units-only"])

    def test_a_failed_nvidia_nemotron_transcribe_install_is_said_and_the_rest_goes_on(self):
        rc, out, calls = self.end(want_tr=1, tr_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: the NVIDIA Nemotron Transcribe lane did not install", out)
        self.assertNotIn("install-transcribe.sh ", calls)              # nothing to prove
        self.assertIn("tr=failed", out)

    def test_the_lfm25_lane_comes_as_its_units_on_a_new_box_and_whole_with_all_weights(self):
        # on demand, as every side lane: its unit on a new box, its first Load pulls its image (the 27B's) and its switch
        # fetches its checkpoint and its draft
        rc, out, calls = self.end(want_tr=1, want_lfm25=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls[5:7], ["install-transcribe.sh --units-only", "install-lfm25.sh --units-only"])
        self.assertIn("lfm25=units", out)
        rc, out, calls = self.end(want_tr=1, want_lfm25=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-lfm25.sh --no-smoke", calls)
        self.assertLess(calls.index("install-transcribe.sh "), calls.index("install-lfm25.sh "))   # its proof, last
        self.assertLess(calls.index("install-lfm25.sh "), calls.index("prove qwen38-sglang.service qwen3.8-27b"))
        self.assertIn("lfm25=proved", out)
        # left out (--no-lfm25): nothing of it runs
        rc, out, calls = self.end(want_lfm25=0, all_weights=1)
        self.assertFalse([c for c in calls if c.startswith("install-lfm25.sh")], calls)

    def test_the_lfm25_lane_is_begun_by_its_image_and_its_checkpoint(self):
        # its first Load had the 27B's image and fetched its checkpoint: an update installs it whole
        units = ("qwen38-lfm25.service",)
        only = dict(second_fresh=0, want_image=0, want_video=0, want_kolibri=0, want_nemotron=0, want_super=0, want_lfm25=1)
        rc, out, calls = self.end(units=units, prepared=("lfm25",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-lfm25.sh --no-smoke"])
        self.assertIn("lfm25=installed", out)
        # its unit alone, never loaded: its units only, as on a new box
        rc, out, calls = self.end(units=units, **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-lfm25.sh --units-only"])

    def test_a_failed_lfm25_install_is_said_and_the_rest_goes_on(self):
        rc, out, calls = self.end(want_lfm25=1, lfm25_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: the Liquid AI LFM2.5 24B-A2B lane did not install", out)
        self.assertNotIn("install-lfm25.sh ", calls)              # nothing to prove
        self.assertIn("lfm25=failed", out)

    def test_the_lfm3_lane_comes_as_its_units_on_a_new_box_and_whole_with_all_weights(self):
        # on demand, as every side lane: its unit on a new box, its first Load pulls its image and its switch fetches its
        # checkpoint
        rc, out, calls = self.end(want_lfm25=1, want_lfm3=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls[5:7], ["install-lfm25.sh --units-only", "install-lfm3.sh --units-only"])
        self.assertIn("lfm3=units", out)
        rc, out, calls = self.end(want_lfm25=1, want_lfm3=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-lfm3.sh --no-smoke", calls)
        self.assertLess(calls.index("install-lfm25.sh "), calls.index("install-lfm3.sh "))   # its proof, last
        self.assertLess(calls.index("install-lfm3.sh "), calls.index("prove qwen38-sglang.service qwen3.8-27b"))
        self.assertIn("lfm3=proved", out)
        rc, out, calls = self.end(want_lfm3=0, all_weights=1)
        self.assertFalse([c for c in calls if c.startswith("install-lfm3.sh")], calls)

    def test_the_lfm3_lane_is_begun_by_its_image_and_its_checkpoint(self):
        units = ("qwen38-lfm3.service",)
        only = dict(second_fresh=0, want_image=0, want_video=0, want_kolibri=0, want_nemotron=0, want_super=0, want_lfm3=1)
        rc, out, calls = self.end(units=units, prepared=("lfm3",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-lfm3.sh --no-smoke"])
        self.assertIn("lfm3=installed", out)
        rc, out, calls = self.end(units=units, **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-lfm3.sh --units-only"])

    def test_a_failed_lfm3_install_is_said_and_the_rest_goes_on(self):
        rc, out, calls = self.end(want_lfm3=1, lfm3_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: the Liquid AI LFM3 lane did not install", out)
        self.assertNotIn("install-lfm3.sh ", calls)              # nothing to prove
        self.assertIn("lfm3=failed", out)

    def test_the_inkling_lane_comes_as_its_units_on_a_new_box_and_whole_with_all_weights(self):
        # on demand, as every side lane: its unit on a new box, its first Load pulls its image and its switch fetches its
        # checkpoint
        rc, out, calls = self.end(want_lfm3=1, want_inkling=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls[5:7], ["install-lfm3.sh --units-only", "install-inkling.sh --units-only"])
        self.assertIn("inkling=units", out)
        rc, out, calls = self.end(want_lfm3=1, want_inkling=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-inkling.sh --no-smoke", calls)
        self.assertLess(calls.index("install-lfm3.sh "), calls.index("install-inkling.sh "))   # its proof, last
        self.assertLess(calls.index("install-inkling.sh "), calls.index("prove qwen38-sglang.service qwen3.8-27b"))
        self.assertIn("inkling=proved", out)
        rc, out, calls = self.end(want_inkling=0, all_weights=1)
        self.assertFalse([c for c in calls if c.startswith("install-inkling.sh")], calls)

    def test_the_inkling_lane_is_begun_by_its_own_image_and_its_checkpoint(self):
        units = ("qwen38-inkling.service",)
        only = dict(second_fresh=0, want_image=0, want_video=0, want_kolibri=0, want_nemotron=0, want_super=0,
                    want_inkling=1)
        rc, out, calls = self.end(units=units, prepared=("inkling",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-inkling.sh --no-smoke"])
        self.assertIn("inkling=installed", out)
        # the 27B lane's image there is not its own: its units only, as on a new box
        rc, out, calls = self.end(units=units, prepared=("lfm25",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-inkling.sh --units-only"])

    def test_a_failed_inkling_install_is_said_and_the_rest_goes_on(self):
        rc, out, calls = self.end(want_inkling=1, inkling_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: the Inkling 2 Mini lane did not install", out)
        self.assertNotIn("install-inkling.sh ", calls)              # nothing to prove
        self.assertIn("inkling=failed", out)

    def test_the_qwen4_lane_comes_as_its_units_on_a_new_box_and_whole_with_all_weights(self):
        # on demand, as every side lane: its unit on a new box, its first Load pulls its image and its switch fetches its
        # checkpoint
        rc, out, calls = self.end(want_inkling=1, want_qwen4=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls[5:7], ["install-inkling.sh --units-only", "install-qwen4-35b.sh --units-only"])
        self.assertIn("qwen4=units", out)
        rc, out, calls = self.end(want_inkling=1, want_qwen4=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("install-qwen4-35b.sh --no-smoke", calls)
        self.assertLess(calls.index("install-inkling.sh "), calls.index("install-qwen4-35b.sh "))   # its proof, last
        self.assertLess(calls.index("install-qwen4-35b.sh "), calls.index("prove qwen38-sglang.service qwen3.8-27b"))
        self.assertIn("qwen4=proved", out)
        rc, out, calls = self.end(want_qwen4=0, all_weights=1)
        self.assertFalse([c for c in calls if c.startswith("install-qwen4-35b.sh")], calls)

    def test_the_qwen4_lane_is_begun_by_its_own_image_and_its_checkpoint(self):
        units = ("qwen38-qwen4-35b.service",)
        only = dict(second_fresh=0, want_image=0, want_video=0, want_kolibri=0, want_nemotron=0, want_super=0,
                    want_qwen4=1)
        rc, out, calls = self.end(units=units, prepared=("qwen4-35b",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-qwen4-35b.sh --no-smoke"])
        self.assertIn("qwen4=installed", out)
        # the Inkling 2 Mini lane's image there is not its own: its units only, as on a new box
        rc, out, calls = self.end(units=units, prepared=("inkling",), **only)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-qwen4-35b.sh --units-only"])

    def test_a_failed_qwen4_install_is_said_and_the_rest_goes_on(self):
        rc, out, calls = self.end(want_qwen4=1, qwen4_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: the Qwen4 35B-A3B lane did not install", out)
        self.assertNotIn("install-qwen4-35b.sh ", calls)              # nothing to prove
        self.assertIn("qwen4=failed", out)

    # the lanes beside every lane, on the CPU, and the OvisOCR3 lane on the GPU with its share: (this harness's name for it,
    # its flag's, its name)
    BESIDE = (("embed", "embeddings", "pplx-embed v1 0.6B"), ("clip", "clipstral", "Mistral Multimodal Embed 1B"),
              ("ocr", "ocr", "OvisOCR3"))

    def test_an_embed_lane_is_installed_on_demand_beside_every_lane(self):
        # its units only, like any lane on demand: its first Load from the cockpit fetches its
        # model and starts it (decisions 1323 and 1494; 1624 for the second)
        for short, lane, _ in self.BESIDE:
            with self.subTest(lane):
                rc, out, calls = self.end(**{f"want_{short}": 1})
                self.assertEqual(rc, 0, out)
                self.assertIn(f"install-{lane}.sh --units-only", calls)
                self.assertNotIn(f"install-{lane}.sh --no-smoke", calls)
                self.assertIn(f"{short}=units", out)

    def test_an_embed_lane_named_is_installed_whole_and_proved_without_stopping_the_text_lane(self):
        # it runs on the CPU beside the lane that serves: its proof stops nothing, unlike the
        # proofs that take the GPU in turn (the review of the lane, 2026-11-19)
        for short, lane, _ in self.BESIDE:
            with self.subTest(lane):
                rc, out, calls = self.end(**{f"want_{short}": 1, f"with_{short}": 1}, second_state="off", second_fresh=0)
                self.assertEqual(rc, 0, out)
                self.assertEqual([c for c in calls if lane in c], [f"install-{lane}.sh --no-smoke", f"install-{lane}.sh "])
                self.assertNotIn("sudo systemctl stop", " ".join(calls))
                self.assertIn(f"{short}=proved", out)

    def test_a_failed_embed_install_is_said_and_the_rest_goes_on(self):
        for short, lane, name in self.BESIDE:
            with self.subTest(lane):
                rc, out, calls = self.end(**{f"want_{short}": 1, f"{short}_rc": 1}, all_weights=1)
                self.assertEqual(rc, 0, out)
                self.assertIn(f"NOTE: the {name} lane did not install", out)
                self.assertNotIn(f"install-{lane}.sh ", calls)        # nothing to prove
                self.assertIn(f"{short}=failed", out)

    def test_a_failed_ornith_install_is_said_and_the_rest_goes_on(self):
        rc, out, calls = self.end(want_ornith=1, ornith_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: the Ornith 1.5 122B lane did not install", out)
        self.assertNotIn("install-ornith-122b.sh ", calls)           # nothing to prove
        self.assertIn("ornith=failed", out)

    def test_a_failed_flash_local_install_is_said_and_the_rest_goes_on(self):
        rc, out, calls = self.end(want_flocal=1, flocal_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: the Qwen3.8 Flash-Next FP4-Local lane did not install", out)
        self.assertNotIn("install-flash-local.sh ", calls)           # nothing to prove
        self.assertIn("flocal=failed", out)

    def test_all_weights_proves_the_nemotron_lane_the_other_one_never_loaded(self):
        # --all-weights on a box where only Bolt was loaded: Super VL is new there, installed
        # whole and proved (the shared image called it begun, and it was installed unproved)
        units = ("qwen38-image.service", "qwen38-video.service", "qwen38-kolibri.service",
                 "qwen38-nemotron.service", "qwen38-nemotron-super.service")
        rc, out, calls = self.end(units=units, second_fresh=0, all_weights=1,
                                  prepared=("image", "video", "kolibri", "nemotron"))
        self.assertEqual(rc, 0, out)
        self.assertIn("install-nemotron-super.sh --no-smoke", calls)
        self.assertIn("install-nemotron-super.sh ", calls)          # its proof
        self.assertNotIn("install-nemotron.sh ", calls)              # Bolt was there: no proof
        self.assertIn("super=proved", out)

    def test_a_lane_from_before_the_wheels_note_is_updated_whole(self):
        # its venv and no note: installed whole before v1.24.0 (image) or v1.25.0 (video), when
        # the note did not exist; an update takes it whole, as every version did, and proves
        # nothing (found in review, 2026-10-15: it was given its units only, its runtime left)
        rc, out, calls = self.end(units=("qwen38-image.service", "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service", "qwen38-nemotron-super.service"),
                                  second_fresh=0, begun=("image", "video"), prepared=("kolibri", "nemotron", "nemotron-super"))
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["install-image.sh --no-smoke", "install-video.sh --no-smoke",
                                 "install-kolibri.sh --no-smoke", "install-nemotron.sh --no-smoke", "install-nemotron-super.sh --no-smoke"])
        self.assertIn("STATES second=installed image=installed video=installed kolibri=installed nemotron=installed super=installed", out)

    def test_all_weights_proves_the_lanes_a_box_had_the_units_of_only(self):
        # a box installed on demand (every unit there, no runtime): --all-weights builds each lane
        # whole and, new to it, proves each (found in review, 2026-10-15: it proved none)
        units = ("qwen38-image.service", "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service", "qwen38-nemotron-super.service")
        rc, out, calls = self.end(units=units, second_fresh=0, second_new=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, [
            "install-image.sh --no-smoke", "install-video.sh --no-smoke", "install-kolibri.sh --no-smoke",
            "install-nemotron.sh --no-smoke", "install-nemotron-super.sh --no-smoke",
            "sudo systemctl stop qwen38-sglang.service",
            "prove qwen38-flash.service qwen3.8-flash-next stop",
            "install-image.sh ", "install-video.sh ", "install-kolibri.sh ", "install-nemotron.sh ", "install-nemotron-super.sh ",
            "prove qwen38-sglang.service qwen3.8-27b",
            "sudo systemctl restart qwen38-keepalive.service", "oc-fit-limits"])
        self.assertIn("STATES second=proved image=proved video=proved kolibri=proved nemotron=proved super=proved", out)

    def test_a_lane_left_out_is_not_touched(self):
        rc, out, calls = self.end(units=("qwen38-video.service",), want_image=0, want_kolibri=0, second_fresh=0,
                                  prepared=("video",), want_nemotron=0, want_super=0)
        self.assertEqual(calls, ["install-video.sh --no-smoke"])
        self.assertIn("image=off", out)
        self.assertIn("kolibri=off", out)
        self.assertIn("nemotron=off", out)
        self.assertIn("super=off", out)

    def test_a_lane_that_does_not_install_is_not_proved_and_the_rest_goes_on(self):
        rc, out, calls = self.end(image_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("install-image.sh ", calls)
        self.assertIn("install-video.sh ", calls)
        self.assertIn("image=failed", out)
        rc, out, calls = self.end(kolibri_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("install-kolibri.sh ", calls)
        self.assertIn("install-image.sh ", calls)
        self.assertIn("install-nemotron.sh ", calls)
        self.assertIn("kolibri=failed", out)
        rc, out, calls = self.end(nemotron_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("install-nemotron.sh ", calls)
        self.assertIn("install-kolibri.sh ", calls)
        self.assertIn("install-nemotron-super.sh ", calls)
        self.assertIn("nemotron=failed", out)
        rc, out, calls = self.end(super_rc=1, all_weights=1)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("install-nemotron-super.sh ", calls)
        self.assertIn("install-nemotron.sh ", calls)
        self.assertIn("super=failed", out)

    def test_naming_a_lane_proves_it_on_an_update(self):
        units = ("qwen38-image.service", "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service", "qwen38-nemotron-super.service")
        prepared = ("image", "video", "kolibri", "nemotron", "nemotron-super")
        rc, out, calls = self.end(units=units, second_fresh=0, with_video=1, prepared=prepared)
        self.assertEqual(calls[5:], ["sudo systemctl stop qwen38-sglang.service", "install-video.sh ",
                                     "prove qwen38-sglang.service qwen3.8-27b",
                                     "sudo systemctl restart qwen38-keepalive.service", "oc-fit-limits"])
        self.assertIn("video=proved", out)
        rc, out, calls = self.end(units=units, second_fresh=0, with_flash=1, prepared=prepared)
        self.assertIn("prove qwen38-flash.service qwen3.8-flash-next stop", calls)
        rc, out, calls = self.end(units=units, second_fresh=0, with_kolibri=1, prepared=prepared)
        self.assertEqual(calls[5:], ["sudo systemctl stop qwen38-sglang.service", "install-kolibri.sh ",
                                     "prove qwen38-sglang.service qwen3.8-27b",
                                     "sudo systemctl restart qwen38-keepalive.service", "oc-fit-limits"])
        self.assertIn("kolibri=proved", out)
        rc, out, calls = self.end(units=units, second_fresh=0, with_nemotron=1, prepared=prepared)
        self.assertEqual(calls[5:], ["sudo systemctl stop qwen38-sglang.service", "install-nemotron.sh ",
                                     "prove qwen38-sglang.service qwen3.8-27b",
                                     "sudo systemctl restart qwen38-keepalive.service", "oc-fit-limits"])
        self.assertIn("nemotron=proved super=installed", out)
        rc, out, calls = self.end(units=units, second_fresh=0, with_super=1, prepared=prepared)
        self.assertEqual(calls[5:], ["sudo systemctl stop qwen38-sglang.service", "install-nemotron-super.sh ",
                                     "prove qwen38-sglang.service qwen3.8-27b",
                                     "sudo systemctl restart qwen38-keepalive.service", "oc-fit-limits"])
        self.assertIn("nemotron=installed super=proved", out)

    def test_naming_a_lane_not_prepared_yet_installs_it_whole_and_proves_it(self):
        units = ("qwen38-image.service", "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service", "qwen38-nemotron-super.service")
        rc, out, calls = self.end(units=units, second_fresh=0, with_image=1)
        self.assertEqual(calls[:5], ["install-image.sh --no-smoke", "install-video.sh --units-only",
                                     "install-kolibri.sh --units-only", "install-nemotron.sh --units-only", "install-nemotron-super.sh --units-only"])
        self.assertIn("install-image.sh ", calls)
        self.assertIn("image=proved video=units kolibri=units nemotron=units super=units", out)
        rc, out, calls = self.end(units=units, second_fresh=0, with_nemotron=1)
        self.assertEqual(calls[:5], ["install-image.sh --units-only", "install-video.sh --units-only",
                                     "install-kolibri.sh --units-only", "install-nemotron.sh --no-smoke",
                                     "install-nemotron-super.sh --units-only"])
        self.assertIn("install-nemotron.sh ", calls)
        self.assertIn("image=units video=units kolibri=units nemotron=proved super=units", out)
        rc, out, calls = self.end(units=units, second_fresh=0, with_super=1)
        self.assertEqual(calls[:5], ["install-image.sh --units-only", "install-video.sh --units-only",
                                     "install-kolibri.sh --units-only", "install-nemotron.sh --units-only",
                                     "install-nemotron-super.sh --no-smoke"])
        self.assertIn("install-nemotron-super.sh ", calls)
        self.assertIn("image=units video=units kolibri=units nemotron=units super=proved", out)

    def test_a_proof_that_fails_is_said_and_the_served_lane_still_comes_back(self):
        rc, out, calls = self.end(prove_fail="qwen38-flash.service")
        self.assertEqual(rc, 0, out)
        self.assertIn("second=unproved", out)
        self.assertEqual(calls[-3], "prove qwen38-sglang.service qwen3.8-27b")

    def test_a_served_lane_that_does_not_come_back_ends_the_run_and_says_how(self):
        rc, out, calls = self.end(prove_fail="qwen38-sglang.service")
        self.assertEqual(rc, 1)
        self.assertIn("DIE the 27B lane did not come back", out)
        self.assertIn("sudo systemctl start qwen38-sglang.service", out)


class ProvingATextLane(unittest.TestCase):
    """prove_text_lane as written, against stub systemctl, sudo, curl and journalctl."""
    FUNC = between("prove_text_lane(){", "\n}\n") + "\n}\n"

    def prove(self, answer='{"choices":[{"message":{"content":"READY"}}]}', health=0, active="activating",
              restarts_after=0, after="stop"):
        t = tmp("prove-")
        log = t / "calls"
        log.write_text("")
        bin_ = t / "bin"
        bin_.mkdir()
        (t / "answer.json").write_text(answer)
        stub(bin_ / "sudo", f'echo "sudo $*" >> "{log}"')
        stub(bin_ / "systemctl", f'case "$*" in *NRestarts*) n=$(cat "{t}/n" 2>/dev/null || echo 0); echo $n; '
                                 f'echo {restarts_after} > "{t}/n" ;; is-active*) echo {active} ;; esac')
        stub(bin_ / "curl", f'case "$*" in *"/health"*) exit {health} ;; *) cat "{t}/answer.json" ;; esac')
        stub(bin_ / "journalctl", "echo JOURNAL")
        stub(bin_ / "sleep", "exit 0")
        script = ("set -euo pipefail\nRECOMMENDED=0\nPORT=30000; KEY=k\n" + self.FUNC +
                  f'\nif prove_text_lane qwen38-flash.service qwen3.8-flash-next {after}; then echo RC0; else echo RC1; fi\n')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                           env={"PATH": f"{bin_}:/usr/bin:/bin"})
        return r.stdout + r.stderr, log.read_text().splitlines()

    def test_an_answer_is_a_proof_and_the_lane_is_stopped_after(self):
        out, calls = self.prove()
        self.assertIn("RC0", out)
        self.assertEqual(calls, ["sudo systemctl start qwen38-flash.service", "sudo systemctl stop qwen38-flash.service"])

    def test_the_served_lane_is_left_running(self):
        out, calls = self.prove(after="")
        self.assertIn("RC0", out)
        self.assertEqual(calls, ["sudo systemctl start qwen38-flash.service"])

    def test_a_run_of_bangs_is_the_known_corruption_not_an_answer(self):
        out, _ = self.prove(answer='{"choices":[{"message":{"content":"' + "!" * 40 + '"}}]}')
        self.assertIn("RC1", out)
        self.assertIn("CORRUPT", out)

    def test_a_unit_that_fails_or_relaunches_is_a_death(self):
        out, calls = self.prove(health=7, active="failed")
        self.assertIn("RC1", out)
        self.assertIn("died during startup", out)
        out, _ = self.prove(health=7, restarts_after=1)
        self.assertIn("RC1", out)
        self.assertIn("died during startup", out, "a relaunch, not the 20 minutes running out")

    def test_twenty_minutes_of_silence_is_a_failure(self):
        out, calls = self.prove(health=7)
        self.assertIn("RC1", out)
        self.assertIn("did not answer within 20 min", out)
        self.assertEqual(calls[-1], "sudo systemctl stop qwen38-flash.service")


if __name__ == "__main__":
    unittest.main()
