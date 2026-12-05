#!/usr/bin/env python3
"""An update that waits for its Load (decisions 1404 and 1408 to 1410 of Hasan, 2026-11-16 and 17): the cockpit reads
the lane units waiting in $CONFIG_DIR/pending (what each lacks beside it), calls such a lane not prepared so that its
Load prepares it first, and apply_pending puts the waiting unit in place once the box has all it reads (lanes.sh's
unit_needs, asked again), through the fixed staging path its exact sudoers line allows. The cockpit runs live here,
on a config folder of the test's own, its sudo and unit_needs stubbed."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
DASH = HERE.parents[1]
REPO = HERE.parents[2]
sys.path.insert(0, str(DASH))
ENV_BEFORE = dict(os.environ)
UNIT = "qwen38-sglang.service"


def tearDownModule():
    os.environ.clear()
    os.environ.update(ENV_BEFORE)


class Ran(str):
    ok = True


class RanFail(str):
    ok = False


class ApplyPending(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="cockpit-apply-pending-"))
        (cls.tmp / "config").mkdir()
        (cls.tmp / "config" / "api-key").write_text("k\n")
        closed = "http://127.0.0.1:1"
        os.environ.update(HOME=str(cls.tmp), COCKPIT_DRY_RUN="0", COCKPIT_CONFIG_DIR=str(cls.tmp / "config"),
                          COCKPIT_REPO_DIR=str(REPO), COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0",
                          COCKPIT_AUTOHEAL="0", COCKPIT_ENGINE=closed, COCKPIT_PROXY=closed, COCKPIT_IMAGE=closed,
                          COCKPIT_IMAGE_H3=closed, COCKPIT_VIDEO=closed, COCKPIT_TRANSCRIBE=closed, COCKPIT_UNIT_DIR=str(cls.tmp / "units"))
        spec = importlib.util.spec_from_file_location("cockpit_apply_pending_under_test", DASH / "cockpit.py")
        cls.cp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cp)
        # every unit the module reads or writes is the test's own: never the box's (a test wrote a real checkpoint
        # away on 2026-10-22; this one reached /etc/systemd/system before this line, refused for want of root)
        units = cls.tmp / "units"
        units.mkdir()
        for name, value in list(vars(cls.cp).items()):
            if name.endswith("_UNIT_PATH") and isinstance(value, Path):
                setattr(cls.cp, name, units / value.name)
        cls.cp.UNIT_PATHS = {k: units / k for k in cls.cp.UNIT_PATHS}
        cls.cp.UNIT_DIR = units

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.pdir = self.cp.PENDING_DIR
        shutil.rmtree(self.pdir, ignore_errors=True)
        self.pdir.mkdir(parents=True)
        (self.pdir / UNIT).write_text("[Service]\nExecStart=new\n")
        (self.pdir / (UNIT + ".needs")).write_text("image lmsysorg/sglang@sha256:" + "b" * 64 + "\n")
        # the unit in place the waiting one was rendered against (its sha256 in <unit>.base, lanes.sh)
        self.in_place = self.cp.UNIT_DIR / UNIT
        self.in_place.write_text("[Service]\nExecStart=old\n")
        import hashlib
        (self.pdir / (UNIT + ".base")).write_text(hashlib.sha256(self.in_place.read_bytes()).hexdigest() + "\n")
        self.lacks, self.calls = "", []
        real_sp = subprocess.run

        def fake_sp(argv, **kw):
            if argv[:2] == ["bash", "-c"] and "unit_needs" in argv[2]:
                return subprocess.CompletedProcess(argv, 0, self.lacks, "")
            return real_sp(argv, **kw)
        self.cp.subprocess.run = fake_sp
        self.addCleanup(setattr, self.cp.subprocess, "run", real_sp)

        def fake_run(argv, timeout=5.0, merge_err=False, errors="strict"):
            if argv[0] == "sudo":
                self.calls.append(argv)
            return Ran("")
        self.cp.run = fake_run

    def act(self, unit=UNIT):
        code, body = self.cp.start_action("apply_pending", {"unit": unit})
        self.assertEqual(code, 202, body)
        job = self.cp.JOBS[body["job"]]
        for _ in range(200):
            if job.status != "running":
                break
            time.sleep(0.05)
        return job

    def test_what_waits_is_read_with_what_it_lacks(self):
        self.assertEqual(self.cp.pending_units(), {UNIT: ["image lmsysorg/sglang@sha256:" + "b" * 64]})

    def test_the_waits_target_is_read_from_the_pending_unit(self):
        # the Load toward another target than the wait's neither prepares nor poses it (third review of
        # v1.52.0, 2026-11-19, GLM 5.3): the page reads which target each waiting unit serves
        (self.pdir / UNIT).write_text("[Service]\nExecStart=x --model-path RadixArk/Qwen3.8-27B-NVFP4 --revision "
                                      + "1" * 40 + "\n")
        self.assertEqual(self.cp.collect_pending_targets(), {UNIT: "stock"})
        (self.pdir / UNIT).write_text("[Service]\nExecStart=x --model-path Qwen/Qwen3.8-27B-FP8 --revision "
                                      + "2" * 40 + "\n")
        self.assertEqual(self.cp.collect_pending_targets(), {UNIT: "fp8"})
        (self.pdir / UNIT).write_text("[Service]\nExecStart=x --model-path some/other --revision " + "3" * 40 + "\n")
        self.assertEqual(self.cp.collect_pending_targets(), {UNIT: None})

    def test_the_flash_waits_target_is_read_from_its_pending_launcher(self):
        flash = "qwen38-flash.service"
        (self.pdir / flash).write_text("[Service]\nExecStart=launch\n")
        (self.pdir / "launch-flash.sh").write_text("#!/bin/bash\n--model-path nvidia/Qwen3.8-Flash-Next-NVFP4 --revision "
                                                   + "4" * 40 + "\n")
        self.assertEqual(self.cp.collect_pending_targets()[flash], "flash-nvda")

    def test_a_wait_whose_unit_in_place_changed_since_is_marked_stale_before_the_load(self):
        # said by pending_units, so the card says it and proposes no Load that would download then drop it
        # (review of v1.52.0, 2026-11-19)
        self.in_place.write_text("[Service]\nExecStart=switched to another target\n")
        self.assertEqual(self.cp.pending_units(),
                         {UNIT: ["stale: the unit in place changed since this update waited (a switch); "
                                 "it is dropped, ./install.sh writes it again"]})

    def test_the_flash_lanes_wait_is_marked_stale_off_its_launchers_base(self):
        flash = "qwen38-flash.service"
        (self.pdir / flash).write_text("[Service]\nExecStart=launch\n")
        (self.pdir / "launch-flash.sh").write_text("#!/bin/bash\nnew\n")
        (self.pdir / (flash + ".needs")).write_text("image x\n")
        launcher = self.cp.CONFIG_DIR / "launch-flash.sh"
        launcher.write_text("#!/bin/bash\nold\n")
        import hashlib
        (self.pdir / (flash + ".base")).write_text(hashlib.sha256(b"another launcher").hexdigest() + "\n")
        self.assertEqual(self.cp.pending_units()[flash],
                         ["stale: the unit in place changed since this update waited (a switch); "
                          "it is dropped, ./install.sh writes it again"])
        (self.pdir / (flash + ".base")).write_text(hashlib.sha256(launcher.read_bytes()).hexdigest() + "\n")
        self.assertEqual(self.cp.pending_units()[flash], ["image x"])

    def test_a_lane_whose_update_waits_stays_built(self):
        # it serves, or can start, the release it served: its Load prepares the update (the page's journey), and its
        # Start as installed, its runtime's line and Library's Download stay (code review of v1.52.0)
        src = (self.cp.REPO_DIR / "dashboard" / "cockpit.py").read_text()
        body = src[src.index("def lane_prepared(lane: str):"):src.index("# ---- An update that waits for its Load")]
        self.assertNotIn("PENDING_DIR", body)

    def test_a_waiting_unit_rendered_before_a_switch_is_dropped_not_put(self):
        self.in_place.write_text("[Service]\nExecStart=switched to another target\n")
        job = self.act()
        self.assertEqual(job.status, "failed", job.lines)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.cp.pending_units(), {})
        self.assertTrue(any("changed since the update" in ln for ln in job.lines), job.lines)

    def test_a_waiting_unit_whose_checkpoint_is_not_on_the_box_is_not_put_in_place(self):
        # apply_pending alone (an API call, steps clicked in another order) must not pose a unit whose
        # weights are not there: the lane would serve in memory and not start at its next boot
        # (review of v1.52.0, 2026-11-19)
        self.lacks = "checkpoint RadixArk/Qwen3.8-27B-NVFP4@" + "2" * 40 + "\n"
        job = self.act()
        self.assertEqual(job.status, "failed", job.lines)
        self.assertEqual(self.calls, [])
        self.assertTrue((self.pdir / UNIT).exists(), "the wait is kept, not cleared")
        self.assertTrue(any("still lacks" in ln and "checkpoint" in ln for ln in job.lines), job.lines)

    def test_a_unit_that_still_lacks_something_is_not_put_in_place(self):
        self.lacks = "image lmsysorg/sglang@sha256:" + "b" * 64 + "\n"
        job = self.act()
        self.assertEqual(job.status, "failed", job.lines)
        self.assertEqual(self.calls, [])
        self.assertTrue((self.pdir / UNIT).exists())
        self.assertTrue(any("still lacks" in ln for ln in job.lines), job.lines)

    def test_once_the_box_has_it_all_it_goes_in_place_by_the_exact_sudoers_line(self):
        job = self.act()
        self.assertEqual(job.status, "done", job.lines)
        stage = str(self.cp.CONFIG_DIR / f"{UNIT}.switch-stage")
        self.assertEqual(self.calls, [["sudo", "-n", "/usr/bin/install", "-m", "644", stage, f"/etc/systemd/system/{UNIT}"],
                                      ["sudo", "-n", "/usr/bin/systemctl", "daemon-reload"]])
        sudoers = (DASH / "sudoers-cockpit.template").read_text()
        self.assertIn(f"/usr/bin/install -m 644 __HOME__/.config/qwen38/{UNIT}.switch-stage /etc/systemd/system/{UNIT}",
                      sudoers)
        self.assertEqual(self.cp.pending_units(), {})
        self.assertFalse(Path(stage).exists())

    def test_the_embeddings_lanes_wait_goes_in_place_by_its_own_sudoers_line(self):
        # the embeddings lane has no switch to put its new unit in place (a lane beside every lane): its Load's
        # apply_pending does, as the 27B's, and the action refused it, 400 "invalid unit", the Load stopping
        # there (code review of v1.60.0). Its server reads its snapshot as it is: no checkpoint to patch
        import hashlib
        embed = "qwen38-embed.service"
        (self.pdir / embed).write_text("[Service]\nExecStart=new embed\n")
        (self.pdir / (embed + ".needs")).write_text("image lmsysorg/sglang@sha256:" + "c" * 64 + "\n")
        in_place = self.cp.UNIT_DIR / embed
        in_place.write_text("[Service]\nExecStart=old embed\n")
        self.addCleanup(in_place.unlink, missing_ok=True)
        (self.pdir / (embed + ".base")).write_text(hashlib.sha256(in_place.read_bytes()).hexdigest() + "\n")
        self.assertIn(embed, self.cp.pending_units())
        job = self.act(embed)
        self.assertEqual(job.status, "done", job.lines)
        stage = str(self.cp.CONFIG_DIR / f"{embed}.switch-stage")
        self.assertEqual(self.calls, [["sudo", "-n", "/usr/bin/install", "-m", "644", stage, f"/etc/systemd/system/{embed}"],
                                      ["sudo", "-n", "/usr/bin/systemctl", "daemon-reload"]])
        sudoers = (DASH / "sudoers-cockpit.template").read_text()
        self.assertIn(f"/usr/bin/install -m 644 __HOME__/.config/qwen38/{embed}.switch-stage /etc/systemd/system/{embed}",
                      sudoers)
        self.assertNotIn(embed, self.cp.pending_units())
        self.assertFalse(Path(stage).exists())

    def test_the_unit_in_place_is_kept_beside_the_pose(self):
        # <unit>.prev holds what served before the pose: a new unit that does not start leaves it to
        # put back by hand (fifth review of v1.52.0, 2026-11-19: nothing kept it)
        job = self.act()
        self.assertEqual(job.status, "done", job.lines)
        prev = self.cp.CONFIG_DIR / f"{UNIT}.prev"
        self.assertTrue(prev.is_file(), "the unit in place is copied before the install")
        self.assertEqual(prev.read_text(), "[Service]\nExecStart=old\n")

    def test_a_daemon_reload_that_fails_after_an_install_that_worked_leaves_no_wait(self):
        # the unit is in place, so the wait is cleared however the reload goes, and the failure says so:
        # a retry must not read the leftover wait as stale (a switch) and drop it with a false message
        # (fifth review of v1.52.0, 2026-11-19, GLM 5.3)
        def failing_run(argv, timeout=5.0, merge_err=False, errors="strict"):
            if argv[0] == "sudo":
                self.calls.append(argv)
                if "daemon-reload" in argv:
                    return RanFail("systemd busy")
            return Ran("")
        self.cp.run = failing_run
        job = self.act()
        self.assertEqual(job.status, "failed", job.lines)
        self.assertEqual([c[2] for c in self.calls], ["/usr/bin/install", "/usr/bin/systemctl"])
        self.assertTrue(any("the unit is in place, systemd did not reload it" in ln for ln in job.lines), job.lines)
        self.assertFalse(any("changed since" in ln or "stale" in ln for ln in job.lines),
                         "no switch message: the unit IS in place")
        self.assertEqual(self.cp.pending_units(), {}, "the wait is cleared: the unit is in place")
        stage = self.cp.CONFIG_DIR / f"{UNIT}.switch-stage"
        self.assertFalse(stage.exists(), "the stage is not left behind")
        # a retry says there is nothing to apply, not that the update was dropped as stale
        self.calls.clear()
        job = self.act()
        self.assertEqual(self.calls, [])
        self.assertTrue(any("no update waits" in ln for ln in job.lines), job.lines)

    def test_an_install_that_fails_keeps_the_wait_for_the_retry(self):
        def failing_run(argv, timeout=5.0, merge_err=False, errors="strict"):
            if argv[0] == "sudo":
                self.calls.append(argv)
                return RanFail("no")
            return Ran("")
        self.cp.run = failing_run
        job = self.act()
        self.assertEqual(job.status, "failed", job.lines)
        self.assertEqual(len(self.calls), 1, "the reload is not asked after a failed install")
        self.assertTrue(any("install failed" in ln for ln in job.lines), job.lines)
        self.assertTrue((self.pdir / UNIT).exists(), "nothing was put in place: the wait is kept")
        self.assertFalse((self.cp.CONFIG_DIR / f"{UNIT}.switch-stage").exists())

    def test_every_unit_that_can_wait_has_its_sudoers_line(self):
        sudoers = (DASH / "sudoers-cockpit.template").read_text()
        self.assertEqual(self.cp.PENDING_UNITS, ("qwen38-sglang.service", "qwen38-flash.service"))
        for unit in ("qwen38-sglang.service",):     # the flash lane's launcher is the user's file: no sudo (below)
            with self.subTest(unit=unit):
                self.assertIn(f"/usr/bin/install -m 644 __HOME__/.config/qwen38/{unit}.switch-stage /etc/systemd/system/{unit}",
                              sudoers)


    def test_the_flash_lanes_launcher_goes_in_place_with_no_sudo(self):
        flash = "qwen38-flash.service"
        (self.pdir / flash).write_text("[Service]\nExecStart=launch\n")
        (self.pdir / "launch-flash.sh").write_text("#!/bin/bash\nnew\n")
        (self.pdir / (flash + ".needs")).write_text("image x\n")
        launcher = self.cp.CONFIG_DIR / "launch-flash.sh"
        launcher.write_text("#!/bin/bash\nold\n")
        code, body = self.cp.start_action("apply_pending", {"unit": flash})
        self.assertEqual(code, 202, body)
        job = self.cp.JOBS[body["job"]]
        for _ in range(200):
            if job.status != "running":
                break
            time.sleep(0.05)
        self.assertEqual(job.status, "done", job.lines)
        self.assertEqual(launcher.read_text(), "#!/bin/bash\nnew\n")
        self.assertTrue(os.access(launcher, os.X_OK))
        self.assertEqual(self.calls, [], "no sudo for the user's own file")
        self.assertNotIn(flash, self.cp.pending_units())
        prev = self.cp.CONFIG_DIR / "launch-flash.sh.prev"
        self.assertEqual(prev.read_text(), "#!/bin/bash\nold\n", "the launcher in place is kept beside the pose")


    def test_a_flash_wait_whose_launcher_is_gone_refuses_and_clears_without_asking_unit_needs(self):
        # pending/qwen38-flash.service without pending/launch-flash.sh: what waits is the launcher, and src
        # is only a copy of the unit in place, so nothing can be posed, unit_needs must not run on that copy,
        # and the job must not report a success that posed nothing (fifth review of v1.52.0, 2026-11-19,
        # GLM 5.3)
        flash = "qwen38-flash.service"
        (self.pdir / flash).write_text("[Service]\nExecStart=launch\n")
        (self.pdir / (flash + ".needs")).write_text("image x\n")
        launcher = self.cp.CONFIG_DIR / "launch-flash.sh"
        launcher.write_text("#!/bin/bash\nold\n")
        import hashlib
        (self.pdir / (flash + ".base")).write_text(hashlib.sha256(launcher.read_bytes()).hexdigest() + "\n")
        needs_calls = []
        real_sp = subprocess.run

        def spy_sp(argv, **kw):
            if argv[:2] == ["bash", "-c"] and "unit_needs" in argv[2]:
                needs_calls.append(argv[2])
                return subprocess.CompletedProcess(argv, 0, "", "")
            return real_sp(argv, **kw)
        self.cp.subprocess.run = spy_sp
        code, body = self.cp.start_action("apply_pending", {"unit": flash})
        self.assertEqual(code, 202, body)
        job = self.cp.JOBS[body["job"]]
        for _ in range(200):
            if job.status != "running":
                break
            time.sleep(0.05)
        self.assertEqual(job.status, "failed", job.lines)
        self.assertTrue(any("the launch script that waited is gone: ./install.sh writes it again" in ln
                            for ln in job.lines), job.lines)
        self.assertEqual(needs_calls, [], "unit_needs ran on the copy of the unit in place")
        self.assertEqual(launcher.read_text(), "#!/bin/bash\nold\n", "nothing was posed")
        self.assertNotIn(flash, self.cp.pending_units(), "the incoherent wait is cleared")
        self.assertFalse((self.pdir / flash).exists())
        self.assertFalse((self.pdir / (flash + ".needs")).exists())

class TheApplyPendingPatchesTheWaitingCheckpointAfterThePose(unittest.TestCase):
    """Seventh pass of the v1.52.0 reviews (2026-11-19): apply_pending puts the waiting unit in place and
    THEN runs lanes.sh's patch_served_checkpoint on the checkpoint that unit serves (the config patched
    for the window that unit serves, the chat template regenerated from its own snapshot). Run in the
    prepare, the patch touched the config the unit previously in place still served when the wait serves
    the same snapshot with another window: a restart before the pose left a 1M lane that no longer
    loads. The cockpit runs live here, on a config folder and a cache of the test's own; only the
    unit_needs probe and sudo are stubbed, the patch scripts are the repo's own."""

    REV = "3" * 40
    IMG = "lmsysorg/sglang@sha256:" + "c" * 64
    REPO_MODEL = "RadixArk/Qwen3.8-27B-NVFP4"

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="cockpit-apply-patch-"))
        (cls.tmp / "config").mkdir()
        (cls.tmp / "config" / "api-key").write_text("k\n")
        closed = "http://127.0.0.1:1"
        os.environ.update(HOME=str(cls.tmp), COCKPIT_DRY_RUN="0", COCKPIT_CONFIG_DIR=str(cls.tmp / "config"),
                          COCKPIT_REPO_DIR=str(REPO), COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0",
                          COCKPIT_AUTOHEAL="0", COCKPIT_ENGINE=closed, COCKPIT_PROXY=closed, COCKPIT_IMAGE=closed,
                          COCKPIT_IMAGE_H3=closed, COCKPIT_UNIT_DIR=str(cls.tmp / "units"))
        spec = importlib.util.spec_from_file_location("cockpit_apply_patch_under_test", DASH / "cockpit.py")
        cls.cp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cp)
        units = cls.tmp / "units"
        units.mkdir()
        for name, value in list(vars(cls.cp).items()):
            if name.endswith("_UNIT_PATH") and isinstance(value, Path):
                setattr(cls.cp, name, units / value.name)
        cls.cp.UNIT_PATHS = {k: units / k for k in cls.cp.UNIT_PATHS}
        cls.cp.UNIT_DIR = units

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        cp = self.cp
        self.pdir = cp.PENDING_DIR
        shutil.rmtree(self.pdir, ignore_errors=True)
        self.pdir.mkdir(parents=True)
        # a fabricated cache holding the waiting revision's snapshot, as if the Load's prepare had
        # just fetched it; the waiting unit is a 1M one mounting that cache
        self.hf = self.tmp / "hf"
        shutil.rmtree(self.hf, ignore_errors=True)
        snap = self.hf / "hub" / ("models--" + self.REPO_MODEL.replace("/", "--")) / "snapshots" / self.REV
        snap.mkdir(parents=True)
        (snap / "config.json").write_text('{"text_config": {"max_position_embeddings": 262144, '
                                          '"rope_scaling": {"type": "linear"}}}\n')
        spec = importlib.util.spec_from_file_location("pt_anchors", REPO / "patch-template.py")
        pt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pt)
        (snap / "chat_template.jinja").write_text(
            "\n".join((pt.EFFORT_ANCHOR, pt.LEAN_ANCHOR, pt.MSG_ANCHOR, pt.SYSTEM_ANCHOR,
                       pt.TOOL_REF_ANCHOR, pt.TOOL_REF_RAISE)) + "\n")
        self.snap = snap
        (self.pdir / UNIT).write_text(
            "[Service]\nExecStart=/usr/bin/docker run --rm "
            f"-v {self.hf}:/root/.cache/huggingface {self.IMG} \\\n"
            f"  python3 -m sglang.launch_server --model-path {self.REPO_MODEL} --revision {self.REV} "
            "--context-length 1010000 --port 30000\n")
        (self.pdir / (UNIT + ".needs")).write_text("image " + self.IMG + "\n")
        self.in_place = cp.UNIT_DIR / UNIT
        self.in_place.write_text("[Service]\nExecStart=old\n")
        import hashlib
        (self.pdir / (UNIT + ".base")).write_text(hashlib.sha256(self.in_place.read_bytes()).hexdigest() + "\n")
        self.calls = []
        real_sp = subprocess.run

        def fake_sp(argv, **kw):
            if argv[:2] == ["bash", "-c"] and "unit_needs" in argv[2]:
                return subprocess.CompletedProcess(argv, 0, "", "")
            return real_sp(argv, **kw)
        cp.subprocess.run = fake_sp
        self.addCleanup(setattr, cp.subprocess, "run", real_sp)

        def fake_run(argv, timeout=5.0, merge_err=False, errors="strict"):
            if argv[0] == "sudo":
                self.calls.append(argv)
            return Ran("")
        cp.run = fake_run

    def act(self, unit=UNIT):
        code, body = self.cp.start_action("apply_pending", {"unit": unit})
        self.assertEqual(code, 202, body)
        job = self.cp.JOBS[body["job"]]
        for _ in range(200):
            if job.status != "running":
                break
            time.sleep(0.05)
        return job

    def test_the_posed_units_checkpoint_is_patched_once_the_unit_is_in_place(self):
        job = self.act()
        self.assertEqual(job.status, "done", job.lines)
        cfg = json.loads((self.snap / "config.json").read_text())
        self.assertEqual(cfg["text_config"]["max_position_embeddings"], 1010000,
                         "the 1M unit that was put in place got its YaRN patch, after the pose")
        self.assertEqual(cfg["text_config"].get("rope_parameters", {}).get("rope_type"), "yarn")
        tpl = self.cp.CONFIG_DIR / "chat-template-sglang.jinja"
        self.assertTrue(tpl.is_file(), job.lines)
        self.assertIn("'max', 'high'", tpl.read_text(), "the template regenerated from the waiting revision")
        self.assertEqual(self.cp.pending_units(), {})

    def test_a_wait_that_names_no_checkpoint_is_posed_without_a_patch(self):
        (self.pdir / UNIT).write_text("[Service]\nExecStart=new\n")
        job = self.act()
        self.assertEqual(job.status, "done", job.lines)

    def test_a_unit_apply_pending_does_not_take_gets_no_patch(self):
        # blind review of v1.53.1 (2026-11-19, GLM 5.3), latent defect (g): patch_waiting_checkpoint
        # treated every unit other than the 27B's as the flash lane. The apply_pending API takes only
        # PENDING_UNITS (its enum is closed), so a unit outside them is nothing to patch: the guard
        # returns before any bash runs, exactly as the "--model-path not read" case does.
        foreign = "qwen38-transcribe.service"
        src = self.pdir / foreign
        src.write_text("[Service]\nExecStart=docker run x --model-path R/Q --revision " + self.REV + "\n")
        calls = []
        real_sp = self.cp.subprocess.run

        def rec(argv, **kw):
            if argv[:2] == ["bash", "-c"]:
                calls.append(argv)
                return subprocess.CompletedProcess(argv, 0, "", "")
            return real_sp(argv, **kw)
        self.cp.subprocess.run = rec
        self.addCleanup(setattr, self.cp.subprocess, "run", real_sp)
        pr = self.cp.patch_waiting_checkpoint(foreign, src)
        self.assertEqual(pr.returncode, 0)
        self.assertEqual(calls, [], "a unit outside PENDING_UNITS runs no patch: no bash call at all")

    def fail_patch(self):
        real = self.cp.patch_waiting_checkpoint
        self.cp.patch_waiting_checkpoint = (
            lambda unit, src: subprocess.CompletedProcess([], 1, "", "boom: patch failed"))
        self.addCleanup(setattr, self.cp, "patch_waiting_checkpoint", real)
        return real

    def pose_for_real(self):
        def posing_run(argv, timeout=5.0, merge_err=False, errors="strict"):
            if argv[0] == "sudo":
                self.calls.append(argv)
                if len(argv) > 5 and argv[2] == "/usr/bin/install":
                    shutil.copyfile(argv[5], self.cp.UNIT_DIR / UNIT)
                return Ran("")
            return Ran("")
        self.cp.run = posing_run

    def test_a_patch_that_fails_at_the_pose_keeps_the_wait_and_still_reloads(self):
        # 27B branch (blind review of v1.53.1, 2026-11-19, GLM 5.3): before, a failed patch cleared the
        # wait, skipped the daemon-reload and said "the lane serves what it loaded": systemd kept the
        # old unit while the disk carried the new unpatched one, and nothing ever retried the patch.
        # Now the unit is posed, systemd reloads it whatever the patch does, the wait is KEPT with its
        # .base naming the unit in place now (the next Load retries, not drops as stale), and the message
        # names the .prev
        import hashlib
        real_patch = self.fail_patch()
        self.pose_for_real()
        old = self.in_place.read_text()
        job = self.act()
        self.assertEqual(job.status, "failed", job.lines)
        self.assertEqual([c[2] for c in self.calls], ["/usr/bin/install", "/usr/bin/systemctl"],
                         "the daemon-reload runs even when the patch fails")
        self.assertTrue((self.pdir / UNIT).exists(), "the wait is kept for the next Load")
        self.assertTrue((self.pdir / (UNIT + ".needs")).exists())
        base = self.pdir / (UNIT + ".base")
        self.assertEqual(base.read_text().strip(),
                         hashlib.sha256((self.cp.UNIT_DIR / UNIT).read_bytes()).hexdigest(),
                         "the kept wait's .base names the unit in place now")
        self.assertFalse(self.cp.pending_stale(UNIT), "the next Load does not read the kept wait as stale")
        self.assertTrue(any("could not be patched" in ln and f"{UNIT}.prev" in ln and "the wait is kept" in ln
                            for ln in job.lines), job.lines)
        prev = self.cp.CONFIG_DIR / f"{UNIT}.prev"
        self.assertEqual(prev.read_text(), old, "the unit that served is kept beside the pose")
        # the next Load retries the patch and applies the wait; the retry does not overwrite <unit>.prev
        # with the unit already in place
        self.cp.patch_waiting_checkpoint = real_patch
        job2 = self.act()
        self.assertEqual(job2.status, "done", job2.lines)
        self.assertEqual(prev.read_text(), old)
        self.assertEqual(self.cp.pending_units(), {})

    def test_a_flash_patch_that_fails_at_the_pose_keeps_the_wait(self):
        # flash branch, same review: the launcher is posed, but a failed patch keeps the waiting
        # launcher (and the wait) with its .base naming the launcher in place now, and says the .prev
        import hashlib
        flash = "qwen38-flash.service"
        new_launch = "#!/bin/bash\n--model-path r/flash --revision " + "4" * 40 + "\n"
        (self.pdir / flash).write_text("[Service]\nExecStart=launch\n")
        (self.pdir / "launch-flash.sh").write_text(new_launch)
        (self.pdir / (flash + ".needs")).write_text("image x\n")
        launcher = self.cp.CONFIG_DIR / "launch-flash.sh"
        launcher.write_text("#!/bin/bash\nold\n")
        (self.pdir / (flash + ".base")).write_text(hashlib.sha256(launcher.read_bytes()).hexdigest() + "\n")
        self.fail_patch()
        job = self.act(flash)
        self.assertEqual(job.status, "failed", job.lines)
        self.assertEqual(self.calls, [], "no sudo for the user's own launcher")
        self.assertEqual(launcher.read_text(), new_launch, "the new launcher is in place")
        self.assertTrue((self.pdir / "launch-flash.sh").exists(), "the waiting launcher is kept for the retry")
        self.assertTrue((self.pdir / flash).exists() and (self.pdir / (flash + ".needs")).exists())
        base = self.pdir / (flash + ".base")
        self.assertEqual(base.read_text().strip(), hashlib.sha256(launcher.read_bytes()).hexdigest(),
                         "the kept wait's .base names the launcher in place now")
        self.assertFalse(self.cp.pending_stale(flash))
        self.assertTrue(any("launch-flash.sh.prev" in ln and "the wait is kept" in ln for ln in job.lines), job.lines)
        prev = self.cp.CONFIG_DIR / "launch-flash.sh.prev"
        self.assertEqual(prev.read_text(), "#!/bin/bash\nold\n", "the launcher that served is kept beside the pose")


if __name__ == "__main__":
    unittest.main()
