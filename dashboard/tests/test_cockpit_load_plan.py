#!/usr/bin/env python3
"""GET /api/load-plan: what the Load sheet asks before its first click. Library's own word on the target's checkpoint, and
the room on the disk its lane's cache keeps it on (the cache its unit names, and the repository's own disk when it is on
another): the sheet promised a time with the download left out, and said nothing of a disk too full (2026-11-30).
"""
import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

DASH = Path(__file__).resolve().parents[1]
REPO = DASH.parent
CLOSED = "http://127.0.0.1:1"
ENV_BEFORE = {}


def setUpModule():
    ENV_BEFORE.update(os.environ)


def tearDownModule():
    for name in set(os.environ) - set(ENV_BEFORE):
        del os.environ[name]
    os.environ.update(ENV_BEFORE)


class ThePlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Path(tempfile.mkdtemp(prefix="cockpit-load-plan-"))
        os.environ.update(COCKPIT_DRY_RUN="1", COCKPIT_CONFIG_DIR=str(cls.box), COCKPIT_REPO_DIR=str(REPO), COCKPIT_SYSTEMD_DIR=str(cls.box),
                          COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0", COCKPIT_AUTOHEAL="0", COCKPIT_ENGINE=CLOSED, COCKPIT_PROXY=CLOSED,
                          COCKPIT_IMAGE=CLOSED, COCKPIT_IMAGE_H3=CLOSED, COCKPIT_VIDEO=CLOSED, COCKPIT_TRANSCRIBE=CLOSED)
        sys.path.insert(0, str(DASH))
        spec = importlib.util.spec_from_file_location("cockpit_load_plan_under_test", DASH / "cockpit.py")
        cls.ck = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ck)
        cls.hf = cls.box / "hf"
        (cls.hf / "hub" / "models--NVIDIA--x").mkdir(parents=True)
        (cls.box / "qwen38-kolibri.service").write_text(f"ExecStart=/usr/bin/docker run -v {cls.hf}:/root/.cache/huggingface x\n")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.box, ignore_errors=True)

    def plan(self, target, state="absent", repo="NVIDIA/x"):
        rows = {"targets": [{"target": target, "repo": repo, "rev": "0" * 40, "state": state, "installed": True}]}
        asked = []

        def mount_of(path):
            asked.append(str(path))
            return str(self.box)
        with mock.patch.object(self.ck, "registry_snapshot", lambda *a, **k: rows), mock.patch.object(self.ck.rg, "mount_of", mount_of):
            return self.ck.load_plan(target), asked

    def test_library_says_the_state_and_the_units_cache_the_disk(self):
        out, asked = self.plan("kolibri", "incomplete")
        st = os.statvfs(self.box)
        self.assertEqual((out["target"], out["state"], out["mount"]), ("kolibri", "incomplete", str(self.box)))
        self.assertAlmostEqual(out["free"], st.f_bavail * st.f_frsize, delta=2 ** 30)
        self.assertEqual(asked, [str(self.hf / "hub" / "models--NVIDIA--x")])           # the repository's own disk
        self.assertEqual(self.plan("kolibri", repo="NVIDIA/not-here")[1], [str(self.hf / "hub")])

    def test_a_target_the_scan_does_not_know_is_unknown_and_never_absent(self):
        with mock.patch.object(self.ck, "registry_snapshot", lambda *a, **k: {"targets": []}):
            self.assertEqual(self.ck.load_plan("kolibri")["state"], "unknown")

    def test_a_lane_is_taken_off_the_boot_by_its_exact_command(self):
        # the page's "Do not start at boot" (visual audit, 2026-11-30): a lane's unit only, the command its sudoers allow
        spec = self.ck.ACTIONS["boot_off"]
        self.assertEqual(spec["argv"]({"unit": "qwen38-inkling.service"}), ["sudo", "-n", "/usr/bin/systemctl", "disable", "qwen38-inkling.service"])
        for unit in ("qwen38-keepalive.service", "opencode-web.service", "ssh.service", ""):
            self.assertEqual(self.ck.start_action("boot_off", {"unit": unit})[0], 400, unit)
        self.assertEqual(self.ck.job_phrase("boot_off", {"unit": "qwen38-inkling.service"}), "no longer start qwen38-inkling with the box")


if __name__ == "__main__":
    unittest.main(verbosity=2)
