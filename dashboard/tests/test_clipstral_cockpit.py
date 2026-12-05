#!/usr/bin/env python3
"""The cockpit and the Mistral Multimodal Embed 1B lane (v1.60): the second lane beside every lane, read and driven by the
very code that reads and drives the embeddings lane (cockpit.py BESIDE_LANES, base.js BESIDE_UNITS), each on its own unit,
its own port and its own files. The unit is the one its installer renders (--stage, no sudo)."""
import http.server
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
DASH, REPO = HERE.parents[1], HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import pagejs  # noqa: E402
from test_embed_cockpit import HELPERS  # noqa: E402

U, EMBED = "qwen38-clipstral.service", "qwen38-embed.service"
INSTALLER = (REPO / "install-clipstral.sh").read_text()
IMAGE, MODEL, REV = (re.search(rf'^CLIPSTRAL_{k}="([^"]+)"', INSTALLER, re.M).group(1) for k in ("IMAGE", "MODEL", "REV"))
SUDOERS = (DASH / "sudoers-cockpit.template").read_text()
ENV_BEFORE = {}


def setUpModule():
    ENV_BEFORE.update(os.environ)


def tearDownModule():
    for name in set(os.environ) - set(ENV_BEFORE):
        del os.environ[name]
    os.environ.update(ENV_BEFORE)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Path(tempfile.mkdtemp(prefix="cockpit-clipstral-"))
        cls.addClassCleanup(shutil.rmtree, cls.box, True)
        cls.systemd, cls.hf = cls.box / "systemd", cls.box / "hf"
        cls.systemd.mkdir()
        os.environ.update(COCKPIT_DRY_RUN="1", COCKPIT_SYSTEMD_DIR=str(cls.systemd), COCKPIT_CONFIG_DIR=str(cls.box),
                          COCKPIT_REPO_DIR=str(REPO), COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0", COCKPIT_AUTOHEAL="0",
                          COCKPIT_ENGINE="http://127.0.0.1:1", COCKPIT_PROXY="http://127.0.0.1:1")
        (cls.box / "api-key").write_text("test-key\n")
        sys.path.insert(0, str(DASH))
        spec = importlib.util.spec_from_file_location("cockpit_clipstral_under_test", DASH / "cockpit.py")
        cls.ck = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ck)
        staged = cls.box / "staged-unit"
        subprocess.run(["bash", str(REPO / "install-clipstral.sh"), "--stage", str(staged)], check=True, capture_output=True,
                       text=True, env=dict(os.environ, HF_CACHE=str(cls.hf)))
        cls.unit, cls.unit_text, cls.real_run = cls.systemd / U, staged.read_text(), cls.ck.run

    def setUp(self):
        self.ck.run = self.real_run
        self.ck.UNIT_TARGET_CACHE.clear()
        self.unit.write_text(self.unit_text)
        self.addCleanup(self.unit.unlink, missing_ok=True)

    def show(self, active, sub="running"):
        return lambda argv, **kw: (f"ActiveState={active}\nSubState={sub}\n" if argv[:3] == ["systemctl", "show", U] else "")


class ItsFacts(Base):
    def test_its_card_names_the_repository_its_unit_serves(self):
        self.assertEqual(self.ck.unit_target(U), {"model": MODEL, "target": "clipstral"})
        self.unit.unlink()
        self.ck.UNIT_TARGET_CACHE.clear()
        self.assertEqual(self.ck.unit_target(U), {"model": None, "target": None})

    def test_it_is_a_prepare_target_a_unit_the_page_may_drive_and_a_container_it_lists(self):
        ck = self.ck
        # every lane beside the one that serves, by the target its Load names: the OvisOCR3 lane joined them in v1.62
        self.assertEqual(ck.BESIDE_LANES, {"embeddings": EMBED, "clipstral": U, "ocr": "qwen38-ocr.service"})
        self.assertEqual(ck.target_lane("clipstral"), "clipstral")
        self.assertIn("clipstral", ck.ACTIONS["prepare"]["params"]["target"])
        self.assertNotIn("clipstral", ck.ACTIONS["switch"]["params"]["target"], "no switch ever drives it")
        self.assertEqual(ck.ACTIONS["prepare"]["argv"]({"target": "clipstral"})[-1], "clipstral")
        self.assertIn(U, ck.ACTIONS["apply_pending"]["params"]["unit"])
        self.assertIn(U, ck.SERVING_UNITS)
        self.assertIn(U, ck.JOURNAL_UNITS)
        self.assertIn("qwen38-clipstral", ck.CONTAINERS)
        self.assertEqual(ck.UNIT2CONT[U], "qwen38-clipstral")
        self.assertEqual(ck.CLIPSTRAL_UNIT_PATH, self.unit)
        self.assertIn("journal-clipstral.txt", (DASH / "cockpit.py").read_text(), "its journal is in the bundle")
        for verb in ("start", "stop", "restart", "enable", "disable"):
            self.assertIn(f"/usr/bin/systemctl {verb} {U}", SUDOERS, verb)
        self.assertIn(f"/usr/bin/install -m 644 __HOME__/.config/qwen38/{U}.switch-stage /etc/systemd/system/{U}", SUDOERS)
        self.assertEqual(ck.ENABLE_UNITS, {EMBED, U, "qwen38-ocr.service"})   # the lanes a Load enables at boot, OCR since v1.62

    def test_no_engine_of_the_gpu_takes_it_for_one_of_its_turn(self):
        ck = self.ck
        self.assertNotIn(U, ck.lc.ENGINE_UNITS)
        self.assertFalse(ck.lc.blocked_reasons("unit", {"unit": U, "verb": "start"}, {"qwen38-sglang.service": "ready"}))
        self.assertFalse(ck.lc.blocked_reasons("unit", {"unit": "qwen38-sglang.service", "verb": "start"}, {U: "ready"}))

    def test_each_lane_beside_is_asked_on_its_own_port(self):
        (self.systemd / EMBED).write_text("ExecStart=/usr/bin/docker run x --port 31028\n")
        self.addCleanup((self.systemd / EMBED).unlink)
        self.assertEqual((self.ck.embed_port(EMBED), self.ck.embed_port(U)), (31028, 30030))
        self.unit.unlink()
        self.assertEqual(self.ck.embed_port(U), 30030, "the installer's own, where the unit is not there")


class ItsState(Base):
    def test_no_unit_no_card(self):
        self.unit.unlink()
        self.ck.run = self.show("active")
        d = self.ck.collect_lifecycle()
        self.assertNotIn(U, d.get("data", d)["engines"])

    def test_ready_once_its_server_answers_and_failed_when_systemd_says_so(self):
        class Health(http.server.BaseHTTPRequestHandler):
            ok = False

            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200 if self.path == "/health" and Health.ok else 503)
                self.send_header("Content-Length", "0")
                self.end_headers()
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.unit.write_text(self.unit_text.replace("--port 30030", f"--port {srv.server_port}"))
        for active, sub, answers, state in (("active", "running", True, "ready"), ("active", "running", False, "starting"),
                                            ("failed", "failed", False, "failed"), ("inactive", "dead", False, "stopped")):
            with self.subTest(active=active, answers=answers):
                Health.ok = answers
                self.ck.run = self.show(active, sub)
                d = self.ck.collect_lifecycle()
                e = d.get("data", d)["engines"]
                self.assertEqual((e[U]["state"], e[U]["kind"], e[U]["target"]), (state, "embed", "clipstral"))
                self.assertNotIn(EMBED, e, "the other lane beside is not installed here")


class ItsPreparation(Base):
    def test_prepared_once_the_image_is_here_and_every_file_of_its_preflight(self):
        files = self.ck.embed_unit_files(self.unit_text)
        self.assertEqual([f.name for f in files], ["model.safetensors", "tokenizer.json"])
        here = lambda argv, **kw: "sha256:abc\n" if argv[:3] == ["docker", "image", "inspect"] and argv[-1] == IMAGE else ""  # noqa: E731
        shutil.rmtree(self.hf, True)
        for f in files:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"x")
        self.ck.run = here
        self.assertTrue(self.ck.lane_prepared("clipstral"))
        self.assertIn("clipstral", self.ck.collect_lanes_ready())
        self.ck.run = lambda argv, **kw: ""
        self.assertFalse(self.ck.lane_prepared("clipstral"), "its image is not here")
        self.ck.run = here
        for f in files:
            f.unlink()
            self.assertFalse(self.ck.lane_prepared("clipstral"), f.name)
            f.write_bytes(b"x")


class ItsLoad(unittest.TestCase):
    def journey(self, ready, state="stopped", pending="undefined", enabled="disabled"):
        return pagejs.run(self, HELPERS + r"""
        const a = {ready: %s, state: '%s', pending: %s, enabled: '%s'};
        const units = JSON.parse(JSON.stringify(UNITS.units));
        units['qwen38-clipstral.service'] = {active: a.state === 'ready' ? 'active' : 'inactive', enabled: a.enabled};
        feed({config: CONFIG, units: {units}, lanes_ready: {embeddings: true, clipstral: a.ready},
              lifecycle: life({'qwen38-sglang.service': eng('ready'),
                               'qwen38-clipstral.service': eng(a.state, {target: 'clipstral', kind: 'embed'})}),
              pending: a.pending ? {'qwen38-clipstral.service': a.pending} : {}});
        const serving = servingEngine()[0], boot = bootUnit();
        askJourney('clipstral');
        report({serving, boot, steps: [...$('sh-journey').children].map(li => li.textContent), warns: $('sh-warns').hidden ? '' : txt('sh-warns')});
        """ % (str(ready).lower(), state, pending, enabled))

    def test_its_first_load_downloads_enables_and_starts_and_stops_nothing(self):
        r = self.journey(False)
        self.assertEqual((r["serving"], r["boot"], r["warns"]), ("qwen38-sglang.service", "qwen38-sglang.service", ""))
        self.assertEqual(len(r["steps"]), 3, r["steps"])
        self.assertIn("Download Mistral Multimodal Embed 1B", r["steps"][0])
        self.assertIn("prepare-lane.sh clipstral", r["steps"][0])
        self.assertIn(f"systemctl enable {U}", r["steps"][1])
        self.assertIn(f"systemctl start {U}", r["steps"][2])
        for step in r["steps"]:
            self.assertNotIn("Stop", step)
            self.assertNotIn("switch-model", step)

    def test_prepared_and_at_boot_it_starts_and_an_update_that_waited_goes_in_place_first(self):
        self.assertEqual([("start " + U) in s for s in self.journey(True, enabled="enabled")["steps"]], [True])
        steps = self.journey(True, state="ready", pending="['image x']", enabled="enabled")["steps"]
        self.assertEqual(len(steps), 3, steps)
        self.assertIn(f"restart {U}", steps[-1])
        self.assertEqual(self.journey(True, state="ready", enabled="enabled")["steps"], [], "up to date: nothing to load")


if __name__ == "__main__":
    unittest.main(verbosity=2)
