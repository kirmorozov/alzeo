#!/usr/bin/env python3
"""The cockpit follows the Qwen4 35B-A3B lane as an SGLang text lane, with its own facts where the 27B's would be wrong.

Its engine is SGLang on the image its cookbook gives Qwen4, on the text port behind the proxy: the SGLang belts are its own
(the canary, the pool guard, the autoheal), its target is read from its unit's --model-path as the 27B's is, its
checkpoint (Qwen's tokenizer inside) and its DFlash2 draft are what it needs to start, the 27B's pinned pool is not its, and past
its native window its pool decides its clients' answer at the fit. The module is imported with its environment pointed at
a throwaway box.
"""
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
DASH = HERE.parents[1]
REPO = HERE.parents[2]
U = "qwen38-qwen4-35b.service"
INSTALLER = (REPO / "install-qwen4-35b.sh").read_text()
PIN = {k: re.search(rf'^{k}="([^"]+)"', INSTALLER, re.M).group(1) for k in ("QWEN4_35B_IMAGE", "QWEN4_35B_REPO", "QWEN4_35B_REV",
                                                                                     "QWEN4_35B_DRAFT_REPO", "QWEN4_35B_DRAFT_REV")}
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
        cls.box = Path(tempfile.mkdtemp(prefix="cockpit-qwen4-35b-"))
        os.environ.update(COCKPIT_DRY_RUN="1", COCKPIT_CONFIG_DIR=str(cls.box), COCKPIT_REPO_DIR=str(REPO),
                          COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0", COCKPIT_AUTOHEAL="0",
                          COCKPIT_ENGINE="http://127.0.0.1:1", COCKPIT_PROXY="http://127.0.0.1:1")
        (cls.box / "api-key").write_text("test-key\n")
        sys.path.insert(0, str(DASH))
        spec = importlib.util.spec_from_file_location("cockpit_qwen4_35b_under_test", DASH / "cockpit.py")
        cls.ck = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ck)
        # its unit as its installer renders it (--stage), in this box's own cache
        cls.hf = cls.box / "hf"
        cls.unit = cls.box / U
        home = cls.box / "home"
        (home / ".config" / "qwen38").mkdir(parents=True)
        r = subprocess.run(["bash", str(REPO / "install-qwen4-35b.sh"), "--stage", str(cls.unit)], capture_output=True,
                           text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(home), "HF_CACHE": str(cls.hf),
                                           "LANES_UNIT_DIR": str(cls.box / "units"), "QWEN38_MEMORY_CLASS": "128"},
                           timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        cls.ck.QWEN4_35B_UNIT_PATH = cls.unit
        cls.ck.UNIT_PATHS[U] = cls.unit
        cls.real_run = cls.ck.run

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.box, ignore_errors=True)

    def setUp(self):
        self.ck.run = self.real_run
        self.ck.UNIT_TARGET_CACHE.clear()

    def whole(self):
        """Its checkpoint as its repository holds it: an index and its shards, the MTP head among them (the index names
        its tensors), and Qwen's tokenizer beside them; and its DFlash2 draft (one weights file) in the same cache."""
        m = self.hf / "hub" / f"models--{PIN['QWEN4_35B_REPO'].replace('/', '--')}" / "snapshots" / PIN["QWEN4_35B_REV"]
        m.mkdir(parents=True, exist_ok=True)
        (m / "config.json").write_text("{}")
        (m / "model.safetensors.index.json").write_text('{"weight_map": {"a": "model-00001-of-00002.safetensors", '
                                                       '"mtp.fc_hidden.weight": "model-00002-of-00002.safetensors"}}')
        for f in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "tokenization_qwen4.py"):
            (m / f).write_bytes(b"x")
        d = self.hf / "hub" / f"models--{PIN['QWEN4_35B_DRAFT_REPO'].replace('/', '--')}" / "snapshots" / PIN["QWEN4_35B_DRAFT_REV"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"x")
        return m, d

    def image_here(self, here=True):
        img = PIN["QWEN4_35B_IMAGE"]
        self.ck.run = lambda argv, **kw: ("sha256:abc\n" if here and argv[:3] == ["docker", "image", "inspect"]
                                          and argv[-1] == img else "")


class ItsUnit(Base):
    def test_its_target_is_read_from_its_model_path_as_the_27bs(self):
        self.assertEqual(self.ck.unit_target(U), {"model": PIN["QWEN4_35B_REPO"], "target": "qwen4-35b"})

    def test_it_is_an_sglang_text_lane_with_every_belt(self):
        lc = self.ck.lc
        self.assertIn(U, lc.ENGINE_UNITS)
        self.assertIn(U, lc.TEXT_UNITS, "the canary, the pool guard and the autoheal are SGLang's, and its")
        self.assertEqual(lc.LANE_PROVIDER[U], "qwen4-35b")
        self.assertEqual(self.ck.UNIT2CONT[U], "qwen38-qwen4-35b")
        self.assertIn("qwen38-qwen4-35b", self.ck.SGL_CONTAINERS, "its scheduler lines are SGLang's")
        self.assertIn("qwen38-qwen4-35b", self.ck.SGL_TEXT_CONTAINERS, "its readouts are the serving lane's")
        self.assertNotIn(U, self.ck.OTHER_TEXT_UNITS)
        self.assertEqual(self.ck.TEXT_BOOT_DEFAULT_S[U], 580.0)
        self.assertTrue(lc.blocked_reasons("unit", {"unit": U, "verb": "start"}, {"qwen38-sglang.service": "ready"}))
        self.assertTrue(lc.blocked_reasons("unit", {"unit": "qwen38-sglang.service", "verb": "start"}, {U: "ready"}))

    def test_it_is_a_switch_target_a_unit_the_page_may_drive_and_a_lane_it_prepares(self):
        self.assertIn("qwen4-35b", self.ck.ACTIONS["switch"]["params"]["target"])
        self.assertIn(U, self.ck.SERVING_UNITS)
        self.assertIn(U, self.ck.JOURNAL_UNITS)
        self.assertEqual(self.ck.target_lane("qwen4-35b"), "qwen4-35b")
        self.assertEqual(self.ck.target_unit("qwen4-35b"), self.ck.QWEN4_35B_UNIT_PATH)
        self.assertEqual(self.ck.ACTIONS["prepare"]["argv"]({"target": "qwen4-35b"})[-1], "qwen4-35b")
        self.assertEqual(self.ck.TARGET_PIN["qwen4-35b"], "QWEN4_35B_REV")
        # its DFlash2 draft, which its Download fetches with its checkpoint, as the Liquid AI LFM2.5 lane's DSpark draft
        self.assertEqual(self.ck.TARGET_DRAFT_PIN["qwen4-35b"], "QWEN4_35B_DRAFT_REV")
        self.assertEqual(self.ck.rg.PIN_MODELS["QWEN4_35B_DRAFT_REV"], PIN["QWEN4_35B_DRAFT_REPO"])
        self.assertEqual(self.ck.rg.PIN_MODELS["QWEN4_35B_REV"], PIN["QWEN4_35B_REPO"])
        self.assertIn("install-qwen4-35b.sh", self.ck.rg.PIN_FILES)
        self.assertEqual(self.ck.COMPILE_CACHES["qwen4-35b-cache"], U)

    def test_its_engine_is_sglang_on_its_pinned_image(self):
        e = self.ck.en.ENGINES[U]
        self.assertEqual(e["pin"], PIN["QWEN4_35B_IMAGE"])
        self.assertEqual(e["engine"], "SGLang")


class ItStartsOnlyWhole(Base):
    def setUp(self):
        super().setUp()
        self.image_here()

    def test_it_is_prepared_once_the_image_its_unit_names_is_here(self):
        self.assertTrue(self.ck.lane_prepared("qwen4-35b"))
        self.image_here(False)
        self.assertFalse(self.ck.lane_prepared("qwen4-35b"))

    def test_whole_it_can_start_and_a_missing_shard_or_draft_holds_it_back(self):
        """The unit starts offline (HF_HUB_OFFLINE=1): a shard or its draft not there crash-loops it."""
        self.whole()
        self.assertTrue(self.ck.lane_startable("qwen4-35b"))
        for what in ("the shard the index names the MTP head in", "the draft"):
            with self.subTest(what):
                m, d = self.whole()
                (m / "model-00002-of-00002.safetensors" if what.startswith("the shard") else d / "model.safetensors").unlink()
                try:
                    self.assertFalse(self.ck.lane_startable("qwen4-35b"))
                finally:
                    self.whole()


class TheTwentySevenBsFactsAreNotItsOwn(Base):
    def test_the_27bs_pinned_pool_is_not_its(self):
        u27 = self.box / "qwen38-sglang.service"
        u27.write_text("ExecStart=/bin/bash -c 'exec docker run x python3 -m sglang.launch_server --model-path m "
                       "--max-total-tokens 123456 --port 30000'\n")
        saved = dict(self.ck.INSTALLED_INVOCATION)
        self.ck.INSTALLED_INVOCATION["27b"] = u27
        try:
            self.assertEqual(self.ck.pinned_pool("qwen38-sglang.service"), 123456, "the 27B's own, read as before")
            self.assertIsNone(self.ck.pinned_pool(U))
        finally:
            self.ck.INSTALLED_INVOCATION.clear()
            self.ck.INSTALLED_INVOCATION.update(saved)

    def lane_serving(self, state="ready"):
        with self.ck.LIFE_LOCK:
            saved = dict(self.ck.LIFE.get("states") or {})
            self.ck.LIFE["states"] = {U: state}
        self.addCleanup(lambda: self.ck.LIFE.__setitem__("states", saved))

    def test_with_no_engine_info_its_name_is_its_own_not_the_27bs(self):
        self.lane_serving()
        with self.ck.STATE_LOCK:
            saved = self.ck.STATE.pop("engine_info", None)
        try:
            self.assertEqual(self.ck.served_model_name(), "qwen4-35b-a3b")
        finally:
            if saved is not None:
                with self.ck.STATE_LOCK:
                    self.ck.STATE["engine_info"] = saved



class ItsWindowWhenServerInfoLeavesItEmpty(Base):
    """After v1.62.0 the reference box's cockpit said "One prompt, at most: about 262K tokens" for the Qwen4 lane, whose
    engine takes 1,048,576 (2026-12-04): SGLang leaves context_length empty in /server_info when the unit sets no
    --context-length and the model's config gives the window, and the page kept its default, 262,144. The window is
    read in the engine's /v1/models then, and only then."""

    def collect(self, info, models):
        asked = []

        def http_json(url, timeout=4.0):
            asked.append(url.split("/", 3)[-1])
            if isinstance(models, Exception):
                raise models
            return models
        names = ("kolibri_serving", "nemotron_serving", "llamacpp_serving", "engine_server_info", "http_json",
                 "proxy_prompt_ceiling")
        saved = {k: getattr(self.ck, k) for k in names}
        self.ck.kolibri_serving = self.ck.nemotron_serving = self.ck.llamacpp_serving = lambda *a, **k: False
        self.ck.engine_server_info = lambda timeout: dict(info)
        self.ck.http_json = http_json
        self.ck.proxy_prompt_ceiling = lambda served, window=0: 0
        try:
            return self.ck.collect_engine_info(), asked
        finally:
            for k, v in saved.items():
                setattr(self.ck, k, v)

    QWEN4 = {"model_path": PIN["QWEN4_35B_REPO"], "served_model_name": "qwen4-35b-a3b", "context_length": None,
             "max_total_num_tokens": 1283264}

    def test_its_window_is_read_in_its_models_route(self):
        out, asked = self.collect(self.QWEN4, {"data": [{"id": "qwen4-35b-a3b", "max_model_len": 1048576}]})
        self.assertEqual(out["info"]["context_length"], 1048576)
        self.assertEqual(asked, ["v1/models"])

    def test_a_window_server_info_gives_is_kept_and_nothing_more_is_asked(self):
        out, asked = self.collect(dict(self.QWEN4, served_model_name="qwen3.8-27b", context_length=262144),
                                  {"data": [{"max_model_len": 999}]})
        self.assertEqual(out["info"]["context_length"], 262144)
        self.assertEqual(asked, [])

    def test_a_models_route_that_fails_leaves_it_unknown_and_the_panel_up(self):
        out, asked = self.collect(self.QWEN4, OSError("refused"))
        self.assertIsNone(out["info"]["context_length"])
        self.assertEqual(out["info"]["max_total_num_tokens"], 1283264)


class ItsAgentLimitsAfterABoot(Base):
    """Past its native window its pool decides its clients' answer at the fit, as Qwen's card asks room for a long answer:
    the cockpit's automatic fit and the Settings button land on one pair, from the tool's own rule (cap_for gives no
    ceiling for it)."""

    def test_a_smaller_pool_is_fitted_by_the_tools_own_rule(self):
        os.environ["OC_QWEN4_35B_UNIT"] = str(self.unit)        # its pair is read from its installed unit, as on a box
        self.ck._OC_FIT.clear()
        try:
            fit = {"pool": 900_000, "context": 823_000, "output": 200_000, "worst": 1_023_000, "ok": False,
                   "served": "qwen4-35b-a3b", "window": 1_048_576}
            pair = self.ck.autofit_pair(fit, 0)
            self.assertIsInstance(pair, tuple, pair)
            mod = self.ck._oc_fit()
            self.assertIsNone(mod.cap_for("qwen4-35b-a3b", 1_048_576))
            self.assertEqual(mod.fit(900_000, 0, 1_048_576, None), pair)
            self.assertLessEqual(pair[0] + pair[1], 900_000)
        finally:
            del os.environ["OC_QWEN4_35B_UNIT"]
            self.ck._OC_FIT.clear()


class ItsLoadPlan(unittest.TestCase):
    def test_the_plan_of_a_load_says_it_fetches_its_draft_too(self):
        """The plan the page shows before a Load said the lane fetches what its checkpoint lacks, where a Load fetches its
        DFlash2 draft too (code review of v1.62.0), as the LFM2.5 lane's plan says of its own."""
        js = (HERE.parents[1] / "static" / "js" / "base.js").read_text()
        line = next(ln for ln in js.splitlines() if "TARGET_UNIT(p.target) === QWEN4_35B_UNIT ?" in ln)
        self.assertIn("fetches what its checkpoint and its draft lack, puts in its unit for them", line)


if __name__ == "__main__":
    unittest.main()
