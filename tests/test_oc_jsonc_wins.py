#!/usr/bin/env python3
"""A provider block in ~/.config/opencode/opencode.jsonc is the one opencode takes, so it is the one to keep right too.

opencode merges its global files, the .jsonc over the .json: run on a home of its own (2.3.2, 2026-11-30), a model's limit in
both is the .jsonc's. This repo wrote opencode.json alone: a block pasted in the .jsonc kept its old limits and its old
default, and the cockpit showed the other ones. The editors run here as install.sh and switch-model.sh run them."""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
KEEP = "// my own words\n"


def block(ctx, out, model=None, prov="qwen38", mid="qwen3.8-27b"):
    d = {"provider": {prov: {"models": {mid: {"name": "old", "limit": {"context": ctx, "output": out}}}}}}
    return json.dumps({**({"model": model} if model else {}), **d}, indent=2)


class Home:
    def __init__(self, oc_json=None, jsonc=None):
        self.home = pathlib.Path(tempfile.mkdtemp(prefix="oc-jsonc-"))
        self.dir = self.home / ".config" / "opencode"
        self.dir.mkdir(parents=True)
        self.json, self.jsonc = self.dir / "opencode.json", self.dir / "opencode.jsonc"
        for p, text in ((self.json, oc_json), (self.jsonc, jsonc)):
            if text is not None:
                p.write_text(text)

    def run(self, script, *args, **env):
        return subprocess.run([sys.executable, str(REPO / script), *map(str, args)], capture_output=True, text=True, timeout=60,
                              env={**os.environ, "HOME": str(self.home), **env})

    def limit(self, path):
        text = "\n".join(ln for ln in path.read_text().splitlines() if not ln.startswith("//"))
        lim = json.loads(text)["provider"]["qwen38"]["models"]["qwen3.8-27b"]["limit"]
        return lim["context"], lim["output"]


class TheFileThatWinsIsEditedToo(unittest.TestCase):
    def test_a_models_limits_land_in_both(self):
        h = Home(block(1, 1), KEEP + block(111000, 1111))
        r = h.run("oc-merge-limits.py", h.json, "qwen38", "qwen3.8-27b", 548000, 32000)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((h.limit(h.json), h.limit(h.jsonc)), ((548000, 32000), (548000, 32000)))
        self.assertTrue(h.jsonc.read_text().startswith(KEEP), "its comments stay")

    def test_a_block_in_the_jsonc_alone_is_edited(self):
        h = Home("{}", KEEP + block(111000, 1111))
        r = h.run("oc-merge-limits.py", h.json, "qwen38", "qwen3.8-27b", 548000, 32000)
        self.assertEqual((r.returncode, h.limit(h.jsonc)), (0, (548000, 32000)), r.stdout + r.stderr)
        self.assertEqual(h.json.read_text(), "{}")

    def test_a_jsonc_with_no_provider_of_this_box_is_left_alone(self):
        mine = KEEP + '{"provider": {"mine": {"models": {}}}, "model": "mine/x"}'
        h = Home(block(1, 1), mine)
        for args in (("qwen38", "qwen3.8-27b", 548000, 32000), ("--compaction", "9000")):
            r = h.run("oc-merge-limits.py", h.json, *args)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(h.run("oc-point-default.py", h.json, "27b", "stock", "262144").returncode, 0)
        self.assertEqual(h.jsonc.read_text(), mine)

    def test_another_configs_jsonc_is_not_looked_for(self):
        # the generated config ($CONFIG_DIR/opencode.json), which opencode reads by its path
        h = Home(None, None)
        other = h.home / "qwen38"
        other.mkdir()
        (other / "opencode.json").write_text(block(1, 1))
        (other / "opencode.jsonc").write_text(block(2, 2))
        self.assertEqual(h.run("oc-merge-limits.py", other / "opencode.json", "qwen38", "qwen3.8-27b", 548000, 32000).returncode, 0)
        self.assertEqual(h.limit(other / "opencode.jsonc"), (2, 2))

    def test_the_compaction_and_the_default_follow_in_both(self):
        h = Home(block(1, 1, "qwen38/qwen3.8-27b"), KEEP + block(1, 1, "qwen38/qwen3.8-27b"))
        self.assertEqual(h.run("oc-merge-limits.py", h.json, "--compaction", "9000", OC_MAJOR="1").returncode, 0)
        for p in (h.json, h.jsonc):
            self.assertIn("9000", p.read_text(), p.name)
        flash = json.loads(block(1, 1))
        flash["provider"]["flashnext"] = {"models": {"qwen3.8-flash-next": {"name": "old"}}}
        flash["model"] = "qwen38/qwen3.8-27b"
        for p in (h.json, h.jsonc):
            p.write_text(json.dumps(flash))
        r = h.run("oc-point-default.py", h.json, "flash", "flash", "262144")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for p in (h.json, h.jsonc):
            d = json.loads(p.read_text())
            self.assertEqual((d["model"], d["provider"]["flashnext"]["models"]["qwen3.8-flash-next"]["name"]),
                             ("flashnext/qwen3.8-flash-next", "Qwen3.8-Flash-Next NVFP4 + MTP (local, 262K)"), p.name)

    def test_the_default_of_a_jsonc_alone_follows(self):
        h = Home("{}", json.dumps({"model": "qwen38/qwen3.8-27b", "provider": {"flashnext": {"models": {"qwen3.8-flash-next": {}}}}}))
        self.assertEqual(h.run("oc-point-default.py", h.json, "flash", "flash", "262144").returncode, 0)
        self.assertEqual(json.loads(h.jsonc.read_text())["model"], "flashnext/qwen3.8-flash-next")

    def test_the_fit_reads_it_as_a_file_of_its_own(self):
        text = (REPO / "oc-fit-limits.py").read_text()
        self.assertIn('*(("user", p) for p in shadow_config())', text)
        self.assertIn('"OC_ONE_FILE": "1"', text)
        h = Home(block(1, 1), block(2, 2))
        self.assertEqual(h.run("oc-merge-limits.py", h.json, "qwen38", "qwen3.8-27b", 548000, 32000, OC_ONE_FILE="1").returncode, 0)
        self.assertEqual((h.limit(h.json), h.limit(h.jsonc)), ((548000, 32000), (2, 2)), "asked one file at a time, it edits one")


if __name__ == "__main__":
    unittest.main()
