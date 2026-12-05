#!/usr/bin/env python3
"""OpenCode's hosted provider and its free models stay listed beside this box's (decision 1595, 2026-11-25).

1.x lists opencode's own provider and its free models (big-pickle and the others) in the Agent tab's
picker, beside this box's lanes. From v1.56.0 to v1.59.0 the config install.sh generates for OpenCode 2
denied that provider ("policies": provider.use on "opencode"), and a fresh install copied the deny into
the user's global config, which opencode reads too: on 2.x the free models were gone from the picker,
and nobody had decided it (the owner found it on the reference box, 2026-11-25). The generated config
denies no provider now (tests/test_install_oc_artifact.py), and an update takes that exact deny back
out of the global config: --remove-provider-deny. A deny of the person's own stays, and
"disabled_providers": ["opencode"], which 2.x reads as that same deny (config/normalize.ts of 2.3.2),
is how a person keeps the provider out: nothing here ever touches it."""
import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO / "oc-merge-limits.py"
INSTALL = REPO / "install.sh"
DENY = {"action": "provider.use", "resource": "opencode", "effect": "deny"}
BOX = {"qwen38": {"npm": "@ai-sdk/openai-compatible", "name": "Qwen3.8-27B (DGX Spark)",
                  "models": {"qwen3.8-27b": {"name": "Qwen3.8-27B (local)"}}}}


def ocm():
    spec = importlib.util.spec_from_file_location("ocm_provider_deny", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def the_copy(**changes) -> dict:
    """The global config a fresh v1.56.0 to v1.59.0 install of OpenCode 2 left: its generated config."""
    doc = {"$schema": "https://opencode.ai/config.json", "provider": BOX,
           "compaction": {"keep": {"tokens": 132000}, "background": True},
           "model": "qwen38/qwen3.8-27b", "small_model": "qwen38/qwen3.8-27b",
           "policies": [DENY], "share": "disabled", "websearch": False, "update": "disable"}
    doc.update(changes)
    return doc


# the same copy, edited by its person: a comment, a key of theirs, a trailing comma
EDITED = ('{\n'
          '  "$schema": "https://opencode.ai/config.json",\n'
          '  // mine: keep this line\n'
          '  "provider": ' + json.dumps(BOX) + ',\n'
          '  "model": "qwen38/qwen3.8-27b",\n'
          '  "policies": [\n'
          '    {"action": "provider.use", "resource": "opencode", "effect": "deny"}  /* the copy\'s */\n'
          '  ],\n'
          '  "share": "disabled",\n'
          '  "websearch": false,\n'
          '  "plugin": ["mine.js"],\n'
          '}\n')


def run(path):
    r = subprocess.run([sys.executable, str(SCRIPT), str(path), "--remove-provider-deny"],
                       capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


class TheDenyACopyCarriedGoes(unittest.TestCase):

    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="oc-provider-deny-"))
        self.cfg = self.dir / "opencode.json"

    def backups(self):
        return sorted(self.dir.glob("opencode.json.bak-*"))

    def test_the_exact_deny_goes_and_nothing_else_moves(self):
        m = ocm()
        for name, text in (("the copy", json.dumps(the_copy(), indent=2) + "\n"), ("edited by its person", EDITED)):
            with self.subTest(name):
                for b in self.backups():
                    b.unlink()
                self.cfg.write_text(text)
                rc, out = run(self.cfg)
                self.assertEqual(rc, 0, out)
                self.assertIn("free models are listed again", out)
                after = self.cfg.read_text()
                want = m.load(text)
                del want["policies"]
                self.assertEqual(m.load(after), want)
                self.assertNotIn("provider.use", after)
                # every line outside the policies member is as it was, in its order
                kept = [ln for ln in text.splitlines()
                        if not any(w in ln for w in ('"policies"', "provider.use", '"action"', '"resource"',
                                                      '"effect"', "    {", "    }", "  ],"))]
                self.assertEqual([ln for ln in after.splitlines() if ln in kept], kept)
                if name == "edited by its person":
                    self.assertIn("  // mine: keep this line\n", after)
                    self.assertIn('  "plugin": ["mine.js"],\n}', after)
                # one backup, holding the file as it was
                self.assertEqual([b.read_text() for b in self.backups()], [text])

    def test_a_second_run_changes_nothing(self):
        self.cfg.write_text(json.dumps(the_copy(), indent=2) + "\n")
        self.assertEqual(run(self.cfg)[0], 0)
        once = self.cfg.read_text()
        rc, out = run(self.cfg)
        self.assertEqual(rc, 0, out)
        self.assertIn("unchanged", out)
        self.assertEqual(self.cfg.read_text(), once)
        self.assertEqual(len(self.backups()), 1, "no backup for a run that changes nothing")

    def test_policies_of_the_persons_own_stay(self):
        # a deny on the hosted provider that is not the copy's stays, said as a NOTE, rc 1 (the free models stay
        # hidden: the person should know why); policies that do not hold it are theirs and said in one line, rc 0
        anthropic = {"action": "provider.use", "resource": "anthropic", "effect": "deny"}
        for pol, rc_want, said in (([DENY, anthropic], 1, "NOTE: "), ([anthropic, DENY], 1, "NOTE: "),
                                   ([DENY, DENY], 1, "NOTE: "),
                                   ([{"action": "provider.use", "resource": "*", "effect": "deny"}], 0,
                                    "not the deny this box wrote: unchanged"),
                                   ([{**DENY, "effect": "allow"}], 0, "not the deny this box wrote: unchanged"),
                                   ([], 0, "not the deny this box wrote: unchanged"),
                                   ({"provider.use": "deny"}, 0, "not the deny this box wrote: unchanged")):
            with self.subTest(pol=pol):
                text = json.dumps(the_copy(policies=pol), indent=2) + "\n"
                self.cfg.write_text(text)
                rc, out = run(self.cfg)
                self.assertEqual(rc, rc_want, out)
                self.assertIn(said, out)
                if rc_want:
                    self.assertIn("free models stay out of the picker", out)
                self.assertEqual(self.cfg.read_text(), text)
                self.assertEqual(self.backups(), [])

    def test_the_deny_alone_is_the_persons_not_the_copys(self):
        # the copy of v1.56.0 to v1.59.0 holds the deny WITH "share": "disabled" and "websearch": false, written by
        # the same lines of install.sh: the same deny without them is a rule of the person's own (review of v1.59.1,
        # finding 2: someone who put that deny in their own config to keep the cloud out lost it at the update)
        for changes in ({"share": None, "websearch": None}, {"websearch": True}, {"share": "manual"},
                        {"websearch": 0}):
            with self.subTest(changes=changes):
                doc = the_copy(**changes)
                for k, v in changes.items():
                    if v is None:
                        del doc[k]
                text = json.dumps(doc, indent=2) + "\n"
                self.cfg.write_text(text)
                rc, out = run(self.cfg)
                self.assertEqual(rc, 1, out)
                self.assertIn("NOTE: ", out)
                self.assertEqual(self.cfg.read_text(), text)
                self.assertEqual(self.backups(), [])

    def test_disabled_providers_is_never_touched(self):
        # how a person keeps opencode's provider out: 2.x reads it as the same deny, and no update takes it out
        text = json.dumps(the_copy(policies=None, disabled_providers=["opencode"]), indent=2) + "\n"
        text = text.replace('  "policies": null,\n', "")
        self.assertNotIn("policies", text)
        self.cfg.write_text(text)
        rc, out = run(self.cfg)
        self.assertEqual(rc, 0, out)
        self.assertIn("unchanged", out)
        self.assertEqual(self.cfg.read_text(), text)
        self.assertEqual(self.backups(), [])

    def test_a_file_it_cannot_read_is_left_as_it_is(self):
        for text in ('{"policies": [', "[1, 2]\n"):
            with self.subTest(text=text):
                self.cfg.write_text(text)
                rc, out = run(self.cfg)
                self.assertEqual(rc, 1, out)
                self.assertEqual(self.cfg.read_text(), text)
                self.assertEqual(self.backups(), [])

    def test_the_deny_is_the_one_the_releases_wrote(self):
        # v1.56.0 to v1.59.0 wrote exactly this (install.sh, the generated v2 config); the purge of
        # uninstall.sh still counts it as this box's in a copy made then
        self.assertEqual(ocm().PROVIDER_DENY_V156, [DENY])


class TheInstallTakesItOutOfTheGlobalConfig(unittest.TestCase):
    """install.sh runs it on the user's global config when that one names "policies" at all, whichever major
    the box serves and whether the file still lists this box's providers or not (review of v1.59.1, finding 4:
    a copy whose providers a purge took out kept the deny for good); on any other config nothing is run and
    nothing is said (finding 6). The installer's own lines, run as written."""

    def block(self):
        # from the global config's three branches to the removal that follows them, as install.sh runs them
        text = INSTALL.read_text()
        start = text.index('OC_USER_CFG="$HOME/.config/opencode/opencode.json"\n# A box with no opencode config')
        end = text.index("\nfi\n", text.index("--remove-provider-deny", start)) + 4
        return text[start:end]

    def run_it(self, existing: str, serve_major: str):
        home = pathlib.Path(tempfile.mkdtemp(prefix="oc-provider-deny-home-"))
        cfg_dir = home / ".config" / "qwen38"
        cfg_dir.mkdir(parents=True)
        generated = the_copy()
        del generated["policies"]
        (cfg_dir / "opencode.json").write_text(json.dumps(generated, indent=2) + "\n")
        user = home / ".config" / "opencode" / "opencode.json"
        user.parent.mkdir(parents=True)
        user.write_text(existing)
        prelude = f'CONFIG_DIR="{cfg_dir}"; REPO_DIR="{REPO}"; OC_SERVE_MAJOR={serve_major}\n'
        r = subprocess.run(["bash", "-c", "set -euo pipefail\n" + prelude + self.block()],
                           capture_output=True, text=True, timeout=120,
                           env={"HOME": str(home), "PATH": "/usr/bin:/bin"})
        return r.returncode, r.stdout + r.stderr, user

    def test_an_update_takes_the_copys_deny_out(self):
        for serve_major in ("2", "1"):
            with self.subTest(serve_major=serve_major):
                rc, out, user = self.run_it(json.dumps(the_copy(), indent=2) + "\n", serve_major)
                self.assertEqual(rc, 0, out)
                doc = json.loads(user.read_text())
                self.assertNotIn("policies", doc)
                self.assertIn("free models are listed again", out)
                # the rest of the copy is kept
                self.assertEqual((doc["model"], doc["small_model"], doc["share"], doc["websearch"], doc["update"]),
                                 ("qwen38/qwen3.8-27b", "qwen38/qwen3.8-27b", "disabled", False, "disable"))

    def test_a_deny_of_the_persons_own_stays(self):
        anthropic = {"action": "provider.use", "resource": "anthropic", "effect": "deny"}
        rc, out, user = self.run_it(json.dumps(the_copy(policies=[anthropic, DENY]), indent=2) + "\n", "2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(json.loads(user.read_text())["policies"], [anthropic, DENY])
        self.assertIn("NOTE: ", out)

    def test_a_copy_whose_box_providers_are_gone_loses_the_deny_too(self):
        # uninstall.sh --yes took this box's providers out and kept the file for a key of the person's own (here a
        # plugin): a later install takes the branch for a config of the person's own, and the deny went on hiding
        # the free models there
        doc = the_copy(plugin=["mine.js"])
        del doc["provider"], doc["model"], doc["small_model"]
        rc, out, user = self.run_it(json.dumps(doc, indent=2) + "\n", "2")
        self.assertEqual(rc, 0, out)
        self.assertIn("has no provider for this box", out)
        after = json.loads(user.read_text())
        self.assertNotIn("policies", after)
        self.assertEqual(after["plugin"], ["mine.js"])

    def test_a_config_without_policies_runs_and_says_nothing_of_it(self):
        for serve_major in ("2", "1"):
            with self.subTest(serve_major=serve_major):
                doc = the_copy()
                del doc["policies"]
                rc, out, user = self.run_it(json.dumps(doc, indent=2) + "\n", serve_major)
                self.assertEqual(rc, 0, out)
                self.assertNotIn("policies", out)
                self.assertNotIn("provider deny", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
