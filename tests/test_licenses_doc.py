#!/usr/bin/env python3
"""Every lane of lane_registry.py has its row in docs/licenses.md.

The license matrix is written by hand from what the sources say, one row per model, drafter,
adapter, engine image and third-party package the installers pin, and a lane that serves several
models has several rows. What binds it to the rest of the repo is the Lane column: each row names
the lane of lane_registry.py its model belongs to, so a lane added to the registry without its
license read and written down fails here, with the lane's key.

The lane keys are read from lane_registry.py itself (loaded from its source, like
tests/test_lane_registry.py loads it), never restated here: a restated list would drift exactly
the way this test exists to catch. The speech lane has no official name of its own, but it is a
lane of the registry like the others, so it has its rows too.
"""
import importlib.util
import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


reg = load("lane_registry_for_licenses_doc", REPO / "lane_registry.py")

DOC = REPO / "docs" / "licenses.md"


class LicensesDoc(unittest.TestCase):
    def test_every_lane_has_its_row(self):
        text = DOC.read_text(encoding="utf-8")
        # the Lane column of a table row: "| 27b |", "| flash-unsloth |"...; the separator row
        # ("|---|---|") is not one
        lanes_in_doc = set(re.findall(r"^\|\s*([a-z0-9][a-z0-9-]*)\s*\|", text, re.M))
        missing = [lane for lane in reg.LANES if lane not in lanes_in_doc]
        self.assertEqual(
            missing,
            [],
            f"lanes of lane_registry.py with no row in {DOC.relative_to(REPO)}: {missing}. "
            "A lane needs its license read at the source and a row in the matrix before it ships.",
        )

    def test_no_lane_key_invented(self):
        text = DOC.read_text(encoding="utf-8")
        lanes_in_doc = set(re.findall(r"^\|\s*([a-z0-9][a-z0-9-]*)\s*\|", text, re.M))
        unknown = sorted(lanes_in_doc - set(reg.LANES))
        self.assertEqual(
            unknown,
            [],
            f"the Lane column of {DOC.relative_to(REPO)} names lanes lane_registry.py does not: {unknown}",
        )

    def test_every_row_is_read_at_the_revision_the_installers_pin(self):
        """A pin that moves is a row to read again: the page names the revision each was read at, and it has to be the one
        pinned now."""
        text = DOC.read_text(encoding="utf-8")
        rows = re.findall(r"\[([\w.-]+/[\w.-]+)\]\(https://huggingface\.co/[^)]+\) @ `([0-9a-f]{7,40})`", text)
        self.assertGreaterEqual(len(rows), 30)
        pins = "".join(f.read_text(encoding="utf-8", errors="replace") for f in sorted(REPO.glob("*.sh")))
        revisions = set(re.findall(r"\b[0-9a-f]{40}\b", pins))
        for repo, rev in rows:
            with self.subTest(repo=repo):
                self.assertIn(repo, pins, "no installer names this repository")
                self.assertTrue(any(full.startswith(rev) for full in revisions), f"{rev} is no revision an installer pins")
                # and the revision of THIS repository: an installer writes the two within a few lines of each other, and the
                # revision of any repository passed (found in the review of v1.61.0, 2026-12-02)
                near = [pins[max(0, m.start() - 1500):m.end() + 1500] for m in re.finditer(re.escape(repo), pins)]
                self.assertTrue(any(re.search(rf"\b{rev}[0-9a-f]*\b", around) for around in near),
                                f"{rev} is pinned, but not beside {repo}")

    def test_every_package_the_speech_lane_pins_has_its_row(self):
        text = DOC.read_text(encoding="utf-8")
        pinned = re.findall(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", (REPO / "speech-requirements.txt").read_text(), re.M)
        self.assertGreaterEqual(len(pinned), 10)
        for name, version in pinned:
            with self.subTest(package=name):
                self.assertRegex(text, rf"{re.escape(name)} {re.escape(version)}\b", "a package the speech lane installs has no row")

    def test_every_pinned_image_has_its_row(self):
        text = DOC.read_text(encoding="utf-8")
        pins = "".join(f.read_text(encoding="utf-8", errors="replace") for f in sorted(REPO.glob("install*.sh")))
        images = set(re.findall(r'^[A-Z0-9_]*IMAGE="(?:\$\{[A-Z_]+:-)?([\w./-]+)@sha256:([0-9a-f]{64})', pins, re.M))
        self.assertGreaterEqual(len(images), 8)
        for name, digest in sorted(images):
            with self.subTest(image=name):
                self.assertIn(f"sha256:{digest[:7]}", text, f"{name}@sha256:{digest[:12]} has no row among the engines")
        told = set(re.findall(r"sha256:([0-9a-f]{7,64})", text))
        self.assertEqual([d for d in sorted(told) if not any(full.startswith(d) for _, full in images)], [], "images no installer pins now")


if __name__ == "__main__":
    unittest.main()
