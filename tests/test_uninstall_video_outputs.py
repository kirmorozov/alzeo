#!/usr/bin/env python3
"""uninstall.sh and install-video.sh --uninstall remove the video lane's own folders, and say what they keep.

Every install makes ~/.local/share/qwen38-video/outputs, a video lane installed on demand and
never loaded included (install-video.sh's service step). uninstall.sh removed the runtime under
it, then kept the directory for that empty folder, with a line that called it files the video
lane did not put there (found by the install matrix, 2026-10-17: a plain install, then
./uninstall.sh --yes, left both). The block runs here as uninstall.sh has it, and install-video.sh's
as it has it: it removed neither folder, so the lane's own outputs/ read as someone else's files
(2026-11-30). Both left the lane's runtime-changed note, and frames/ came with issue #76.
"""
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
TEXT = (REPO / "uninstall.sh").read_text()
START = TEXT.index("# The video lane's runtime, under the same rule")
BLOCK = TEXT[START:TEXT.index("\nfi\n", START) + 4]
INSTALLER = (REPO / "install-video.sh").read_text()
IV_START = INSTALLER.index("  # Only what this script put there: LANE_DIR can be a directory shared with other work.")
IV_BLOCK = INSTALLER[IV_START:INSTALLER.index("\n  fi\n", IV_START) + 6]
# what each script names the lane's folder, and the files its runtime's notes are
PREAMBLE = {BLOCK: 'PRIV=0; PRIV_DONE=0; VIDEO_LANE_DIR="{d}"\n',
            IV_BLOCK: 'LANE_DIR="{d}"; VENV="$LANE_DIR/venv"; SRC="$LANE_DIR/sglang"; WHEEL_NOTE="$LANE_DIR/sglang-wheel"\n'
                      'SOURCE_NOTE="$LANE_DIR/sglang-source"; RUNTIME_NOTE="$LANE_DIR/runtime-changed"\n'}


def run(files, block=BLOCK):
    d = pathlib.Path(tempfile.mkdtemp(prefix="uninst-video-")) / "qwen38-video"
    for rel in files:
        p = d / rel
        if rel.endswith("/"):
            p.mkdir(parents=True, exist_ok=True)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
    d.mkdir(parents=True, exist_ok=True)
    script = "set -euo pipefail\n" + PREAMBLE[block].format(d=d) + block + "echo BLOCK-END\n"
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    return d, r.stdout + r.stderr


class TheVideoLanesFolderGoesWithIt(unittest.TestCase):
    """By uninstall.sh, and by install-video.sh's own --uninstall."""

    def each(self, files):
        for name, block in (("uninstall.sh", BLOCK), ("install-video.sh", IV_BLOCK)):
            with self.subTest(script=name):
                yield run(files, block)

    def test_a_lane_never_loaded_leaves_nothing(self):
        for d, out in self.each(["outputs/"]):
            self.assertFalse(d.exists(), out)
            self.assertNotIn("kept", out)
            self.assertIn("BLOCK-END", out)

    def test_a_lane_used_and_removed_leaves_nothing_of_its_own(self):
        for d, out in self.each(["outputs/", "venv/bin/python", "sglang/setup.py", "sglang-wheel", "sglang-source",
                                 "runtime-changed", "frames/"]):
            self.assertFalse(d.exists(), out)
            self.assertNotIn("kept", out)

    def test_the_keyframes_of_a_call_that_died_go_and_nothing_else_there(self):
        """frames/ is the cockpit's (#76): its files go by the name it gives them."""
        for d, out in self.each(["outputs/", "frames/qwen38-first-frame-x1.png", "frames/qwen38-last-frame-x2.png"]):
            self.assertFalse(d.exists(), out)
        for d, out in self.each(["outputs/", "frames/qwen38-first-frame-x1.png", "frames/mine.png"]):
            self.assertEqual(["mine.png"], [p.name for p in (d / "frames").iterdir()])
            self.assertIn(f"kept {d}: it holds files the video lane did not put there", out)

    def test_the_videos_it_made_stay_and_are_said_to(self):
        for d, out in self.each(["outputs/clip.mp4", "venv/bin/python"]):
            self.assertTrue((d / "outputs/clip.mp4").exists())
            self.assertFalse((d / "venv").exists())
            self.assertIn(f"kept {d}/outputs: the videos the lane generated (delete them by hand: rm -r {d}/outputs)", out)
            self.assertNotIn("did not put there", out)

    def test_a_file_of_someone_else_keeps_the_folder_said_as_such(self):
        for d, out in self.each(["outputs/", "notes.txt"]):
            self.assertTrue((d / "notes.txt").exists())
            self.assertFalse((d / "outputs").exists())
            self.assertIn(f"kept {d}: it holds files the video lane did not put there", out)


class TheImageLanesFolderGoesWithIt(unittest.TestCase):
    """Its runtime-changed note was left, and kept the folder as someone else's files (2026-11-30)."""

    def test_a_lane_used_and_removed_leaves_nothing_of_its_own(self):
        start = TEXT.index('if [ -d "$IMAGE_LANE_DIR" ] &&')
        own = (REPO / "install-image.sh").read_text()
        iv = own.index('  if [ -d "$LANE_DIR" ]; then\n    rm -rf "$VENV"')
        blocks = {"uninstall.sh": ('PRIV=0; PRIV_DONE=0; IMAGE_LANE_DIR="{d}"\n', TEXT[start:TEXT.index("\nfi\n", start) + 4]),
                  "install-image.sh": (PREAMBLE[IV_BLOCK], own[iv:own.index("\n  fi\n", iv) + 6])}
        for script, (preamble, block) in blocks.items():
            with self.subTest(script=script):
                d = pathlib.Path(tempfile.mkdtemp(prefix="uninst-image-")) / "qwen38-image"
                (d / "venv").mkdir(parents=True)
                for note in ("sglang-wheel", "sglang-source", "runtime-changed"):
                    (d / note).write_text("x")
                r = subprocess.run(["bash", "-c", "set -euo pipefail\n" + preamble.format(d=d) + block],
                                   capture_output=True, text=True, timeout=30)
                self.assertEqual(0, r.returncode, r.stderr)
                self.assertFalse(d.exists(), r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
