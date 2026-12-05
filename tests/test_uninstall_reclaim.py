#!/usr/bin/env python3
"""The reclaim commands uninstall.sh prints must work when pasted.

Engine containers of past versions ran as root on the mounted HF cache and left root-owned
.no_exist and refs entries in three checkpoints of the reference box (2026-08-28 to
2026-09-12): the printed `rm -rf` stopped on "Permission denied" there. A directory the user
cannot empty gets `sudo rm -rf`. These run the uninstaller's own function, as written."""
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]


def rm_cmd(path) -> str:
    text = (REPO / "uninstall.sh").read_text()
    start = text.index("rm_cmd() {")
    fn = text[start:text.index("\n}\n", start) + 3]
    r = subprocess.run(["bash", "-c", fn + f'rm_cmd "{path}"'], capture_output=True, text=True, timeout=30)
    return r.stdout.strip()


class TheReclaimCommandsWorkWhenPasted(unittest.TestCase):
    def test_a_directory_the_user_owns_is_a_plain_rm(self):
        t = pathlib.Path(tempfile.mkdtemp(prefix="reclaim-"))
        (t / "snapshots" / "abc").mkdir(parents=True)
        (t / "snapshots" / "abc" / "config.json").write_text("{}")
        self.assertEqual(rm_cmd(t), "rm -rf")

    def test_a_directory_the_user_cannot_empty_needs_sudo(self):
        t = pathlib.Path(tempfile.mkdtemp(prefix="reclaim-"))
        locked = t / ".no_exist" / "abc"
        locked.mkdir(parents=True)
        (locked / "generation_config.json").write_text("")
        locked.chmod(0o555)
        try:
            self.assertEqual(rm_cmd(t), "sudo rm -rf")
        finally:
            locked.chmod(0o755)

    def test_a_root_owned_file_in_a_users_directory_is_still_a_plain_rm(self):
        # The PLE table is root's (the flash container writes it), in a directory that is
        # the user's: unlinking it needs the directory, not the file.
        t = pathlib.Path(tempfile.mkdtemp(prefix="reclaim-"))
        f = t / "ple_table.bin"
        f.write_text("x")
        f.chmod(0o444)
        self.assertEqual(rm_cmd(t), "rm -rf")


UN = (REPO / "uninstall.sh").read_text()


def table_lines(folder):
    """uninstall.sh's own lines for the flash lane's table (the PLE folder), run on one folder: its row in the inventory,
    then the command it prints to reclaim the space."""
    # its helpers, the one of a directory's size included
    fns = ["dir_size() {", "rm_cmd() {", "ple_files() {", "ple_size() {"]
    head = "".join(UN[UN.index(f):UN.index("}\n", UN.index(f)) + 2] for f in fns if f in UN)
    loops, i = [], 0
    while (j := UN.find('done <<< "$PLE_DIRS"', i)) >= 0:
        loops.append(UN[UN.rfind("while IFS= read -r p; do", 0, j):j + len('done <<< "$PLE_DIRS"')])
        i = j + 1
    r = subprocess.run(["bash", "-c", "set -euo pipefail\n" + head + "\n".join(loops) + "\n"], capture_output=True, text=True,
                       timeout=30, env={"PATH": "/usr/bin:/bin", "PLE_DIRS": str(folder)})
    assert r.returncode == 0, r.stdout + r.stderr
    return [ln for ln in r.stdout.splitlines() if ln.strip()]


class TheFlashLanesTableGoesAndNothingElse(unittest.TestCase):
    """PLE_DIR can be a folder of the user's own, or a disk's own mount point: the command printed for it was `rm -rf` of
    the whole folder, and its size the folder's (found with discussion 78, 2026-11-30)."""

    TABLE = ("ple_table_320001536x160_float8_e4m3fn_51200245760B_rows0-320001536.bin",
             "ple_table_320001536x160_float8_e4m3fn_51200245760B_rows0-320001536.bin.complete")

    def folder(self, *names):
        t = pathlib.Path(tempfile.mkdtemp(prefix="reclaim-ple-")) / "ple"
        t.mkdir()
        for n in names:
            (t / n).write_bytes(b"x" * 70000)
        return t

    def paste(self, line):
        return subprocess.run(["bash", "-c", line.split("    #")[0]], capture_output=True, text=True, timeout=30)

    def test_in_a_folder_of_the_users_the_table_goes_and_the_rest_stays(self):
        f = self.folder(*self.TABLE, "notes.txt", "ple_table_notes.md")
        row, cmd = table_lines(f)
        self.assertIn(f"ple-file  {f} (", row)
        # the size of the table's two files, not of the folder's four
        du = subprocess.run(["du", "-ch", *(str(f / n) for n in self.TABLE)], capture_output=True, text=True).stdout
        self.assertIn(f"({du.splitlines()[-1].split()[0]}, the flash lane's table", row)
        self.assertNotIn("rm -rf", cmd)
        self.paste(cmd)
        self.assertEqual(sorted(p.name for p in f.iterdir()), ["notes.txt", "ple_table_notes.md"])

    def test_alone_in_its_folder_the_folder_goes_too(self):
        f = self.folder(*self.TABLE)
        _row, cmd = table_lines(f)
        r = self.paste(cmd)
        self.assertFalse(f.exists(), r.stderr)

    def test_with_no_table_a_folder_of_the_users_is_left_alone_and_an_empty_one_goes(self):
        f = self.folder("notes.txt")
        self.assertEqual(table_lines(f), [f"  ple-file  {f} (no table in it now: the flash lane writes it at each of its starts)"])
        f = self.folder()
        row, cmd = table_lines(f)
        self.assertIn("no table in it now", row)
        self.paste(cmd)
        self.assertFalse(f.exists())

    def test_an_apostrophe_or_a_space_in_the_folders_name_does_not_break_the_command(self):
        # the folder is the user's to name (PLE_DIR, read from the environment too); the patterns stay out of the quotes
        for name in ("it's mine", "a b", "$(touch pwned)"):
            with self.subTest(name=name):
                f = self.folder(*self.TABLE, "notes.txt").rename(pathlib.Path(tempfile.mkdtemp(prefix="reclaim-ple-")) / name)
                _row, cmd = table_lines(f)
                r = self.paste(cmd)
                self.assertEqual((r.returncode, r.stderr, sorted(p.name for p in f.iterdir())), (0, "", ["notes.txt"]), cmd)

    def test_a_folder_the_user_may_not_change_needs_sudo(self):
        f = self.folder(*self.TABLE)
        f.chmod(0o555)
        try:
            self.assertRegex(table_lines(f)[1], r"^  sudo rm -f '.*; sudo rmdir '")
        finally:
            f.chmod(0o755)


if __name__ == "__main__":
    unittest.main(verbosity=2)
