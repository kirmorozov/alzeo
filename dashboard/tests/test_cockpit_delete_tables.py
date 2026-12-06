#!/usr/bin/env python3
"""What else takes room in Library's "Runtimes and caches" (discussion 78, 2026-11-30). The flash lanes' tables, the largest
files it did not list: the flash lane's PLE table (47.7 GiB, which its launcher removes and writes again at each start)
and the FP4-Local lane's copies of its n-gram table (32 GB, which its Load makes again). Only the files the project put
there go: PLE_DIR and FLASH_LOCAL_PLE_DIR can be folders of a person's own. Refused while the lane that reads them runs or
starts, a container mounts them, or ple-table.py is making them. And what is listed with no Delete, which says why: a
compile cache its engine wrote as root, with the command a terminal runs, and the speech lane's models and runtime. The
cockpit runs live here (not dry run), on folders of the test's own."""
import importlib.util
import json
import os
import re
import shutil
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
FLASH, FP4 = "qwen38-flash.service", "qwen38-flash-local.service"
HUB = "hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local"
A, B, OTHER = "a" * 64, "b" * 64, "c" * 64
PLE = "ple_table_320001536x160_float8_e4m3fn_51200245760B_rows0-320001536.bin"


def tearDownModule():
    os.environ.clear()
    os.environ.update(ENV_BEFORE)


class Box(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="cockpit-delete-tables-"))
        (cls.root / "config").mkdir()
        (cls.root / "config" / "api-key").write_text("k\n")
        closed = "http://127.0.0.1:1"
        os.environ.update(HOME=str(cls.root), COCKPIT_DRY_RUN="0", COCKPIT_CONFIG_DIR=str(cls.root / "config"),
                          COCKPIT_REPO_DIR=str(REPO), COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0",
                          COCKPIT_AUTOHEAL="0", COCKPIT_ENGINE=closed, COCKPIT_PROXY=closed, COCKPIT_IMAGE=closed,
                          COCKPIT_IMAGE_H3=closed, COCKPIT_VIDEO=closed, COCKPIT_TRANSCRIBE=closed,
                          COCKPIT_UNIT_DIR=str(cls.root / "units"), COCKPIT_SYSTEMD_DIR=str(cls.root / "units"))
        spec = importlib.util.spec_from_file_location("cockpit_delete_tables_under_test", DASH / "cockpit.py")
        cls.cp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cp)
        cls.cp.PROC = cls.root / "proc"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def setUp(self):
        for d in ("units", "proc", "flashnext-ple", "flash-local-ple", "data", "hf", ".local",
                  *(f"config/{c}" for c in self.cp.COMPILE_CACHES)):
            shutil.rmtree(self.root / d, ignore_errors=True)
        (self.root / "units").mkdir()
        (self.root / "proc").mkdir()
        for f in ("launch-flash.sh", "flash-local-ple-dir"):
            (self.root / "config" / f).unlink(missing_ok=True)
        self.active, self.enabled, self.mounts = set(), set(), []
        self.cp.run = self.fake_run

    def fake_run(self, argv, timeout=5.0, merge_err=False, errors="strict"):
        if argv[:2] == ["systemctl", "is-active"]:
            return "active\n" if argv[2] in self.active else "inactive\n"
        if argv[:2] == ["systemctl", "is-enabled"]:
            return "enabled\n" if argv[2] in self.enabled else "disabled\n"
        if argv[:3] == ["docker", "ps", "-q"]:
            return "c1\n" if self.mounts else ""
        if argv[:2] == ["docker", "inspect"]:
            return "/other-project " + json.dumps([{"Source": s, "Type": "bind"} for s in self.mounts]) + "\n"
        return ""

    def delete(self, item):
        code, body = self.cp.start_action("delete_runtime", {"item": item})
        self.assertEqual(code, 202, body)
        job = self.cp.JOBS[body["job"]]
        for _ in range(200):
            if job.status != "running":
                break
            time.sleep(0.05)
        return job.status, job.lines

    def rows(self):
        return {r["item"]: r for r in self.cp.runtime_rows()}

    def write(self, folder, *names):
        folder.mkdir(parents=True, exist_ok=True)
        for n in names:
            (folder / n).write_bytes(b"t" * 9000)
        return folder

    def names(self, folder):
        return sorted(p.name for p in folder.iterdir())


class Tables(Box):
    # ── the flash lane's table ────────────────────────────────────────────────
    def flash_table(self, folder):
        (self.root / "config" / "launch-flash.sh").write_text(
            f"PLE_DIR={folder}\nexec /usr/bin/docker run --rm --name qwen38-flash \\\n  -v {folder}:/ple \\\n  img\n")
        return self.write(folder, PLE, PLE + ".complete", "notes.txt", "ple_table_notes.md")

    def test_the_flash_lanes_table_goes_and_nothing_else_of_its_folder(self):
        folder = self.flash_table(self.root / "data")                         # a folder of the person's own
        row = self.rows()["flash-table"]
        self.assertEqual((row["bytes"], row["mount"]),
                         (self.cp.tree_bytes([folder / PLE, folder / (PLE + ".complete")]), self.cp.rg.mount_of(folder)))
        plan = self.cp.runtime_plan("flash-table")
        self.assertEqual(plan["what"], f"ple_table_*.bin in {folder}")
        self.assertIn("writes it again at each of its starts", plan["back"])
        self.assertIn("needs that room free again", plan["back"])
        status, lines = self.delete("flash-table")
        self.assertEqual(status, "done", lines)
        self.assertEqual(self.names(folder), ["notes.txt", "ple_table_notes.md"])
        self.assertNotIn("flash-table", self.rows())
        self.assertTrue(any(f"deleted ple_table_*.bin in {folder}" in ln for ln in lines), lines)

    def test_a_table_left_in_the_default_folder_goes_too(self):
        # PLE_DIR moved since, or the lane is no longer installed
        left = self.write(self.root / "flashnext-ple", PLE)
        self.assertEqual(self.cp.runtime_plan("flash-table")["paths"], [str(left / PLE)])
        self.assertEqual(self.delete("flash-table")[0], "done")
        self.assertEqual(self.names(left), [])

    def test_the_flash_lanes_table_stays_while_its_lane_runs_or_a_container_mounts_it(self):
        folder = self.flash_table(self.root / "flashnext-ple")
        self.active.add(FLASH)
        status, lines = self.delete("flash-table")
        self.assertEqual(status, "failed")
        self.assertTrue(any(f"used by {FLASH}" in ln for ln in lines), lines)
        self.active.clear()
        self.mounts = [str(folder)]
        status, lines = self.delete("flash-table")
        self.assertEqual(status, "failed")
        self.assertTrue(any("mounted by the container other-project" in ln for ln in lines), lines)
        self.assertIn(PLE, self.names(folder))
        self.mounts = []
        self.assertEqual(self.delete("flash-table")[0], "done")

    def test_no_table_no_row(self):
        self.write(self.root / "flashnext-ple", "notes.txt", PLE + ".complete")
        self.assertNotIn("flash-table", self.rows())
        self.assertEqual(self.delete("flash-table"), ("done", ["nothing of the flash lane's PLE table is on this box"]))

    # ── the FP4-Local lane's copies ───────────────────────────────────────────
    def copies(self, folder, *others):
        """The lane's copies in a folder, with their list, and the unit that mounts them over the cache's blobs."""
        self.write(folder, A, B, A + ".part", *others)
        (folder / ".qwen38-ple-copies").write_text(f"{A}\n{B}\n{B}\n../../etc/passwd\nnot-a-name\n")
        (self.root / "units" / FP4).write_text(
            f"ExecStart=/bin/bash -c '/usr/bin/docker run --rm -v {self.root}/hf:/root/.cache/huggingface \\\n  "
            + " ".join(f"-v {folder}/{n}:/root/.cache/huggingface/{HUB}/blobs/{n}:ro" for n in (A, B)) + " \\\n  img'\n")
        return folder

    def test_the_copies_go_by_their_list_and_nothing_else_of_the_folder(self):
        folder = self.copies(self.root / "data", OTHER, "notes.txt")           # OTHER: named like a copy, and not one
        plan = self.cp.runtime_plan("flash-local-table")
        self.assertEqual(plan["what"], f"the 2 copies its .qwen38-ple-copies lists in {folder}")
        self.assertEqual(plan["paths"][-1], str(folder / ".qwen38-ple-copies"), "the list last: cut short, it names the rest")
        self.assertIn("next Load copies them again", plan["back"])
        status, lines = self.delete("flash-local-table")
        self.assertEqual(status, "done", lines)
        self.assertEqual(self.names(folder), sorted([OTHER, "notes.txt"]))
        self.assertNotIn("flash-local-table", self.rows())

    def test_the_folder_kept_by_the_installer_and_the_default_one_are_read_too(self):
        chosen = self.copies(self.root / "data")
        (self.root / "units" / FP4).unlink()                                  # no unit: the folder the installer kept
        self.assertNotIn("flash-local-table", self.rows())
        (self.root / "config" / "flash-local-ple-dir").write_text(f"{chosen}\n")
        self.assertIn("flash-local-table", self.rows())
        (self.root / "config" / "flash-local-ple-dir").write_text("none\n")   # read where the cache is
        self.assertNotIn("flash-local-table", self.rows())
        self.copies(self.root / "flash-local-ple")
        (self.root / "units" / FP4).unlink()
        self.assertEqual(self.delete("flash-local-table")[0], "done")
        self.assertEqual(self.names(self.root / "flash-local-ple"), [])
        self.assertIn(A, self.names(chosen), "a folder nothing names any more stays")

    def test_a_folder_with_no_list_and_a_folder_in_a_copys_place_are_left_alone(self):
        self.write(self.root / "flash-local-ple", A)
        self.assertNotIn("flash-local-table", self.rows())
        (self.root / "flash-local-ple" / A).unlink()
        folder = self.copies(self.root / "flash-local-ple")
        (folder / A).unlink()
        (folder / A).mkdir()                       # docker made it, as root, in a missing copy's place (2026-10-20)
        (folder / A / "x").write_text("x")
        self.assertEqual(self.delete("flash-local-table")[0], "done")
        self.assertEqual(self.names(folder), [A])

    def test_the_copies_stay_while_anything_uses_them(self):
        folder = self.copies(self.root / "flash-local-ple")
        self.active.add(FP4)
        status, lines = self.delete("flash-local-table")
        self.assertEqual(status, "failed")
        self.assertTrue(any(f"used by {FP4}" in ln for ln in lines), lines)
        self.active.clear()
        self.mounts = [str(folder / B)]            # one file, mounted by itself, as the lane's own container does
        status, lines = self.delete("flash-local-table")
        self.assertEqual(status, "failed")
        self.assertTrue(any("mounted by the container other-project" in ln for ln in lines), lines)
        self.mounts = []
        # the tool that makes them: its default folder is in none of its arguments
        proc = self.root / "proc" / "4242"
        proc.mkdir()
        (proc / "cmdline").write_bytes(b"python3\0/h/dgx-spark-qwen38/ple-table.py\0/hf\0nvidia/X\0rev\0--home\0/h\0--dir\0\0copy\0")
        status, lines = self.delete("flash-local-table")
        self.assertEqual(status, "failed")
        self.assertTrue(any("process 4242" in ln for ln in lines), lines)
        self.assertIn(A, self.names(folder))

    def test_the_lane_then_asks_for_its_load_which_copies_them_again(self):
        # what its card and its Load read (lane_startable): the Load of a lane that is not startable runs its switch,
        # whose --stage copies the table (tests/test_flash_local_stage.py)
        folder = self.copies(self.root / "flash-local-ple")
        blobs = self.root / "hf" / HUB / "blobs"
        self.write(blobs, A, B)
        snap = self.root / "hf" / HUB / "snapshots" / ("1" * 40)
        snap.mkdir(parents=True)
        (snap / "model.safetensors").write_bytes(b"w")
        img = "eugr/spark-vllm-b12x@sha256:" + "0" * 64
        unit = self.root / "units" / FP4
        unit.write_text(unit.read_text().replace("img'", f"{img} \\\n  vllm serve nvidia/Qwen3.8-Flash-Next-FP4-Local "
                                                 f"--revision {'1' * 40}'"))
        real = self.fake_run
        self.cp.run = lambda argv, *a, **k: "sha256:x\n" if argv[:3] == ["docker", "image", "inspect"] else real(argv, *a, **k)
        self.assertIs(self.cp.lane_startable("flash-local"), True)
        self.enabled.add(FP4)
        self.assertEqual(self.cp.runtime_plan("flash-local-table")["boot"], [FP4], "it starts with the box: said")
        self.assertEqual(self.delete("flash-local-table")[0], "done")
        self.assertIs(self.cp.lane_startable("flash-local"), False)
        self.assertEqual(self.names(folder), [])

    def test_a_copy_of_another_repositorys_file_needs_that_file_in_the_cache(self):
        # the MTP head diffbot retrained (v1.61.0): its copy is named by diffbot's blob and served over the checkpoint's own,
        # and the unit's check (flash-local-files.sh) looks for that original in every repository of the cache. Deleted
        # from the Library, the unit refused every start while lane_startable said startable, and a Load that only started
        # it never fetched it back (code review of v1.61.0): not startable now, so its Load runs the switch that fetches it
        folder = self.write(self.root / "flash-local-ple", A, OTHER)
        self.write(self.root / "hf" / HUB / "blobs", A, B)
        diffbot = self.write(self.root / "hf" / "hub/models--diffbot--Qwen3.8-Flash-Next-FP4-Local-DGX-Spark" / "blobs", OTHER)
        snap = self.root / "hf" / HUB / "snapshots" / ("1" * 40)
        snap.mkdir(parents=True)
        (snap / "model.safetensors").write_bytes(b"w")
        img = "eugr/spark-vllm-b12x@sha256:" + "0" * 64
        (self.root / "units" / FP4).write_text(
            f"ExecStart=/bin/bash -c '/usr/bin/docker run --rm -v {self.root}/hf:/root/.cache/huggingface \\\n  "
            f"-v {folder}/{A}:/root/.cache/huggingface/{HUB}/blobs/{A}:ro "
            f"-v {folder}/{OTHER}:/root/.cache/huggingface/{HUB}/blobs/{B}:ro \\\n  "
            f"{img} \\\n  vllm serve nvidia/Qwen3.8-Flash-Next-FP4-Local --revision {'1' * 40}'\n")
        real = self.fake_run
        self.cp.run = lambda argv, *a, **k: "sha256:x\n" if argv[:3] == ["docker", "image", "inspect"] else real(argv, *a, **k)
        self.assertIs(self.cp.lane_startable("flash-local"), True)
        (diffbot / OTHER).unlink()                    # diffbot's repository deleted from the Library
        self.assertIs(self.cp.lane_startable("flash-local"), False)


class WhatIsListedWithNoDelete(Box):
    NEMOTRON = "qwen38-nemotron.service"

    def cache(self, name="nemotron-cache", sub=("vllm", "flashinfer", "b12x")):
        """A compile cache as its installer makes it and its engine fills it, the engine's folders this user's here."""
        top = self.root / "config" / name
        for s in sub:
            self.write(top / s / "kernels", "a.bin", "b.bin")
        mounts = " ".join(f"-v {top}/{s}:/root/.cache/{s}" for s in sub)
        (self.root / "units" / self.cp.COMPILE_CACHES[name]).write_text(f"ExecStart=/usr/bin/docker run --rm {mounts} img\n")
        self.addCleanup(setattr, self.cp, "COMPILE_CACHE_MIN", self.cp.COMPILE_CACHE_MIN)
        self.cp.COMPILE_CACHE_MIN = 1
        return top

    def lock(self, folder):
        """The folder as its engine leaves it: one this user may not change."""
        folder.chmod(0o555)
        self.addCleanup(lambda: folder.exists() and folder.chmod(0o755))

    @unittest.skipIf(os.geteuid() == 0, "root may change any folder")
    def test_a_cache_its_engine_wrote_as_root_says_so_and_gives_the_terminals_command(self):
        top = self.cache()
        self.lock(top / "b12x" / "kernels")
        row = self.rows()["nemotron-cache"]
        self.assertEqual(row["kept"], "its engine wrote it as root, in its container")
        me = self.cp.pwd.getpwuid(os.getuid()).pw_name
        self.assertEqual(row["command"], f"sudo find {top} -mindepth 1 ! -user {me} -delete")
        self.assertEqual(row["bytes"], self.cp.tree_bytes([top / s / "kernels" for s in ("vllm", "flashinfer", "b12x")]))
        plan = self.cp.runtime_plan("nemotron-cache")
        self.assertIn(row["command"], plan["refused"])
        status, lines = self.delete("nemotron-cache")
        self.assertEqual(status, "failed", lines)
        self.assertTrue((top / "vllm" / "kernels" / "a.bin").exists(), "part of it went before the folder it may not change")
        self.assertTrue(any(row["command"] in ln for ln in lines), lines)

    def test_a_cache_this_user_may_empty_goes_and_the_folders_its_unit_mounts_stay(self):
        # docker makes a mount's missing source itself, as root
        top = self.cache()
        row = self.rows()["nemotron-cache"]
        self.assertEqual((row["kept"], row["command"]), (None, None))
        self.active.add(self.NEMOTRON)
        self.assertEqual(self.delete("nemotron-cache")[0], "failed")
        self.active.clear()
        status, lines = self.delete("nemotron-cache")
        self.assertEqual(status, "done", lines)
        self.assertEqual({s: self.names(top / s) for s in self.names(top)}, {"b12x": [], "flashinfer": [], "vllm": []})
        self.assertNotIn("nemotron-cache", self.rows())

    def test_a_cache_mounted_whole_keeps_its_own_folder(self):
        top = self.cache("sglang-cache", sub=("inductor",))
        (self.root / "units" / "qwen38-sglang.service").write_text(f"ExecStart=docker run -v {top}:/cache img\n")
        self.assertEqual(self.delete("sglang-cache")[0], "done")
        self.assertEqual(self.names(top), [])

    def test_a_small_cache_is_no_row(self):
        self.cache()
        self.cp.COMPILE_CACHE_MIN = 10**9
        self.assertNotIn("nemotron-cache", self.rows())

    def test_every_compile_cache_the_units_mount_is_one_of_the_items(self):
        # a lane added with a cache of its own is listed, its unit beside it
        mounted = {}
        for f in sorted(REPO.glob("qwen38-*.service.template")):
            text = f.read_text()
            for name in re.findall(r"-v __HOME__/\.config/qwen38/([a-z0-9-]+-cache)(?=[/:])", text):
                mounted.setdefault(name, re.sub(r"-(1m|64)\.service", ".service", f.name[:-len(".template")]))
            # the FP4-Local lane renders its cache folder (the second target's carries its name):
            # the placeholder beside the unit says which lane's cache this is
            if re.search(r"-v __CACHE_DIR__/[a-z]", text):
                unit = re.sub(r"-(1m|64)\.service", ".service", f.name[:-len(".template")])
                mounted.setdefault(unit[len("qwen38-"):-len(".service")] + "-cache", unit)
        self.assertGreaterEqual(len(mounted), 9, mounted)
        self.assertEqual(self.cp.COMPILE_CACHES, mounted)

    def test_the_speech_lane_is_listed_and_never_deleted_here(self):
        lane = self.root / ".local" / "share" / "qwen38-speech"
        for d in ("models", "venv", "llama.cpp"):
            self.write(lane / d, "f")
        (lane / "mine").mkdir()
        row = self.rows()["speech"]
        self.assertEqual(row["paths"], [str(lane / d) for d in ("models", "venv", "llama.cpp")])
        self.assertIn("no Load to bring them back", row["kept"])
        self.assertIsNone(row["command"])
        self.assertEqual(self.cp.start_action("delete_runtime", {"item": "speech"}), (400, {"error": "invalid item"}))
        # installed elsewhere (SPEECH_LANE_DIR): the folder its unit runs in
        other = self.write(self.root / "data" / "models", "f").parent
        (self.root / "units" / "qwen38-speech.service").write_text(f"[Service]\nWorkingDirectory={other}\n")
        self.assertEqual(self.rows()["speech"]["paths"], [str(other / "models")])


if __name__ == "__main__":
    unittest.main()
