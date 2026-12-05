#!/usr/bin/env python3
"""An update leaves alone what a person chose not to start (2026-11-30).

A box where no lane starts at boot is a choice the cockpit shows ("no lane starts at boot; load one from
Lanes"). A plain ./install.sh took the 27B for the lane of such a box: it enabled its unit, loaded its 90 GB
beside whatever held the memory, and fetched its weights again when they had been deleted from Library. Where
another lane served, loaded by hand, it stopped it when it was the other text lane, and died at step 9 when it
was a side lane ("Transaction order is cyclic": a restart of a unit whose Conflicts= and After= go both ways,
while another of them is active), the 27B enabled behind it.

These run install.sh as written, to the end of the path it takes, on a box of the test's own: a systemd that
remembers what is enabled and active, and refuses what the real one refuses, a docker that pulls and runs
nothing and says so in the calls, and every installer the run calls standing as a recorder."""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import installer_wall as wall  # noqa: E402
from test_fresh_machine import MEMINFO  # noqa: E402
from test_install_left_out_lane import AFTER_SIDE_BOOT, DRAFT2_REPO_PIN, DRAFT2_REV_PIN, SAFE_SUDO  # noqa: E402
from test_uninstall_without_sudo import Box  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import lane_registry  # noqa: E402

TEXT = (REPO / "install.sh").read_text()
# the lanes that take the GPU in turn, each unit in Conflicts= with the others
LANES = [f["unit"] for f in lane_registry.LANES.values() if f["kind"] != "speech"]
SGL, FLASH, FP4 = "qwen38-sglang.service", "qwen38-flash.service", "qwen38-flash-local.service"
STEP_9 = '[ "$ENGINE_KEEP" -eq 1 ] || { sudo systemctl stop "$UNIT_NAME"; sudo systemctl start "$UNIT_NAME"; }\n'
STARTED = "WALL: the run started its engine"
PORT, STOCK = 31000, ("RadixArk/Qwen3.8-27B-NVFP4", "52d1adc5f38aa5ebf099c29ed7025ba34cfbb854")
FLASH_CKPT = ("RadixArk/Qwen3.8-Flash-Next-NVFP4", "7b719225242aacd3dbd3f9407468c2ee9a9d2594")
ENGINE = ("-v {hf}:/root/.cache/huggingface \\\n  lmsysorg/sglang@sha256:" + "a" * 64 + " \\\n"
          "  python3 -m sglang.launch_server --model-path {repo} --revision {rev} \\\n"
          "  {draft}--context-length {ctx} --host 127.0.0.1 --port {port}")
SGL_UNIT = ("[Unit]\nDescription=27B\n\n[Service]\nExecStart=/bin/bash -c 'exec /usr/bin/docker run --rm "
            "--name qwen38-sglang \\\n  " + ENGINE + "'\n\n[Install]\nWantedBy=multi-user.target\n")
# systemd, as a file of state: what is enabled, what is active. Its answers are those of systemd 255, measured on
# throwaway units of the user manager (2026-11-30): is-enabled says the word, a start stops the lane it conflicts
# with, a restart while another lane is active or loading is refused.
SYSTEMCTL = r'''#!/bin/bash
echo "systemctl $*" >> "$CALLS"
verb="$1"; shift; u="${@: -1}"; quiet=0; prop=""
while [ $# -gt 0 ]; do case "$1" in --quiet) quiet=1 ;; -p) prop="$2"; shift ;; esac; shift; done
state(){ cat "$ST/active/$1" 2>/dev/null || echo inactive; }
others(){ local f n; for f in "$ST"/active/*; do n="${f##*/}"; [ -e "$f" ] && [ "$n" != "$u" ] && case " $LANES " in *" $n "*) echo "$n" ;; esac; done; return 0; }
case "$verb" in
  is-enabled) if [ -e "$ST/enabled/$u" ]; then w=enabled; elif [ -e "$UNITS/$u" ]; then w=disabled; else w=not-found; fi
              [ "$quiet" -eq 1 ] || echo "$w"; [ "$w" = enabled ] ;;
  is-active)  s="$(state "$u")"; [ "$quiet" -eq 1 ] || echo "$s"; [ "$s" = active ] ;;
  show)       case "$prop" in ActiveState) state "$u" ;; NRestarts) echo 0 ;; ExecMainStartTimestamp) echo "@$(date +%s)" ;;
                Result) cat "$ST/result/$u" 2>/dev/null || echo success ;; Restart) echo always ;;
                InactiveEnterTimestampMonotonic) if [ -e "$ST/stopped/$u" ]; then echo 127608705904; else echo 0; fi ;; esac; exit 0 ;;
  enable)     touch "$ST/enabled/$u" ;;
  disable)    rm -f "$ST/enabled/$u" ;;
  stop)       rm -f "$ST/active/$u" ;;
  start|restart)
    case " $LANES " in *" $u "*)
      if [ "$verb" = restart ] && [ -n "$(others)" ]; then
        echo "Failed to restart $u: Transaction order is cyclic. See system logs for details." >&2; exit 1; fi
      for n in $(others); do rm -f "$ST/active/$n"; done ;;
    esac
    echo active > "$ST/active/$u" ;;
  list-unit-files) exit 1 ;;
esac
'''


def snapshot(hf, repo, rev, name="model.safetensors"):
    """A checkpoint whole in the cache `hf` at `rev`: its index and its one shard."""
    snap = pathlib.Path(hf) / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    snap.mkdir(parents=True)
    (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": name}}))
    (snap / name).write_text("")
    (snap / "config.json").write_text("{}")


class Update:
    """One run of install.sh on an installed box. `enabled` and `active` are the units at boot and the units that
    serve ({unit: state} for another state than active); `stopped` the units that ran since the box started and were
    stopped ({unit: result} for another result than success), as systemd 255 says it of the reference box's lanes (read
    there on 2026-12-01); `record` the text-lane record (None: none was ever written); `units` the lanes' units on the
    box; `prepared` the text lanes whose image and checkpoint are here; `marked` whether a run was cut while it started
    the boot lane."""

    def __init__(self, enabled=(), active=(), record=SGL, units=(SGL, FLASH, FP4), prepared=("27b",), args=(),
                 env=None, installed="side-boot", opencode=None, launcher=True, stopped=(), marked=False):
        self.units = pathlib.Path(wall.units_dir())
        script = pathlib.Path(wall.walled(at=AFTER_SIDE_BOOT, after=True, units=str(self.units)))
        text = script.read_text()
        assert text.count(STEP_9) == 1, "install.sh no longer restarts its engine on that line"
        script.write_text(text.replace(STEP_9, STEP_9 + f'echo "{STARTED}"; exit 98\n', 1))
        repo = script.parent
        mem = repo / "meminfo"
        mem.write_text(MEMINFO)
        stubs, st = wall._tmp("no-boot-stubs-"), wall._tmp("no-boot-systemd-")
        self.st, self.calls_file = st, stubs / "calls"
        self.calls_file.touch()
        for f in REPO.iterdir():      # what install.sh reads beside itself
            if f.is_file() and not (repo / f.name).exists():
                shutil.copy2(f, repo / f.name)
        shutil.copytree(REPO / "dashboard", repo / "dashboard", dirs_exist_ok=True)
        # what the run calls writes down its call; an installer keeps its text past that, for what is read in it
        for f in repo.glob("install-*.sh"):
            body = f.read_text()
            f.write_text(f'#!/bin/bash\necho "{f.name} $*" >> "{self.calls_file}"\nexit 0\n' + body)
            f.chmod(0o755)
        for runs in ("dashboard/install-dashboard.sh", "dashboard/install-agent.sh", "prepare-lane.sh", "switch-model.sh"):
            (repo / runs).write_text(f'#!/bin/bash\necho "{runs} $*" >> "{self.calls_file}"\n')
            (repo / runs).chmod(0o755)
        for helper in ("patch-template.py", "patch-yarn.py", "patch-kv.py", "build-token-map.py"):
            (repo / helper).write_text("import sys\nsys.exit(0)\n")   # they read a checkpoint's own files
        self.home = wall._tmp("no-boot-home-")
        self.cfg = self.home / ".config" / "qwen38"
        self.cfg.mkdir(parents=True)
        (self.cfg / "api-key").write_text("k\n")
        hf = wall._tmp("no-boot-hf-")
        if "27b" in prepared:
            snapshot(hf, *STOCK)
            snapshot(hf, DRAFT2_REPO_PIN, DRAFT2_REV_PIN)
        if "flash" in prepared:
            snapshot(hf, *FLASH_CKPT)
        (self.units / "qwen38-keepalive.service").write_text(
            f"[Service]\nEnvironment=PROXY_BIND=127.0.0.1\nEnvironment=UPSTREAM=http://127.0.0.1:{PORT}\n")
        draft = (f"--speculative-draft-model-path {DRAFT2_REPO_PIN} --speculative-draft-model-revision {DRAFT2_REV_PIN} "
                 "--speculative-draft-model-quantization modelopt_fp4 --speculative-num-draft-tokens 16 ")
        for u in units:
            body = "[Unit]\nConflicts=" + " ".join(x for x in LANES if x != u) + "\n\n[Service]\nExecStart=/bin/true\n"
            if u == SGL:
                body = SGL_UNIT.format(hf=hf, repo=STOCK[0], rev=STOCK[1], draft=draft, ctx=1010000, port=PORT)
            elif u == FLASH:
                body = f"[Service]\nExecStart=/bin/bash {self.cfg}/launch-flash.sh\n"
            (self.units / u).write_text(body)
        if launcher:
            (self.cfg / "launch-flash.sh").write_text("exec /usr/bin/docker run --rm \\\n  " + ENGINE.format(
                hf=hf, repo=FLASH_CKPT[0], rev=FLASH_CKPT[1], draft="--max-running-requests 8 ", ctx=262144, port=PORT) + "\n")
        if record:
            (self.cfg / "text-lane").write_text(record + "\n")
        if installed:
            (self.cfg / "installed.json").write_text(json.dumps(
                {"schema": 1, "release": "v1.59.0", "commit": "0" * 40, "path": installed, "lane": "27b",
                 "box_since": "2026-11-20T09:00:00+00:00", "box_since_from": "api-key", "choices": {}}))
        if opencode:
            (self.cfg / "opencode.json").write_text(json.dumps(opencode))
            (self.home / ".config/opencode").mkdir(parents=True)
            (self.home / ".config/opencode/opencode.json").write_text(json.dumps(opencode))
        for d in ("enabled", "active", "stopped", "result"):
            (st / d).mkdir()
        for u in stopped:
            (st / "stopped" / u).touch()
            if isinstance(stopped, dict):
                (st / "result" / u).write_text(stopped[u] + "\n")
        if marked:
            (self.cfg / "install-starts").touch()
        for u in ("qwen38-keepalive.service", "qwen38-dashboard.service", *enabled):
            (st / "enabled" / u).touch()
        (st / "active" / "qwen38-keepalive.service").write_text("active\n")
        for u in active:
            (st / "active" / u).write_text((active[u] if isinstance(active, dict) else "active") + "\n")
        docker_root = wall._tmp("no-boot-docker-")
        for name, body in (
                ("nvidia-smi", 'case "$*" in *driver_version*) echo 595.99 ;; *memory.total*) echo "[N/A]" ;; '
                               '*addressing_mode*) echo ATS ;; *) echo "NVIDIA GB10" ;; esac\n'),
                ("uname", 'case "$1" in -m) echo aarch64 ;; *) exec /usr/bin/uname "$@" ;; esac\n'),
                ("docker", f'case "$1 $2" in "info "*) echo "{docker_root}"; exit 0 ;; "image inspect") exit 0 ;; '
                           '"inspect "*) exit 1 ;; esac\n'
                           'case "$*" in *nvidia-smi*) echo "GPU 0: NVIDIA GB10" ;; esac\nexit 0\n'),
                ("sudo", SAFE_SUDO), ("ss", "exit 0\n"), ("apt-get", "exit 1\n"),
                ("df", 'echo " Avail"; echo "  900G"\n')):       # not the disk the suite runs on
            (stubs / name).write_text(f'#!/bin/bash\necho "{name} $*" >> "{self.calls_file}"\n' + body)
            (stubs / name).chmod(0o755)
        (stubs / "systemctl").write_text(SYSTEMCTL)
        (stubs / "systemctl").chmod(0o755)
        run_env, _ = wall.fenced_env(home=self.home, first=str(stubs), QWEN38_HOST_PACKAGES_TRIED="1",
                                     QWEN38_MEMINFO=str(mem), SAFE_ROOT=str(pathlib.Path(wall._tmp("x")).parent),
                                     CALLS=str(self.calls_file), ST=str(st), UNITS=str(self.units),
                                     LANES=" ".join(LANES), **(env or {}))
        # opencode's step, half of a run's time, only where the test is about it
        args = (*args, *(() if opencode else ("--no-opencode",)))
        r = subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=run_env, cwd=wall.cwd(),
                           timeout=600, stdin=subprocess.DEVNULL, start_new_session=True)
        self.rc, self.out, self.calls = r.returncode, r.stdout + r.stderr, self.calls_file.read_text().splitlines()

    def lanes(self, kind):
        """The lanes enabled, or active, once the run is over."""
        return sorted(p.name for p in (self.st / kind).iterdir() if p.name in LANES)

    @property
    def acted(self):
        """What the run asked systemd to do to a lane."""
        return [c.split(" ", 1)[1] for c in self.calls if re.match(
            r"systemctl (enable|disable|start|stop|restart|try-restart|kill|mask) ", c) and c.split()[-1] in LANES]

    @property
    def downloads(self):
        return [" ".join(c.split()[:3]) for c in self.calls if re.match(r"docker (pull|run|build) ", c)
                and "nvidia-smi" not in c]

    @property
    def ended_beside(self):
        """The run ended whole on the path that starts nothing (its wall stands after that path's record)."""
        return self.rc == 97 and wall.WALL in self.out


class NoLaneAtBoot(unittest.TestCase):
    """Nothing is enabled, started or fetched, the rest of the box is brought up to date, and the end says how to
    load a lane."""

    def beside(self, u):
        self.assertTrue(u.ended_beside, u.out[-3000:])
        self.assertNotIn(STARTED, u.out)
        self.assertNotIn("Install failed", u.out)
        self.assertEqual(u.acted, [], "the run asked systemd to act on a lane")

    def test_it_stays_so_and_the_rest_is_brought_up_to_date(self):
        u = Update()
        self.beside(u)
        self.assertEqual((u.lanes("enabled"), u.lanes("active")), ([], []))
        self.assertIn("No lane starts at boot on this box: this run brings its lanes up to date, starts none of them and "
                      "gives the boot\nto none. Load the lane you want from the cockpit.", u.out)
        # the units at this release's pins, the proxy, the cockpit, the other lanes' units
        self.assertIn(re.search(r'^IMAGE="\$\{IMAGE:-([^}]+)\}"', TEXT, re.M).group(1), (u.units / SGL).read_text())
        self.assertIn("systemctl restart qwen38-keepalive.service", u.calls)
        self.assertIn("dashboard/install-dashboard.sh ", u.calls)
        for lane in ("image", "kolibri", "inkling"):
            self.assertIn(f"install-{lane}.sh --units-only", u.calls)
        self.assertEqual(json.loads((u.cfg / "installed.json").read_text())["path"], "side-boot")
        self.assertEqual((u.cfg / "text-lane").read_text(), SGL + "\n")
        # and its end
        self.assertIn("Done: the text lane is up to date; no lane starts at boot on this box, and this run started none", u.out)
        self.assertIn("  text lane : installed as qwen38-sglang.service, not enabled at boot", u.out)
        self.assertIn("  load one  : Load on a lane in the cockpit's Lanes view, or ./switch-model.sh <target> and the "
                      "command it prints: it starts at boot from then on", u.out)
        self.assertIn("  for now   : sudo systemctl start <its unit> starts a lane that is ready, and leaves the boot as it is", u.out)

    def test_weights_deleted_from_library_are_not_fetched_again(self):
        u = Update(prepared=())
        self.beside(u)
        self.assertEqual(u.downloads, [], "an update fetched a lane nobody asked for")
        self.assertIn("NOTE: the 27B lane is not prepared on this box: its units only, none of its downloads, and this run "
                      "starts nothing.", u.out)
        self.assertIn("Done: the 27B lane is not prepared on this box, so it got its units only, none of its downloads", u.out)
        self.assertIn("  no lane starts at boot on this box, and this run started none", u.out)
        self.assertIn("  load one  : Load on a lane", u.out)
        self.assertNotIn("the  lane", u.out)

    def test_a_lane_started_by_hand_goes_on_serving(self):
        for active, name in (((FP4,), "Qwen3.8 Flash-Next FP4-Local"), ((FLASH,), "Qwen3.8 Flash-Next"), ((SGL,), "Qwen3.8 27B"),
                             ({FP4: "activating"}, "Qwen3.8 Flash-Next FP4-Local")):
            with self.subTest(active=active):
                u = Update(active=active)
                self.beside(u)
                self.assertEqual((u.lanes("enabled"), u.lanes("active")), ([], sorted(active)))
                self.assertIn(f"to none. The {name} lane, started by hand, goes on serving. Load the lane", u.out)
                self.assertIn(f"no lane starts at boot on this box, and the {name} lane goes on serving", u.out)
                self.assertIn(f"  the {name} lane serves what it started with: what this run changed in it comes at its "
                              "next start", u.out)

    def test_the_text_lane_brought_up_to_date_is_the_one_noted(self):
        u = Update(record=FLASH, prepared=("27b", "flash"))
        self.beside(u)
        self.assertIn("Keeping the installed target model: flash", u.out)
        self.assertIn("  text lane : installed as qwen38-flash.service, not enabled at boot", u.out)

    def test_a_first_start_put_off_then_taken_off_the_boot(self):
        # --no-start enables its lane at boot: a box that has none since had it taken away
        u = Update(installed="no-start")
        self.beside(u)
        self.assertEqual(u.lanes("enabled"), [])

    def test_no_start_gives_the_boot_to_none_either(self):
        u = Update(args=("--no-start",))
        self.beside(u)
        self.assertEqual(u.lanes("enabled"), [])

    def test_the_lane_named_is_fetched_now_and_not_started(self):
        u = Update(prepared=(), args=("--with-27b",))
        self.beside(u)
        self.assertNotIn("docker pull", " ".join(u.downloads), "this docker has the image, named by its digest")
        self.assertTrue([c for c in u.calls if c.startswith("docker run") and STOCK[0] in c], "its checkpoint was not fetched")
        u = Update(args=("--with-image",))
        self.beside(u)
        self.assertIn("install-image.sh --no-smoke", u.calls)

    def test_left_out_by_its_flag_it_is_left_out(self):
        u = Update(args=("--no-27b",))
        self.beside(u)
        self.assertNotIn("--no-27b leaves nothing out of it", u.out)
        self.assertIn("NOTE: the 27B lane is left out (--no-27b): its units only", u.out)

    def test_opencode_s_default_stays_on_the_lane_it_names(self):
        # the last lane loaded, which somebody may have started again by hand
        was = {"model": "inkling/inkling-2-mini", "small_model": "inkling/inkling-2-mini", "provider": {}}
        u = Update(units=(SGL, FLASH, FP4, "qwen38-inkling.service"), opencode=was)
        self.beside(u)
        got = json.loads((u.cfg / "opencode.json").read_text())
        self.assertEqual((got["model"], got["small_model"]), ("inkling/inkling-2-mini",) * 2)
        self.assertEqual(u.lanes("enabled"), [])
        self.assertNotIn("Inkling 2 Mini lane stays this box's serving lane", u.out)
        for model in ("qwen38/qwen3.8-27b", "somebody/else"):
            with self.subTest(model=model):
                u = Update(opencode={"model": model, "provider": {}})
                self.beside(u)
                self.assertEqual(json.loads((u.cfg / "opencode.json").read_text())["model"], "qwen38/qwen3.8-27b")

    def test_the_plan_says_so_and_changes_nothing(self):
        u = Update(args=("--plan",))
        self.assertEqual(u.rc, 0, u.out[-2000:])
        self.assertIn("No lane starts at boot on this box", u.out)
        self.assertEqual((u.acted, u.downloads), ([], []))


class WhatAsksForALaneStillGetsIt(unittest.TestCase):
    """A run that asks for a lane to serve, a new box, and one whose install was cut: the text lane is enabled and
    started, as before."""

    def starts(self, u, lane=SGL):
        self.assertIn(STARTED, u.out, u.out[-3000:])
        self.assertEqual(u.lanes("enabled"), [lane])
        self.assertEqual(u.lanes("active"), [lane])

    def test_an_explicit_target(self):
        self.starts(Update(env={"MODEL_CHOICE": "stock"}))
        self.starts(Update(env={"MODEL_CHOICE": "flash"}, prepared=("27b", "flash")), FLASH)

    def test_recommended(self):
        self.starts(Update(args=("--recommended",)))

    def test_the_gpu_is_taken_back_from_a_side_lane_that_serves(self):
        # a restart of the text lane is refused there ("Transaction order is cyclic"): the run died at step 9, its
        # lane enabled at boot and the side lane still serving
        for how in ({"env": {"MODEL_CHOICE": "stock"}}, {"args": ("--recommended",)}):
            with self.subTest(how):
                u = Update(enabled=(FP4,), active=(FP4,), **how)
                self.assertNotIn("Install failed", u.out)
                self.starts(u)

    def test_a_new_box(self):
        u = Update(units=(), record=None, installed=None, prepared=(), launcher=False)
        self.starts(u)
        self.assertTrue([c for c in u.calls if c.startswith("docker run") and STOCK[0] in c], "a new box fetches its lane")

    def test_an_install_cut_before_its_unit_was_enabled(self):
        # the unit is there, systemd calls it disabled, and no lane was ever given the boot (no record)
        u = Update(record=None, installed=None)
        self.starts(u)
        self.assertNotIn("No lane starts at boot", u.out)

    def test_an_install_cut_before_its_own_unit_is_no_flash_box(self):
        # the unit of the flash lane, put in beside the 27B at step 6 and never loaded, is all it left
        u = Update(record=None, installed=None, units=(FLASH,), prepared=())
        self.starts(u)
        fetched = [c for c in u.calls if c.startswith("docker run") and "ckpt-fetch.py" in c]
        self.assertTrue([c for c in fetched if STOCK[0] in c], fetched)
        self.assertEqual([c for c in fetched if FLASH_CKPT[0] in c], [], "152 GB nobody asked for")
        # and a flash box is still one: no record from before v1.30, its lane able to serve
        self.starts(Update(record=None, installed=None, units=(FLASH,), prepared=("flash",)), FLASH)

    def test_a_systemd_that_does_not_answer_is_not_a_choice(self):
        with_no_word = SYSTEMCTL.replace('[ "$quiet" -eq 1 ] || echo "$w"; [ "$w" = enabled ] ;;', "exit 1 ;;")
        self.assertNotEqual(with_no_word, SYSTEMCTL)
        self.addCleanup(globals().__setitem__, "SYSTEMCTL", SYSTEMCTL)
        globals()["SYSTEMCTL"] = with_no_word
        self.starts(Update())

    def test_the_box_s_own_lane(self):
        # at boot and serving, as a box usually is; at boot and stopped
        self.starts(Update(enabled=(SGL,), active=(SGL,)))
        self.starts(Update(enabled=(SGL,)))
        self.starts(Update(enabled=(FLASH,), active=(FLASH,), record=FLASH, prepared=("27b", "flash")), FLASH)


class ALaneServesThatIsNotTheBootLane(unittest.TestCase):
    """Started by hand over the boot lane: an update neither stops it nor dies on it, and the boot stays as it was."""

    def beside(self, u):
        self.assertTrue(u.ended_beside, u.out[-3000:])
        self.assertEqual(u.acted, [])
        self.assertNotIn("Install failed", u.out)

    def test_it_goes_on_serving(self):
        for boot, served, name in ((SGL, FP4, "Qwen3.8 Flash-Next FP4-Local"), (SGL, FLASH, "Qwen3.8 Flash-Next"),
                                   (FLASH, SGL, "Qwen3.8 27B")):
            with self.subTest(boot=boot, served=served):
                u = Update(enabled=(boot,), active=(served,), record=boot, prepared=("27b", "flash"))
                self.beside(u)
                self.assertEqual((u.lanes("enabled"), u.lanes("active")), ([boot], [served]))
                self.assertIn(f"The {name} lane serves and is not this box's boot lane: this run brings the lanes up to date "
                              "beside it,\nwithout stopping it or starting another.", u.out)
                self.assertIn(f"Done: the text lane is up to date; the {name} lane goes on serving", u.out)
                self.assertIn(f"  text lane : installed as {boot}, enabled at boot as before, not started", u.out)
                self.assertNotIn("for now   :", u.out)

    def test_nor_is_the_boot_lane_s_checkpoint_fetched_beside_it(self):
        u = Update(enabled=(SGL,), active=(FP4,), prepared=())
        self.beside(u)
        self.assertEqual(u.downloads, [])

    def test_beside_a_side_lane_at_boot_nothing_changes(self):
        u = Update(enabled=(FP4,), active=(SGL,))
        self.beside(u)
        self.assertEqual((u.lanes("enabled"), u.lanes("active")), ([FP4], [SGL]))
        self.assertIn("The Qwen3.8 Flash-Next FP4-Local lane is this box's boot lane", u.out)

    def test_no_start_stops_before_it_as_it_did(self):
        u = Update(enabled=(SGL,), active=(FP4,), args=("--no-start",))
        self.assertEqual(u.rc, 0, u.out[-2000:])
        self.assertEqual((u.lanes("enabled"), u.lanes("active")), ([SGL], [FP4]))
        self.assertIn("Done (service installed and enabled at boot", u.out)


class ABootLaneStoppedByHand(unittest.TestCase):
    """The box's own lane, stopped by a person to free the memory: an update loaded its 90 GB again (2026-12-01)."""

    def test_it_stays_stopped_and_the_rest_is_brought_up_to_date(self):
        for boot, name in ((SGL, "Qwen3.8 27B"), (FLASH, "Qwen3.8 Flash-Next")):
            with self.subTest(boot=boot):
                u = Update(enabled=(boot,), stopped=(boot,), record=boot, prepared=("27b", "flash"))
                self.assertTrue(u.ended_beside, u.out[-3000:])
                self.assertEqual(u.acted, [], "the run asked systemd to act on a lane")
                self.assertEqual((u.lanes("enabled"), u.lanes("active")), ([boot], []))
                self.assertIn(f"The {name} lane, this box's boot lane, is stopped: this run brings the lanes up to date and "
                              "starts none of them.\nIt still starts with the box.", u.out)
                self.assertIn(f"Done: the text lane is up to date; the {name} lane was stopped before this run, and stays "
                              "stopped", u.out)
                self.assertIn(f"  text lane : installed as {boot}, enabled at boot as before, not started", u.out)
                self.assertIn(f"  start it  : Load on its card in the cockpit's Lanes view, or sudo systemctl start {boot}",
                              u.out)
                self.assertIn("systemctl restart qwen38-keepalive.service", u.calls)
                self.assertIn("dashboard/install-dashboard.sh ", u.calls)
                self.assertFalse((u.cfg / "install-starts").exists())

    def test_its_weights_deleted_meanwhile_are_not_fetched(self):
        u = Update(enabled=(SGL,), stopped=(SGL,), prepared=())
        self.assertTrue(u.ended_beside, u.out[-3000:])
        self.assertEqual((u.acted, u.downloads), ([], []))
        # and its way back is its Load alone: a start by hand pulled its image with no check of the room, or died
        self.assertIn("  back to it: Load it from the cockpit's Lanes view", u.out)
        self.assertNotIn(f"systemctl start {SGL}", u.out)

    def test_what_asks_for_it_starts_it(self):
        for how in ({"env": {"MODEL_CHOICE": "stock"}}, {"args": ("--recommended",)}, {"env": {"RESTART_ENGINE": "1"}}):
            with self.subTest(how):
                u = Update(enabled=(SGL,), stopped=(SGL,), **how)
                self.assertIn(STARTED, u.out, u.out[-3000:])
                self.assertEqual((u.lanes("enabled"), u.lanes("active")), ([SGL], [SGL]))

    def test_a_run_cut_between_its_stop_and_its_start_is_no_choice(self):
        u = Update(enabled=(SGL,), stopped=(SGL,), marked=True)
        self.assertIn(STARTED, u.out, u.out[-3000:])
        self.assertEqual(u.lanes("active"), [SGL])
        self.assertTrue((u.cfg / "install-starts").exists(), "the mark stays until the lane answers")

    def test_the_mark_is_there_from_a_stop_until_the_lane_answers_again(self):
        """Left until the run ended whole, it made the next one load a lane a person had stopped meanwhile (review of
        v1.60.0): a run cut once the lane served again, by the other lanes' proofs or a proxy that did not come."""
        mark, gone, stop = ': > "$CONFIG_DIR/install-starts"', 'rm -f "$CONFIG_DIR/install-starts"', 'sudo systemctl stop "$UNIT_NAME"'
        stops = [m.start() for m in re.finditer(re.escape(stop), TEXT)]
        # every stop of the boot lane but Bolt's first load, which gives the boot to Bolt first
        bolt = range(TEXT.index("bolt_first_load() {"), TEXT.index("\n}\n", TEXT.index("bolt_first_load() {")))
        stops = [at for at in stops if at not in bolt]
        self.assertEqual(len(stops), 2)
        for at in stops:
            before = TEXT[:TEXT.rindex("\n", 0, at)]
            self.assertTrue(before.endswith(mark), before[-120:])
        smoke = TEXT.index('[ "$SMOKE" = "OK" ] || die')
        again = TEXT.index('prove_text_lane "$UNIT_NAME" "$SMOKE_MODEL"')
        ends = [m.start() for m in re.finditer(re.escape(gone), TEXT)]
        self.assertEqual(len(ends), 3)
        beside, first, second = ends
        self.assertTrue(stops[0] < smoke < first < stops[1] < again < second, (stops, smoke, ends, again))
        self.assertEqual(TEXT[smoke:first].count("\n"), 1)
        self.assertIn(f'  [ -n "$SECONDARY" ] || {gone}\n  record_install side-boot\n', TEXT)

    def test_a_lane_that_failed_is_started_again(self):
        for how in ({"active": {SGL: "failed"}, "stopped": (SGL,)}, {"stopped": {SGL: "exit-code"}},
                    {"active": {SGL: "failed"}, "stopped": {SGL: "exit-code"}}, {"active": {SGL: "failed"}, "stopped": {SGL: "start-limit-hit"}}):
            with self.subTest(how):
                u = Update(enabled=(SGL,), **how)
                self.assertIn(STARTED, u.out, u.out[-3000:])
                self.assertNotIn("is stopped: this run", u.out)

    def test_one_stopped_before_its_engine_ran_stays_stopped(self):
        # its preflight waits for the GPU's memory, held by what its owner stopped it for: systemd says it failed, by a signal
        u = Update(enabled=(SGL,), active={SGL: "failed"}, stopped={SGL: "signal"})
        self.assertTrue(u.ended_beside, u.out[-3000:])
        self.assertEqual(u.acted, [], "the run asked systemd to act on a lane")

    def test_beside_another_lane_that_serves_the_other_rule_stands(self):
        u = Update(enabled=(SGL,), stopped=(SGL,), active=(FP4,))
        self.assertTrue(u.ended_beside, u.out[-3000:])
        self.assertEqual((u.acted, u.lanes("active")), ([], [FP4]))
        self.assertIn("The Qwen3.8 Flash-Next FP4-Local lane serves and is not this box's boot lane", u.out)
        self.assertNotIn("is stopped: this run", u.out)

    def test_no_start_and_the_plan_say_as_they_did(self):
        u = Update(enabled=(SGL,), stopped=(SGL,), args=("--no-start",))
        self.assertEqual(u.rc, 0, u.out[-2000:])
        self.assertIn("Done (service installed and enabled at boot", u.out)
        u = Update(enabled=(SGL,), stopped=(SGL,), args=("--plan",))
        self.assertEqual((u.rc, u.acted, u.downloads), (0, [], []), u.out[-2000:])
        self.assertIn("The Qwen3.8 27B lane, this box's boot lane, is stopped", u.out)


class WhatSystemdSaysOfALaneAtRest(unittest.TestCase):
    """lanes.sh's lane_stopped, on what systemd 255 says of a unit (throwaway units of the user manager, 2026-12-01): stopped
    while its start step ran, it is failed, with a signal's result; a start step killed by anything else starts again."""

    def stopped(self, *states, result="success", restart="always", at="127608705904"):
        with tempfile.TemporaryDirectory() as t:
            fake = pathlib.Path(t) / "systemctl"
            fake.write_text(f"""#!/bin/bash
case "$*" in
  *ActiveState*) set -- {' '.join(states)}; n=$(cat {t}/n 2>/dev/null || echo 0); echo $((n + 1)) > {t}/n
                 [ "$n" -lt $# ] && shift "$n" || shift $(($# - 1)); echo "$1" ;;
  *Result*) echo {result} ;; *-p\ Restart\ *) echo {restart} ;; *InactiveEnter*) echo {at} ;; esac
""")
            fake.chmod(0o755)
            return subprocess.run(["bash", "-c", f'sleep(){{ :; }}; . "{REPO}/lanes.sh"; lane_stopped qwen38-sglang.service'],
                                  env={**os.environ, "PATH": f"{t}:{os.environ['PATH']}"}).returncode == 0

    def test_each(self):
        for want, states, how in (
                (True, ["inactive"], {}), (False, ["inactive"], {"at": "0"}), (False, ["inactive"], {"result": "exit-code"}),
                (True, ["failed"], {"result": "signal"}), (True, ["failed"], {"result": "timeout"}),
                (False, ["failed"], {"result": "signal", "restart": "on-failure"}), (False, ["failed"], {"result": "exit-code"}),
                (False, ["failed"], {"result": "start-limit-hit"}), (False, ["activating"], {"result": "signal"}),
                (False, ["active"], {}), (True, ["deactivating", "deactivating", "inactive"], {}),
                (False, ["deactivating", "activating"], {}), (False, ["deactivating"], {})):
            with self.subTest(states=states, **how):
                self.assertEqual(self.stopped(*states, **how), want)


class AnUninstallTakesTheRecordWithTheUnits(unittest.TestCase):
    """The config is kept unless --yes: with the record of the lane at boot in it, a new install cut before its unit
    was enabled would have passed for a box whose boot lane somebody took away."""
    RECORD = ("text-lane", "lane-before-image", "lane-before-video", "lane-before-kolibri")

    def left(self, sudo_ok):
        box = Box(units=(SGL, "qwen38-flash.service"), sudo_ok=sudo_ok)
        cfg = box.home / ".config/qwen38"
        for name in self.RECORD:
            (cfg / name).write_text(SGL + "\n")
        rc, out, _ = box.run()
        self.assertEqual(rc, 0, out)
        self.assertTrue((cfg / "api-key").exists(), "the config is kept")
        return [name for name in self.RECORD if (cfg / name).exists()]

    def test_it_goes_with_them_and_stays_with_them(self):
        self.assertEqual(self.left(sudo_ok=True), [])
        self.assertEqual(self.left(sudo_ok=False), list(self.RECORD), "the units stayed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
