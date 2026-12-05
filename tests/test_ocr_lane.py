#!/usr/bin/env python3
"""The OvisOCR3 lane's unit and installer (install-ocr.sh, qwen38-ocr.service.template, v1.62): the unit is rendered by the
installer as written (--stage, in a throwaway home, with no sudo and no docker), and its ExecStart is run here in pieces,
with stand-ins for the front, the engine and the box's memory.

What it holds to: the pinned image, model and code; both halves on 127.0.0.1 alone; a lane beside every lane (no
Conflicts=); a head that refuses the start, in the words the cockpit reads, when the model, the PDF reader or the room is
missing; two halves that end together; and an update that sees what a new unit of it would lack."""
import hashlib
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dashboard"))
import lifecycle as lc  # noqa: E402

INSTALLER = REPO / "install-ocr.sh"
PINS = dict(re.findall(r'^(OCR_[A-Z_]+)="?([^"\n]*)"?$', INSTALLER.read_text(), re.M))
FILES = re.findall(r'^  "([^"=]+)=[0-9a-f]{40,64}:\d+"$', INSTALLER.read_text(), re.M)


class Staged(unittest.TestCase):
    def setUp(self):
        self.t = pathlib.Path(tempfile.mkdtemp(prefix="ocr-lane-"))
        self.addCleanup(shutil.rmtree, self.t, True)
        self.home, self.units, self.hf, self.out = self.t / "home", self.t / "units", self.t / "hf", self.t / "stage.service"
        (self.home / ".config" / "qwen38").mkdir(parents=True)
        self.units.mkdir()

    def stage(self, **env):
        r = subprocess.run(["bash", str(INSTALLER), "--stage", str(self.out)], capture_output=True, text=True, timeout=120,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(self.home), "LANES_UNIT_DIR": str(self.units),
                                "HF_CACHE": str(self.hf), **env})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return self.out.read_text()

    def snap(self):
        return self.hf / "hub" / "models--ATH-MaaS--OvisOCR3" / "snapshots" / PINS["OCR_REV"]

    def pdf_lib(self, unit):
        return pathlib.Path(re.search(r"--pdf-lib (\S+)", unit).group(1))

    def head(self, unit):
        """The ExecStart's checks, up to the front's start, as systemd hands them to bash."""
        body = re.search(r"ExecStart=/bin/bash -c '(.*?)/usr/bin/python3 -I -B ", unit, re.S).group(1)
        return body.replace("\\\n", " ").replace("/proc/meminfo", str(self.t / "meminfo"))

    def meminfo(self, gib):
        (self.t / "meminfo").write_text(f"MemTotal:       127535932 kB\nMemAvailable:   {int(gib * 1048576)} kB\n")

    def systemctl(self, n=0):
        return f'systemctl(){{ case "$*" in "show -p NRestarts --value qwen38-ocr.service") echo {n} ;; *) return 3 ;; esac; }}; '

    def whole(self, unit):
        """Every file the head checks, and the PDF reader."""
        self.snap().mkdir(parents=True, exist_ok=True)
        for f in FILES:
            (self.snap() / f).parent.mkdir(parents=True, exist_ok=True)
            (self.snap() / f).write_text("x")
        lib = self.pdf_lib(unit) / "pypdfium2"
        lib.mkdir(parents=True, exist_ok=True)
        (lib / "__init__.py").write_text("")


class TheUnit(Staged):
    def test_it_runs_the_pinned_image_model_and_code_on_loopback_beside_every_lane(self):
        unit = self.stage()
        self.assertEqual(unit.count(PINS["OCR_IMAGE"]), 2, "the engine and the drawing containers run the one image")
        self.assertIn(f"--model-path /root/.cache/huggingface/hub/models--ATH-MaaS--OvisOCR3/snapshots/{PINS['OCR_REV']}", unit)
        self.assertIn(f"--model-id {self.snap()} --revision {PINS['OCR_REV']}", unit)
        self.assertIn("--host 127.0.0.1 --port 30032 --engine http://127.0.0.1:30034", unit)
        self.assertIn("--host 127.0.0.1 --port 30034", unit)
        self.assertNotRegex(unit, r"--host 0\.0\.0\.0|--api-key")
        self.assertNotRegex(unit, r"(?m)^Conflicts=")
        self.assertIn("--sleep-on-idle", unit)
        # without it, SGLang 1.0.0 fits the model's linear-attention states to about half of the memory left: tens of GiB alone
        self.assertIn("--max-running-requests 8 --disable-radix-cache", unit)
        self.assertIn(f"--mem-fraction-static {PINS['OCR_FRACTION']} --max-total-tokens {PINS['OCR_TOKENS']}", unit)
        # the model's own folder of the cache alone, read-only: the cache's root holds the account's token
        self.assertIn(f"source={self.hf}/hub/models--ATH-MaaS--OvisOCR3,target=/root/.cache/huggingface/hub/models--ATH-MaaS--OvisOCR3,readonly",
                      unit)
        self.assertNotIn(f"-v {self.hf}:/root/.cache/huggingface ", unit.split("ExecStart=", 1)[1])
        code = re.search(r"/usr/bin/python3 -I -B (\S+)/ocr-server\.py", unit).group(1)
        self.assertTrue(code.startswith(str(self.home / ".config/qwen38/ocr/")), code)
        # nothing systemd would read as its own: a variable in braces, or a specifier
        start = unit.split("ExecStart=", 1)[1].split("\nExecStopPost=", 1)[0]
        self.assertNotIn("${", start)
        self.assertNotIn("%", start)
        self.assertEqual(re.findall(r"__[A-Z][A-Z0-9_]*__", unit), [])

    def test_its_ports_an_override_and_the_ones_the_unit_in_place_says(self):
        self.assertIn("--port 30040 --engine http://127.0.0.1:30044", self.stage(OCR_PORT="30040", OCR_ENGINE_PORT="30044"))
        (self.units / "qwen38-ocr.service").write_text(self.out.read_text())
        unit = self.stage()
        self.assertIn("--port 30040 --engine http://127.0.0.1:30044", unit, "the ports of the unit in place were not kept")
        self.assertIn("--host 127.0.0.1 --port 30044 & engine=$!", unit.replace("\\\n", " ").replace("  ", " "))
        r = subprocess.run(["bash", str(INSTALLER), "--stage", str(self.out)], capture_output=True, text=True, timeout=60,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(self.home), "LANES_UNIT_DIR": str(self.units),
                                "HF_CACHE": str(self.hf), "OCR_PORT": "30044"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("the front and the engine need a port each", r.stderr)


class ItsHead(Staged):
    """Each refusal leaves the unit failed (78, which RestartPreventExitStatus holds) with a line the cockpit reads."""

    def test_the_model_the_reader_and_the_room_or_a_line_the_cockpit_reads(self):
        unit = self.stage()
        self.assertIn("RestartPreventExitStatus=78", unit)
        head = self.head(unit)
        run = lambda: subprocess.run(["bash", "-c", self.systemctl() + "sleep(){ :; }; " + head + " exit 0"], capture_output=True, text=True)
        self.meminfo(64)
        r = run()
        self.assertEqual(r.returncode, 78, r.stderr)
        said = lc.parse_preflight(r.stderr.splitlines())
        self.assertEqual(said["verdict"], "lacks its model", r.stderr)
        self.whole(unit)
        self.assertEqual(run().returncode, 0)
        (self.pdf_lib(unit) / "pypdfium2" / "__init__.py").unlink()
        r = run()
        self.assertEqual((r.returncode, lc.parse_preflight(r.stderr.splitlines())["verdict"]), (78, "lacks its files"), r.stderr)
        self.assertIn("./install-ocr.sh --prepare", r.stderr)
        self.whole(unit)
        room, again = int(PINS["OCR_ROOM_GIB"]), int(PINS["OCR_AGAIN_GIB"])
        for gib, n, rc in ((room, 0, 0), (room - 0.1, 0, 78), (again, 2, 0), (again - 0.1, 2, 78)):
            self.meminfo(gib)
            r = subprocess.run(["bash", "-c", self.systemctl(n) + "sleep(){ :; }; " + head + " exit 0"], capture_output=True, text=True)
            self.assertEqual(r.returncode, rc, (gib, n, r.stderr))
            if rc:
                self.assertEqual(lc.parse_preflight(r.stderr.splitlines())["verdict"], "lacks room", r.stderr)

    def test_it_does_not_start_beside_a_lane_that_leaves_the_box_too_little_unless_that_lane_stopped_for_it(self):
        """As the Clipstral lane's head (decision 1662): beside a lane that leaves the box 6.9 to 13.5 GiB at its lowest, or while
        the box boots one whose share is fixed, it does not start; one stopped since the box booted, as its Load in its turn
        stops it, is no longer on its way, and it starts."""
        unit = self.stage()
        self.whole(unit)
        self.meminfo(64)
        kolibri = self.t / "kolibri"
        head = self.head(unit).replace("/etc/systemd/system/qwen38-kolibri.service", str(kolibri))
        flash, vl, kol, stock, q4 = ("qwen38-flash.service", "qwen38-nemotron-super.service", "qwen38-kolibri.service", "qwen38-sglang.service",
                                     "qwen38-qwen4-35b.service")

        def starts(states, enabled=(), since=(), n=0):
            """states: each unit's ActiveState; enabled: the units enabled at boot; since: those that were up since the box booted."""
            fake = ('systemctl(){ case "$*" in "show -p NRestarts --value qwen38-ocr.service") echo %d ;; '
                    '"show -p ActiveState --value "*) case "$5" in %s *) echo inactive ;; esac ;; '
                    '"-q is-enabled "*) case "$3" in %s) return 0 ;; *) return 1 ;; esac ;; '
                    '"show -p ActiveEnterTimestampMonotonic --value "*) case "$5" in %s) echo 81234567 ;; *) echo 0 ;; esac ;; '
                    '*) return 3 ;; esac; }; ') % (n, " ".join(f"{u}) echo {s} ;;" for u, s in states.items()),
                                                    "|".join(enabled) or "none", "|".join(since) or "none")
            r = subprocess.run(["bash", "-c", fake + "sleep(){ :; }; " + head + " exit 0"], capture_output=True, text=True)
            return r.returncode, r.stderr
        kolibri.write_text("  --gpu-memory-utilization 0.80 --max-num-seqs 16 \\\n")
        holds = int(PINS["OCR_HOLDS_GIB"])
        for states, enabled, since, of in (({flash: "active"}, (), (), flash), ({vl: "active"}, (vl,), (vl,), vl),
                                            ({kol: "active"}, (kol,), (kol,), kol), ({vl: "inactive"}, (vl,), (), vl),
                                            ({vl: "activating"}, (vl,), (), vl), ({kol: "reloading"}, (kol,), (kol,), kol),
                                            ({q4: "active"}, (q4,), (q4,), q4), ({q4: "inactive"}, (q4,), (), q4)):
            rc, said = starts(states, enabled, since)
            self.assertEqual(rc, 78, (states, enabled, since, said))
            self.assertIn(f"preflight: qwen38-ocr.service lacks room: {of} leaves the box 6.9 to 13.5 GiB at its lowest, and this lane "
                          f"holds {holds}: ", said)
            self.assertEqual(lc.parse_preflight(said.splitlines())["verdict"], "lacks room", said)
        # stopped since the box booted (its Load in its turn), failed for good, the flash lane on its way (it sizes itself by what
        # is left), another lane, Kolibri-1 in NVFP4, a start of systemd's own after a death (the room it asks alone)
        for states, enabled, since, n in (({vl: "inactive"}, (vl,), (vl,), 0), ({vl: "failed"}, (vl,), (), 0),
                                          ({flash: "inactive"}, (flash,), (), 0), ({flash: "activating"}, (flash,), (), 0),
                                          ({stock: "active"}, (stock,), (stock,), 0), ({flash: "active"}, (), (), 2)):
            self.assertEqual(starts(states, enabled, since, n)[0], 0, (states, enabled, since, n))
        kolibri.write_text("  --gpu-memory-utilization 0.55 --max-num-seqs 16 \\\n")
        self.assertEqual(starts({kol: "active"}, (kol,), (kol,))[0], 0)
        # what the lane holds, said by its unit, its restart's room and the cockpit alike
        self.assertEqual(int(PINS["OCR_AGAIN_GIB"]), holds + 3)
        page = re.search(r"BESIDE_HOLDS_GIB = \{[^}]*\[OCR_UNIT\]: (\d+)\}", (REPO / "dashboard/static/js/base.js").read_text())
        self.assertEqual(int(page.group(1)), holds)
        room = re.search(r"BESIDE_ROOM_GIB = \{[^}]*\[OCR_UNIT\]: (\d+)\}", (REPO / "dashboard/static/js/base.js").read_text())
        self.assertEqual(int(room.group(1)), int(PINS["OCR_ROOM_GIB"]))

    def test_the_guard_of_a_dead_engines_memory_runs_first_beside(self):
        unit = self.stage()
        pre = [ln for ln in unit.splitlines() if ln.startswith("ExecStartPre=")]
        self.assertEqual(pre, ["ExecStartPre=-/usr/bin/docker rm -f qwen38-ocr",
                               "ExecStartPre=-/bin/bash -c '/usr/bin/docker ps -aq --filter name=qwen38-ocr-pages- | xargs -r /usr/bin/docker rm -f'",
                               f"ExecStartPre=/bin/bash {self.home}/.config/qwen38/engine-preflight.sh qwen38-ocr.service beside"])

    def test_the_unit_removes_any_drawing_container_left_behind(self):
        """ExecStartPre and ExecStopPost take every qwen38-ocr-pages-* container away, in the form of the lines already
        there (docker by its path, a - in front): a front that ended hard leaves 3 GiB and four cores each behind."""
        unit = self.stage()
        line = "/bin/bash -c '/usr/bin/docker ps -aq --filter name=qwen38-ocr-pages- | xargs -r /usr/bin/docker rm -f'"
        pre = [ln for ln in unit.splitlines() if ln.startswith("ExecStartPre=")]
        post = [ln for ln in unit.splitlines() if ln.startswith("ExecStopPost=")]
        self.assertIn("ExecStartPre=-" + line, pre, "ExecStartPre does not remove the drawing containers")
        self.assertEqual(post, ["ExecStopPost=-/usr/bin/docker stop -t 15 qwen38-ocr", "ExecStopPost=-" + line],
                         "ExecStopPost does not remove the drawing containers")


class ItsTwoHalves(Staged):
    """The front and the engine in the background of one shell, which waits for the first to end: the other is stopped then, and
    the unit fails, for systemd to start both again."""

    def run_halves(self, ends):
        unit = self.stage()
        self.whole(unit)
        self.meminfo(64)
        bin_ = self.t / "bin"
        bin_.mkdir(exist_ok=True)
        log = self.t / "calls"
        # the front lives until it is killed, or ends at once; docker run is the engine, alive or ended; docker stop is said
        (bin_ / "python3").write_text(f'#!/bin/bash\necho "front $*" >> {log}\n' + ("exit 3\n" if ends == "front" else "exec sleep 30\n"))
        # docker stop ends the engine's docker run, as the real one does when the container stops
        (bin_ / "docker").write_text(f'#!/bin/bash\necho "docker $1" >> {log}\ncase "$1" in run) '
                                     + ("exit 137 ;;" if ends == "engine" else f"echo $$ > {self.t}/engine.pid; exec sleep 30 ;;")
                                     + f' stop) [ -f {self.t}/engine.pid ] && kill "$(cat {self.t}/engine.pid)" ;; esac\nexit 0\n')
        for f in ("python3", "docker"):
            (bin_ / f).chmod(0o755)
        body = re.search(r"ExecStart=/bin/bash -c '(.*)'\nExecStopPost=", unit, re.S).group(1).replace("\\\n", " ")
        body = body.replace("/proc/meminfo", str(self.t / "meminfo")).replace("/usr/bin/python3", str(bin_ / "python3"))
        body = body.replace("/usr/bin/docker", str(bin_ / "docker"))
        r = subprocess.run(["bash", "-c", self.systemctl() + "sleep(){ :; }; " + body], capture_output=True, text=True, timeout=20)
        return r, log.read_text().splitlines()

    def test_an_engine_that_ends_ends_the_front_and_the_unit(self):
        r, calls = self.run_halves("engine")
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("docker stop", calls)
        self.assertIn("the front or the engine ended (status 137)", r.stderr)

    def test_a_front_that_ends_stops_the_engine_and_the_unit(self):
        r, calls = self.run_halves("front")
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertEqual(calls.count("docker stop"), 1, calls)
        self.assertIn("the front or the engine ended (status 3)", r.stderr)


class AnUpdateSeesWhatItLacks(Staged):
    def test_the_pdf_reader_is_named_with_the_model(self):
        """lanes.sh's unit_needs: what a new unit of the lane reads and the box lacks, so that it waits for the lane's Load
        (decision 1408) rather than going in place and failing at the next start."""
        bin_ = self.t / "bin"
        bin_.mkdir()
        (bin_ / "docker").write_text("#!/bin/sh\nexit 0\n")
        (bin_ / "docker").chmod(0o755)
        unit = self.stage()

        def needs():
            r = subprocess.run(["bash", "-c", f'. "{REPO}/lanes.sh"; unit_needs "{self.out}"'], capture_output=True, text=True,
                               env={"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(self.home), "LANES_UNIT_DIR": str(self.units)})
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout.split("\n")[:-1]
        self.whole(unit)
        (self.snap() / "model.safetensors").unlink()
        reader = self.pdf_lib(unit) / "pypdfium2" / "__init__.py"
        reader.unlink()
        said = needs()
        self.assertIn(f"path {reader}", said)
        self.assertIn(f"path {self.snap()}/model.safetensors", said)
        self.whole(unit)
        self.assertEqual(needs(), [])


class TheInstaller(Staged):
    def test_its_pins_are_whole_and_its_files_those_the_front_reads(self):
        self.assertRegex(PINS["OCR_REV"], r"^[0-9a-f]{40}$")
        self.assertRegex(PINS["OCR_IMAGE"], r"^lmsysorg/sglang@sha256:[0-9a-f]{64}$")
        text = INSTALLER.read_text()
        self.assertRegex(text, r'(?m)^PDF_WHEEL_SHA256="[0-9a-f]{64}"$')
        # the prompts the recipe reads, every one of them fetched
        models = (REPO / "ocr_models.py").read_text()
        for name in re.findall(r'"(document_structured|document_markdown|plain_ocr|formula_recognition|kie_fields)"', models):
            self.assertIn(f"prompts/{name}.txt", FILES, name)
        for f in ("model.safetensors", "tokenizer.json", "config.json", "preprocessor_config.json", "chat_template.jinja"):
            self.assertIn(f, FILES)
        self.assertNotIn("document_crosspage.py", " ".join(FILES), "the repository's Python is neither fetched nor run")

    def test_the_reader_is_checked_before_a_byte_of_it_is_unpacked(self):
        text = INSTALLER.read_text()
        fetch = text[text.index("fetch_pdf(){"):text.index("\n}\n", text.index("fetch_pdf(){"))]
        self.assertLess(fetch.index('sha256sum "$tmp/$PDF_WHEEL"'), fetch.index("zipfile -e"))
        self.assertLess(fetch.index('"$PDF_WHEEL_SIZE"'), fetch.index("zipfile -e"))
        self.assertIn('mv "$tmp/lib" "$PDF_LIB"', fetch, "the folder takes its name only once whole")


class AnUpdateKeepsTheCodeTheFrontRuns(Staged):
    """drop_old_code (install-ocr.sh): an update that changes the lane's code puts the new unit in place (unit_put), and
    the front still serving then mounts ocr_pages.py from its old folder into every drawing container (ocr-server.py's
    --pages-code is its own folder), so a document fails while /health answers: that folder is not dropped while the
    unit's process runs it. The other old folders go as before."""

    CODE = ("ocr-server.py", "ocr_models.py", "ocr_pages.py")

    def code_id(self):
        return hashlib.sha256(b"".join((REPO / f).read_bytes() for f in self.CODE)).hexdigest()[:12]

    def run_drop(self, cfg, installed, mainpid):
        """put_code and drop_old_code as the installer runs them, with a systemctl that answers only the MainPID question."""
        text = INSTALLER.read_text()
        body = text[text.index("CODE_FILES=("):text.index("missing_gb(){")]
        wheel = re.search(r'^PDF_WHEEL_SHA256="([0-9a-f]{64})"', text, re.M).group(1)
        fake = (f'systemctl(){{ case "$*" in "show -p MainPID --value qwen38-ocr.service") echo {mainpid} ;; '
                f'*) return 3 ;; esac; }}; ')
        script = (f'set -euo pipefail\nHERE="{REPO}"; CONFIG_DIR="{cfg}"; INSTALLED="{installed}"; UNIT=qwen38-ocr.service\n'
                  f'PDF_WHEEL_SHA256="{wheel}"\n{fake}{body}\nput_code; drop_old_code\n')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)

    def box(self):
        t = pathlib.Path(tempfile.mkdtemp(prefix="ocr-lane-code-"))
        self.addCleanup(shutil.rmtree, t, True)
        cfg, installed = t / "cfg", t / "qwen38-ocr.service"
        (cfg / "ocr").mkdir(parents=True)
        (cfg / "pending").mkdir()
        # the unit in place now names the new code folder, as unit_put wrote it; nothing names the old one
        installed.write_text(f"/usr/bin/python3 -I -B {cfg}/ocr/{self.code_id()}/ocr-server.py --host 127.0.0.1\n")
        return cfg, installed

    def test_the_folder_the_running_front_reads_from_is_not_dropped(self):
        cfg, installed = self.box()
        old, nobody = cfg / "ocr" / "old00000000a", cfg / "ocr" / "nobody00000b"
        for d in (old, nobody):
            d.mkdir()
            (d / "ocr_pages.py").write_text("x")
        # no process of the unit: the old folders go, as before
        self.run_drop(cfg, installed, 0)
        self.assertFalse(old.exists())
        self.assertFalse(nobody.exists())
        self.assertTrue((cfg / "ocr" / self.code_id() / "ocr-server.py").exists())
        # a front in service, its command line naming the old folder's ocr-server.py: the folder stays
        old.mkdir()
        (old / "ocr_pages.py").write_text("x")
        front = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)", str(old / "ocr-server.py")])
        self.addCleanup(front.kill)
        self.run_drop(cfg, installed, front.pid)
        self.assertTrue((old / "ocr_pages.py").exists(), "the folder the running front reads ocr_pages.py from was dropped")
        self.assertTrue((cfg / "ocr" / self.code_id() / "ocr-server.py").exists())


if __name__ == "__main__":
    unittest.main()
