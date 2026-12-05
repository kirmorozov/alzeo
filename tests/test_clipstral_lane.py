#!/usr/bin/env python3
"""The Mistral Multimodal Embed 1B lane (install-clipstral.sh): the unit its --stage writes, its pins, the code its unit runs and
the room its first Load asks (vector_lanes.py, what it shares with the embeddings lane), and the check that proves its vectors
(vectors-check.py)."""
import base64
import http.server
import importlib.util
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import threading
import unittest
import zlib

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
import vector_lanes  # noqa: E402

LANE = vector_lanes.CLIPSTRAL
TEXT, CODE, MODEL, REV = LANE.text, LANE.code, LANE.model, LANE.rev
_spec = importlib.util.spec_from_file_location("vectors_check", REPO / "vectors-check.py")
CHECK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CHECK)


class ItsUnit(vector_lanes.UnitTests, unittest.TestCase):
    L = LANE

    def test_it_does_not_start_beside_a_lane_that_leaves_the_box_too_little(self):
        """Four lanes leave the box 6.9 to 13.5 GiB under their longest prompts and more at rest, which is what MemAvailable says:
        beside the flash lane at rest (16.6 GiB) it started, and 1.9 were left under its prompts (review of v1.60.0)."""
        unit = self.stage()
        snap = pathlib.Path(re.search(vector_lanes.PREFLIGHT, unit).group(1))
        snap.mkdir(parents=True)
        for f in re.search(vector_lanes.PREFLIGHT, unit).group(2).split():
            (snap / f).write_text("x")
        head = re.search(r"ExecStart=/bin/bash -c '(.*?)exec /usr/bin/docker run ", unit, re.S).group(1).replace("\\\n", " ")
        head = head.replace("/proc/meminfo", str(self.meminfo(40))).replace("/etc/systemd/system/qwen38-kolibri.service", str(self.t / "kolibri"))

        def starts(**kw):
            r = subprocess.run(["bash", "-c", self.systemctl(**kw) + "sleep(){ :; }; " + head + " exit 0"], capture_output=True, text=True)
            return r.returncode, r.stderr
        flash, vl, kolibri, stock, q4 = ("qwen38-flash.service", "qwen38-nemotron-super.service", "qwen38-kolibri.service", "qwen38-sglang.service",
                                     "qwen38-qwen4-35b.service")
        (self.t / "kolibri").write_text("  --gpu-memory-utilization 0.80 --max-num-seqs 16 \\\n")
        for kw, of in (({"up": (flash,)}, flash), ({"up": (vl,)}, vl), ({"up": (kolibri,)}, kolibri), ({"boot": (vl,)}, vl), ({"boot": (kolibri,)}, kolibri),
                       ({"up": (q4,)}, q4), ({"boot": (q4,)}, q4)):
            rc, said = starts(**kw)
            self.assertEqual(rc, 78, kw)
            self.assertIn(f"preflight: {LANE.unit} lacks room: {of} leaves the box 6.9 to 13.5 GiB at its lowest, and this lane holds 5: ", said)
        # beside any other lane, before the flash lane the box boots (it sizes itself by what is left), beside Kolibri-1 in NVFP4
        for kw in ({"up": (stock,)}, {"boot": (flash,)}, {"boot": (stock,)}):
            self.assertEqual(starts(**kw)[0], 0, kw)
        (self.t / "kolibri").write_text("  --gpu-memory-utilization 0.55 --max-num-seqs 16 \\\n")
        self.assertEqual(starts(up=(kolibri,), boot=(kolibri,))[0], 0)
        kolibri_sh = (REPO / "install-kolibri.sh").read_text()
        self.assertIn('KOLIBRI_FP8_GMU="0.80"', kolibri_sh)
        self.assertIn('KOLIBRI_NVFP4_GMU="0.55"', kolibri_sh)
        self.assertIn("BESIDE_HOLDS_GIB = {[EMBED_UNIT]: 1, [CLIPSTRAL_UNIT]: 5,", (REPO / "dashboard/static/js/base.js").read_text())


class ItsCode(vector_lanes.CodeTests, unittest.TestCase):
    L = LANE


class ItsFirstLoad(vector_lanes.FirstLoadTests, unittest.TestCase):
    L = LANE


class ItsProofAtTheEndOfARun(vector_lanes.ProofRunTests, unittest.TestCase):
    L = LANE


class ItsFirstLoadBegun(vector_lanes.BegunTests, unittest.TestCase):
    L = LANE


class ItsPortThatMoves(vector_lanes.PortTests, unittest.TestCase):
    L = LANE


def vec(*some):
    v = list(some) + [0.0] * (1024 - len(some))
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def b64(v):
    return base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode()


class ItsProof(unittest.TestCase):
    """vectors-check.py: the vectors that come back are the published code's, or the install says it is not proved."""

    REF = {"model": "m", "least": {"texts": 0.999, "images": 0.99}, "texts": [{"text": "a", "vector": b64(vec(1, 2))}, {"text": "é", "vector": b64(vec(0, 1))}],
           "images": [{"name": "a disc", "png": base64.b64encode(b"png").decode(), "vector": b64(vec(3, 1, 4))}]}
    GOOD = [vec(1, 2), vec(0, 1), vec(3, 1, 4)]

    def ask(self, vectors, status=200, model="m", key=None, shuffle=False):
        seen = {}

        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                seen["auth"] = self.headers.get("Authorization")
                seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                data = [{"object": "embedding", "index": i, "embedding": b64(v) if isinstance(v, list) else v} for i, v in enumerate(vectors)]
                out = json.dumps({"model": model, "data": data[::-1] if shuffle else data}).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        lines = []
        os.environ.pop("VECTORS_KEY", None)
        if key:
            os.environ["VECTORS_KEY"] = key
            self.addCleanup(os.environ.pop, "VECTORS_KEY", None)
        return CHECK.check(f"http://127.0.0.1:{srv.server_port}/", self.REF, lines.append), lines, seen

    def test_the_same_vectors_are_proved_in_one_mixed_request(self):
        ok, lines, seen = self.ask(self.GOOD)
        self.assertTrue(ok, lines)
        self.assertEqual(seen["body"]["model"], "m")
        self.assertEqual(seen["body"]["input"][:2], ["a", "é"])
        self.assertEqual(seen["body"]["input"][2]["image_url"], "data:image/png;base64," + base64.b64encode(b"png").decode())
        self.assertIsNone(seen["auth"])
        self.assertTrue(self.ask(self.GOOD, shuffle=True)[0], "by their index, not by their place")

    def test_what_is_not_the_published_models_is_not(self):
        near = vec(1, 2.02)
        self.assertTrue(self.ask([near, *self.GOOD[1:]])[0], "within the cosine it asks")
        for bad in ([vec(2, 1), *self.GOOD[1:]], self.GOOD[:2], [*self.GOOD[:2], vec(1, 1, 1)], [[x * 2 for x in self.GOOD[0]], *self.GOOD[1:]],
                    [self.GOOD[0][:512], *self.GOOD[1:]], ["", *self.GOOD[1:]], [None, *self.GOOD[1:]], [[0.0] * 1024, *self.GOOD[1:]],
                    [[float("nan")] * 1024, *self.GOOD[1:]], [self.GOOD[1], self.GOOD[0], self.GOOD[2]]):
            ok, lines, _ = self.ask(bad)
            self.assertIs(ok, False, lines)
            self.assertTrue(lines)
        self.assertFalse(self.ask(self.GOOD, model="another")[0])
        ok, lines, _ = self.ask(self.GOOD, status=503)
        self.assertIs(ok, False)
        self.assertIn("HTTP 503", lines[0])

    def test_no_answer_is_said(self):
        lines = []
        self.assertFalse(CHECK.check("http://127.0.0.1:9", self.REF, lines.append))
        self.assertIn("no answer", lines[0])

    def test_a_key_is_read_from_the_environment_alone(self):
        _, _, seen = self.ask(self.GOOD, key="k1")
        self.assertEqual(seen["auth"], "Bearer k1")
        self.assertNotIn("argv[3]", (REPO / "vectors-check.py").read_text())

    def test_a_text_and_an_image_have_their_own_floor(self):
        self.assertFalse(self.ask([vec(1, 2.4), *self.GOOD[1:]])[0], "0.999 is asked of a text here, and it is 0.998")
        self.assertTrue(self.ask([*self.GOOD[:2], vec(3, 1, 4.4)])[0], "an image of 0.999")

    def test_its_reference_is_the_pinned_models_and_whole(self):
        """What the published code gave, once: without the file every install of the lane ended "not proved" (review of v1.60.0)."""
        d = json.loads((REPO / "clipstral-reference.json").read_text(encoding="utf-8"))
        self.assertEqual((d["repository"], d["revision"], d["model"]), (MODEL, REV, "mistral-multimodal-embed-1b"))
        self.assertEqual(d["least"], {"texts": 0.9999, "images": 0.9995})
        self.assertGreaterEqual((len(d["texts"]), len(d["images"])), (5, 4))
        self.assertTrue(any(not t["text"].isascii() for t in d["texts"]) and all(t["text"].strip() for t in d["texts"]))
        for x in (*d["texts"], *d["images"]):
            v = CHECK.floats(x["vector"])
            self.assertEqual(len(v), 1024)
            self.assertAlmostEqual(math.sqrt(math.fsum(a * a for a in v)), 1, places=5)
        shapes = set()
        for x in d["images"]:
            raw = base64.b64decode(x["png"])
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n", x["name"])
            w, h = struct.unpack(">II", raw[16:24])
            self.assertIn(f"{w}x{h}", x["name"])
            data, i = b"", 8
            while i < len(raw):
                n, kind = struct.unpack(">I", raw[i:i + 4])[0], raw[i + 4:i + 8]
                self.assertEqual(struct.unpack(">I", raw[i + 8 + n:i + 12 + n])[0], zlib.crc32(raw[i + 4:i + 8 + n]), (x["name"], kind))
                data, i = data + (raw[i + 8:i + 8 + n] if kind == b"IDAT" else b""), i + 12 + n
            self.assertEqual(len(zlib.decompress(data)), h * (1 + 3 * w), x["name"])
            shapes.add(max(w, h) > 448)
        self.assertEqual(shapes, {True, False}, "one made smaller and one made larger")

    def test_an_install_without_what_it_needs_beside_it_says_which(self):
        end = TEXT.index("is missing next to this script")
        loop = TEXT[TEXT.rindex("for f in ", 0, end):end]
        for name in ('"${CODE_FILES[@]}"', "vectors-check.py", "clipstral-reference.json", '"$UNIT.template"'):
            self.assertIn(name, loop)
        self.assertIn("CODE_FILES=(" + " ".join(CODE) + ")", TEXT)

    def test_the_installer_ends_on_it(self):
        self.assertIn('python3 -I "$HERE/vectors-check.py" "http://127.0.0.1:$PORT" "$HERE/clipstral-reference.json"', TEXT)
        self.assertIn("the lane is installed, and not proved", TEXT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
