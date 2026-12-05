#!/usr/bin/env python3
"""The OCR view's relay (ocr_view.py): what the page posts becomes the lane's /v1/ocr request or a refusal that says why, the
lane's stream reaches the browser as it comes, a browser that leaves ends the lane's connection, and a document saved for the
agent is a file of the user's own that never replaces another."""
import http.server
import json
import os
import pathlib
import re
import stat
import sys
import tempfile
import threading
import time
import unittest

import base64

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import ocr_view  # noqa: E402

PDF = "data:application/pdf;base64,JVBERi0xLjcK"
PNG = "data:image/png;base64,iVBORw0KGgo="


class WhatThePagePosts(unittest.TestCase):
    def test_a_pdf_and_a_picture_become_the_lanes_request(self):
        code, body = ocr_view.request_of({"document": PDF, "name": "x" * 300, "mode": "markdown", "pages": [0, 2]})
        self.assertEqual(code, 200)
        self.assertEqual(body, {"document": {"type": "document_url", "document_url": PDF, "document_name": "x" * 200},
                                "mode": "markdown", "stream": True, "include_page_image": True, "include_blocks": True, "pages": [0, 2]})
        code, body = ocr_view.request_of({"document": PNG, "name": "scan.png"})
        self.assertEqual((code, body["document"], body["mode"]), (200, {"type": "image_url", "image_url": PNG}, "document"))

    def test_what_the_lane_cannot_read_is_refused_with_its_reason(self):
        cases = [({}, 400, "data: URL"), ({"document": "http://example.com/a.pdf"}, 400, "data: URL"),
                 ({"document": "data:text/html;base64,PGI+"}, 400, "PDF, PNG, JPEG, WebP and TIFF"),
                 ({"document": "data:application/pdf,%25PDF"}, 400, "in base64"),
                 ({"document": PDF, "mode": "summary"}, 400, "'mode'"),
                 ({"document": PDF, "mode": "fields"}, 400, "'fields'"),
                 ({"document": PDF, "mode": "fields", "fields": ["a"] * 101}, 400, "'fields'"),
                 ({"document": PDF, "mode": "fields", "fields": [""]}, 400, "'fields'"),
                 ({"document": PDF, "pages": list(range(1001))}, 400, "'pages'"),
                 ({"document": PDF, "pages": {"a": 1}}, 400, "'pages'")]
        for payload, code, why in cases:
            got = ocr_view.request_of(payload)
            self.assertEqual(got[0], code, payload)
            self.assertIn(why, got[1], payload)

    def test_a_document_over_the_cap_is_refused(self):
        was = ocr_view.MAX_DOC
        ocr_view.MAX_DOC = 30
        self.addCleanup(setattr, ocr_view, "MAX_DOC", was)
        self.assertEqual(ocr_view.request_of({"document": "data:application/pdf;base64," + "A" * 40})[0], 200)
        self.assertEqual(ocr_view.request_of({"document": "data:application/pdf;base64," + "A" * 44})[0], 413)

    def test_a_document_of_exactly_the_cap_is_accepted(self):
        """The page (ocr.js: f.size > OCR_MAX) and the front (ocr-server.py: len(data) > MAX_DOC) both accept a
        document of exactly 64 MiB, so the relay must too: counting the base64 length with the comma and without
        removing the padding made the estimate two bytes over at exactly the cap."""
        doc = "data:application/pdf;base64," + base64.b64encode(b"x" * ocr_view.MAX_DOC).decode()
        code, body = ocr_view.request_of({"document": doc})
        self.assertEqual(code, 200, body if isinstance(body, str) else "the request went through")
        over = "data:application/pdf;base64," + base64.b64encode(b"x" * (ocr_view.MAX_DOC + 1)).decode()
        self.assertEqual(ocr_view.request_of({"document": over})[0], 413)

    def test_the_fronts_port_is_read_after_ocr_server_in_the_unit(self):
        # the lane's own template, its ports given and every other placeholder a word: the engine's --port follows the front's
        tpl = (pathlib.Path(__file__).resolve().parents[2] / "qwen38-ocr.service.template").read_text()
        unit = re.sub(r"__[A-Z][A-Z0-9_]*__", "x", tpl.replace("__OCR_PORT__", "30040").replace("__OCR_ENGINE_PORT__", "30044"))
        self.assertIn("--port 30044", unit)
        self.assertEqual(ocr_view.unit_port(unit), 30040)
        self.assertEqual(ocr_view.unit_port(unit.replace("--port 30040", "--port 30041")), 30041)
        self.assertEqual(ocr_view.unit_port("ExecStart=/usr/bin/docker run img --port 30034"), 30032)
        self.assertEqual(ocr_view.unit_port(""), 30032)


class Lane(http.server.BaseHTTPRequestHandler):
    """The lane's front: three pages streamed, a refusal in JSON, or pages until its client leaves."""
    protocol_version = "HTTP/1.1"
    mode, seen, left = "stream", [], threading.Event()

    def log_message(self, *a):
        pass

    def do_POST(self):
        Lane.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        if Lane.mode == "refuse":
            out = json.dumps({"error": {"message": "this PDF is locked by a password", "type": "invalid_request_error"}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for i in range(60 if Lane.mode == "slow" else 3):
                self.wfile.write(b'data: {"type": "page", "page": {"index": %d}}\n\n' % i)
                self.wfile.flush()
                time.sleep(0.2 if Lane.mode == "slow" else 0)
            self.wfile.write(b'data: {"type": "done"}\n\n')
        except OSError:
            Lane.left.set()


class Browser:
    """The cockpit's handler as the relay meets it: what it was sent, and a socket that may be gone."""

    def __init__(self, gone_after=None):
        self.sent, self.status, self.headers, self.json = [], None, {}, None
        self.gone_after, self.close_connection = gone_after, False
        outer = self

        class W:
            def write(self, b):
                if outer.gone_after is not None and len(outer.sent) >= outer.gone_after:
                    raise BrokenPipeError(32, "Broken pipe")
                outer.sent.append(bytes(b))

            def flush(self):
                pass
        self.wfile = W()

    def send_response(self, code):
        self.status = code

    def send_header(self, k, v):
        self.headers[k] = v

    def end_headers(self):
        pass

    def send_json(self, obj, code=200):
        self.json, self.status = obj, code


class TheRelay(unittest.TestCase):
    def setUp(self):
        Lane.mode, Lane.seen[:] = "stream", []
        Lane.left.clear()
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Lane)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.port = self.srv.server_address[1]

    def test_the_lanes_events_reach_the_browser_and_the_body_is_let_go(self):
        b = Browser()
        code, body = ocr_view.request_of({"document": PDF})
        ocr_view.relay(b, self.port, body)
        self.assertEqual(b.status, 200)
        self.assertEqual(b.headers["Content-Type"], "text/event-stream")
        events = [json.loads(x[6:]) for x in b"".join(b.sent).decode().split("\n\n") if x.startswith("data: ")]
        self.assertEqual([e["type"] for e in events], ["page", "page", "page", "done"])
        self.assertEqual(Lane.seen[0]["document"]["document_url"], PDF)
        self.assertEqual(body, {}, "the caller still held the document while its pages were read")

    def test_a_refusal_of_the_lane_is_its_reason(self):
        Lane.mode = "refuse"
        b = Browser()
        ocr_view.relay(b, self.port, ocr_view.request_of({"document": PDF})[1])
        self.assertEqual((b.status, b.json), (400, {"error": "this PDF is locked by a password"}))

    def test_a_lane_that_does_not_answer_is_a_502(self):
        self.srv.shutdown()
        self.srv.server_close()
        b = Browser()
        ocr_view.relay(b, self.port, ocr_view.request_of({"document": PDF})[1])
        self.assertEqual(b.status, 502)
        self.assertIn("did not answer", b.json["error"])

    def test_a_browser_that_leaves_ends_the_lanes_connection(self):
        Lane.mode = "slow"
        b = Browser(gone_after=2)
        t0 = time.monotonic()
        ocr_view.relay(b, self.port, ocr_view.request_of({"document": PDF})[1])
        self.assertLess(time.monotonic() - t0, 3, "the relay read on for a browser that had left")
        self.assertTrue(Lane.left.wait(5), "the lane went on reading for nobody")


class SavedForTheAgent(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="ocr-save-")) / "ocr"
        self.addCleanup(lambda: __import__("shutil").rmtree(self.dir.parent, True))

    def test_a_file_of_the_users_own_and_never_one_replaced(self):
        a = ocr_view.save({"name": "Facture 03.PDF", "markdown": "# Facture"}, self.dir)
        b = ocr_view.save({"name": "Facture 03.PDF", "markdown": "# Autre"}, self.dir)
        self.assertEqual((a[0], b[0]), (200, 200))
        self.assertEqual(pathlib.Path(a[1]["path"]).name, "Facture_03.md")
        self.assertEqual(pathlib.Path(b[1]["path"]).name, "Facture_03-1.md")
        self.assertEqual(pathlib.Path(a[1]["path"]).read_text(), "# Facture\n")
        self.assertEqual(stat.S_IMODE(os.stat(a[1]["path"]).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(self.dir).st_mode), 0o700)

    def test_a_name_cannot_lead_out_of_the_folder(self):
        for name in ("../../etc/passwd", "/etc/shadow", "..", "", None, ".bashrc", "a/../../b"):
            code, out = ocr_view.save({"name": name, "markdown": "x"}, self.dir)
            self.assertEqual(code, 200, name)
            self.assertEqual(pathlib.Path(out["path"]).parent, self.dir, name)
            self.assertFalse(pathlib.Path(out["path"]).name.startswith("."), name)

    def test_nothing_or_too_much_is_refused(self):
        self.assertEqual(ocr_view.save({"name": "a", "markdown": "  \n"}, self.dir)[0], 400)
        self.assertEqual(ocr_view.save({"name": "a", "markdown": 5}, self.dir)[0], 400)
        was = ocr_view.MAX_SAVE
        ocr_view.MAX_SAVE = 10
        self.addCleanup(setattr, ocr_view, "MAX_SAVE", was)
        self.assertEqual(ocr_view.save({"name": "a", "markdown": "é" * 6}, self.dir)[0], 413)


if __name__ == "__main__":
    unittest.main()
