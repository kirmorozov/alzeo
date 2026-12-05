#!/usr/bin/env python3
"""The OCR view's relay: a document to the front of the lane that reads documents (ocr-server.py), its pages streamed back as they are read.

The browser posts the document as a base64 data URL with what to read (POST /api/ocr). This process relays it to /v1/ocr on the
lane's port, on loopback, with "stream": true and the pictures of its pages, and passes the server-sent events through as they
come: the page shows each page drawn, then read. A browser that leaves ends the relay, and the lane ends that document's pages
(ocr-server.py). Nothing is written to the disk here but what Save asks for: a Markdown file in ~/ocr, for an agent to read."""
import http.client
import json
import os
import re
import socket
from pathlib import Path

MAX_DOC = 64 * 1024 * 1024
MAX_POST = MAX_DOC * 4 // 3 + 2 * 1024 * 1024       # the document in base64, and the fields
MAX_SAVE = 16 * 1024 * 1024                         # the Markdown of a document saved for the agent
MODES = ("document", "markdown", "text", "formula", "fields")
DOC_TYPES = {"application/pdf", "image/png", "image/jpeg", "image/webp", "image/tiff"}
SAVE_DIR = Path(os.environ.get("COCKPIT_OCR_DIR") or Path.home() / "ocr")


def unit_port(unit_text: str, fallback: int = 30032) -> int:
    """The front's --port, as the lane's unit says it (ocr-server.py's flag, its last word)."""
    found = re.findall(r"ocr-server\.py\b[^']*?--port\s+(\d+)", unit_text or "")
    try:
        return int(found[-1]) if found else fallback
    except ValueError:
        return fallback


def lane_models(port: int, timeout: float = 3.0) -> dict:
    """What the lane serves, its name and its modes; {} when it does not answer."""
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("GET", "/v1/models")
        r = c.getresponse()
        d = json.loads(r.read()) if r.status == 200 else {}
        c.close()
        m = (d.get("data") or [{}])[0]
        return {"model": str(m.get("id") or ""), "modes": [x for x in m.get("modes") or [] if x in MODES]}
    except (OSError, ValueError, AttributeError, IndexError, TypeError):
        return {}


def request_of(payload: dict) -> tuple[int, dict | str]:
    """(200, the body for /v1/ocr) of what the page posts, or (code, why). The document is a data: URL of one of the types the lane
    reads; the lane checks its bytes again."""
    doc = payload.get("document")
    if not isinstance(doc, str) or not doc.startswith("data:") or "," not in doc:
        return 400, "the document must be a data: URL"
    head = doc[5:doc.index(",")]
    mime = head.split(";", 1)[0].strip().lower()
    if mime not in DOC_TYPES or ";base64" not in head:
        return 400, f"this lane reads PDF, PNG, JPEG, WebP and TIFF, in base64 (this file is {mime or 'of no type'})"
    b64 = doc[doc.index(",") + 1:]
    pad = 2 if b64.endswith("==") else 1 if b64.endswith("=") else 0
    if len(b64) * 3 // 4 - pad > MAX_DOC:      # its decoded size, exactly, as the front checks it (ocr-server.py: len(data) > MAX_DOC)
        return 413, f"the document is over {MAX_DOC // 2 ** 20} MiB: split it first"
    mode = payload.get("mode") or "document"
    if mode not in MODES:
        return 400, f"'mode' is {mode!r}"
    body = {"document": {"type": "image_url" if mime.startswith("image/") else "document_url",
                         ("image_url" if mime.startswith("image/") else "document_url"): doc},
            "mode": mode, "stream": True, "include_page_image": True, "include_blocks": True}
    name = payload.get("name")
    if isinstance(name, str) and body["document"]["type"] == "document_url":
        body["document"]["document_name"] = name[:200]
    pages = payload.get("pages")
    if pages not in (None, "", []):
        if not (isinstance(pages, str) and len(pages) <= 200) and not (isinstance(pages, list) and len(pages) <= 1000):
            return 400, "'pages' is a list of page numbers, or a string such as \"0,2-4\""
        body["pages"] = pages
    fields = payload.get("fields")
    if mode == "fields":
        if not (isinstance(fields, list) and fields and len(fields) <= 100 and all(isinstance(f, str) and 0 < len(f) <= 200 for f in fields)):
            return 400, "'fields' is a list of up to 100 names"
        body["fields"] = fields
    return 200, body


def relay(handler, port: int, body: dict, timeout: float = 3600.0) -> None:
    """The lane's events to the browser as they come. The connection to the lane is closed when the browser leaves, which ends
    that document's pages there. Errors before the stream starts are JSON, as every route's."""
    raw = json.dumps(body).encode()
    body.clear()                            # the caller's dict too: the document is held once, in `raw`, until it is sent
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("POST", "/v1/ocr", body=raw, headers={"Content-Type": "application/json", "Content-Length": str(len(raw))})
        r = c.getresponse()
    except OSError as e:
        return handler.send_json({"error": f"the lane that reads documents did not answer ({type(e).__name__}): load it from the Lanes view"}, 502)
    del raw
    if r.status != 200 or not (r.getheader("Content-Type") or "").startswith("text/event-stream"):
        text = r.read(65536)
        c.close()
        try:
            why = json.loads(text).get("error", {}).get("message") or text[:300].decode("utf-8", "replace")
        except (ValueError, AttributeError):
            why = text[:300].decode("utf-8", "replace")
        return handler.send_json({"error": why}, r.status if 400 <= r.status < 600 else 502)
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Connection", "close")
    handler.close_connection = True
    handler.end_headers()
    try:
        while True:
            line = r.readline(MAX_POST)
            if not line:
                break
            handler.wfile.write(line)
            if line == b"\n":
                handler.wfile.flush()
        handler.wfile.flush()
    except OSError:
        pass                                # the browser left, or the lane did: the lane's connection is closed below
    finally:
        try:
            c.sock and c.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        c.close()


def save(payload: dict, folder: Path = None) -> tuple[int, dict]:
    """A document's Markdown in a file of the user's own on the box (~/ocr/<name>.md, a number added rather than a file replaced),
    for an agent to read. Only Markdown text is written, never the document itself."""
    folder = Path(folder or SAVE_DIR)
    text, name = payload.get("markdown"), payload.get("name")
    if not isinstance(text, str) or not text.strip():
        return 400, {"error": "nothing to save"}
    if len(text.encode()) > MAX_SAVE:
        return 413, {"error": f"over {MAX_SAVE // 2 ** 20} MiB of text"}
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "document")).strip("._")[:80] or "document"
    stem = re.sub(r"\.(pdf|png|jpe?g|webp|tiff?)$", "", stem, flags=re.I) or "document"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for n in range(0, 1000):
        path = folder / (f"{stem}.md" if n == 0 else f"{stem}-{n}.md")
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")
        return 200, {"path": str(path), "home": str(Path.home())}
    return 409, {"error": f"{folder} already holds a thousand files named {stem}"}
