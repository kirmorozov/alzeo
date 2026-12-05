#!/usr/bin/env python3
"""bench.sh must name the lane it is measuring.

It printed "Qwen3.8-27B NVFP4+DFlash2" and the 27B reference line on a box
serving the flash lane, so a perfectly normal 41.9 tok/s read as a regression
against a baseline belonging to another model. It also sent a hardcoded
"model": "qwen3.8-27b", which only worked because SGLang does not enforce the
field. A fake engine here names itself and checks what the script does with it.
"""
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(REPO_DIR, "bench.sh")
SERVED = []          # the model name each generation request asked for


class Fake(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    model = "qwen3.8-flash-next"

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._send(200, {"ok": True})
        if self.path.startswith("/v1/models"):
            if Fake.model is None:                     # an engine that does not answer it
                return self._send(404, {"detail": "Not Found"})
            return self._send(200, {"data": [{"id": Fake.model}]})
        self._send(404, {})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        SERVED.append(json.loads(body).get("model"))
        # two tokens then usage: enough for the script's timing to be defined
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for i in range(3):
            ev = {"choices": [{"delta": {"content": f"t{i} "}}]}
            self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
        self.wfile.write(b'data: ' + json.dumps(
            {"choices": [{"delta": {}}], "usage": {"completion_tokens": 3}}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def run_bench(model, window="0.5"):
    Fake.model = model
    SERVED.clear()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    # bench.sh reads $HOME/.config/qwen38/api-key. A throwaway HOME with a
    # throwaway key, so this runs the same on a GitHub runner and on a box that
    # has a real one, and can never read the developer's own key.
    home = tempfile.mkdtemp(prefix="bench-lane-home-")
    os.makedirs(os.path.join(home, ".config", "qwen38"), exist_ok=True)
    with open(os.path.join(home, ".config", "qwen38", "api-key"), "w") as fh:
        fh.write("test-key\n")
    # cpu-hogs.py asks docker which containers are the engine's: the offline suite asks no docker
    # (TESTING.md), so a docker that lists none comes first on PATH (code review, 2026-10-26)
    stub = os.path.join(home, "bin")
    os.makedirs(stub)
    with open(os.path.join(stub, "docker"), "w") as fh:
        fh.write("#!/bin/sh\nexit 0\n")
    os.chmod(os.path.join(stub, "docker"), 0o755)
    try:
        r = subprocess.run(["bash", BENCH], capture_output=True, text=True, timeout=180,
                           cwd=REPO_DIR,
                           env={**os.environ, "PORT": str(srv.server_port), "HOME": home, "HOGS_WINDOW": window,
                                "PATH": stub + os.pathsep + os.environ.get("PATH", "")})
    finally:
        srv.shutdown()
        shutil.rmtree(home, ignore_errors=True)
    return r.stdout + r.stderr


# The 27B's reference line, whole: the fake engine's rates are timings (239674.5, 65536.0 tok/s and
# so on), and "71.4" alone turned up inside one of them under the load of a full CI run, which then
# failed the Ornith lane for a line it never printed (2026-10-23).
REF_27B = "71.4 greedy median"


def main():
    fails = []

    out = run_bench("qwen3.8-flash-next")
    if "Flash-Next" not in out:
        fails.append(f"the flash lane is not named in the header:\n{out[:400]}")
    if "Qwen3.8-27B NVFP4+DFlash2" in out:
        fails.append("the 27B header was printed for the flash lane")
    if "code 64-66 / reasoning 65-66" in out:
        fails.append("the 27B reference line was printed for the flash lane")
    if "DISCARD THE FIRST BATCH" not in out:
        fails.append("the flash lane's warm-up protocol was not printed")
    if set(SERVED) != {"qwen3.8-flash-next"}:
        fails.append(f"the served model name was not used in the request: {set(SERVED)}")

    # A process that holds a core before the run is named with its share, and the median says so
    # (cpu-hogs.py): on a GB10 the CPU and the GPU share one power budget (2026-10-24)
    spin = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    try:
        time.sleep(0.3)
        out = run_bench("qwen3.8-27b", window="2.0")     # its share averaged over more turns of a loaded runner's scheduler
    finally:
        spin.kill()
        spin.wait()
    if f"  {spin.pid} " not in out or "of a core" not in out:
        fails.append(f"a process spinning a core before the run was not named:\n{out[:700]}")
    if "held a core before the run" not in out:
        fails.append("the median does not say that a process held a core before the run")

    out = run_bench("qwen3.8-27b")
    if "busy before the run" not in out:
        fails.append("bench.sh no longer says what held a core before the run")
    if "Qwen3.8-27B NVFP4+DFlash2" not in out:
        fails.append(f"the 27B header is gone:\n{out[:400]}")
    if "Flash-Next" in out:
        fails.append("the flash header was printed for the 27B lane")
    if set(SERVED) != {"qwen3.8-27b"}:
        fails.append(f"the 27B lane sent {set(SERVED)}")

    # The FP4-Local lane serves a name with "flash" in it, and got the SGLang flash lane's header,
    # reference and warm-up note above its own numbers; Kolibri and the Nemotron lanes got the 27B's
    # header and its 71.4 (found in review, 2026-10-20). Each lane is named by what it serves.
    out = run_bench("qwen3.8-flash-next-fp4")
    if "FP4-Local" not in out:
        fails.append(f"the FP4-Local lane is not named in the header:\n{out[:400]}")
    for other in ("NVFP4+NEXTN", "token map 65536", "DISCARD THE FIRST BATCH", "Qwen3.8-27B NVFP4+DFlash2"):
        if other in out:
            fails.append(f"the FP4-Local lane printed another lane's line: {other!r}")
    if set(SERVED) != {"qwen3.8-flash-next-fp4"}:
        fails.append(f"the FP4-Local lane sent {set(SERVED)}")
    # The Ornith lane has its own header and reference (v1.38), no other lane's
    out = run_bench("ornith-1.5-122b")
    if "Ornith 1.5 122B" not in out.splitlines()[0]:
        fails.append(f"the Ornith lane is not named in the header: {out.splitlines()[0]!r}")
    for other in ("NVFP4+NEXTN", "FP4-Local", REF_27B, "Qwen3.8-27B NVFP4+DFlash2"):
        if other in out:
            fails.append(f"the Ornith lane printed another lane's line: {other!r}")
    if "42.2-42.4" not in out:
        fails.append(f"the Ornith lane's reference is not printed:\n{out[:400]}")
    for model in ("kolibri-1", "nemotron-3.5-bolt", "nemotron-3.5-super-vl"):
        out = run_bench(model)
        for other in ("Qwen3.8-27B NVFP4+DFlash2", REF_27B, "Flash-Next"):
            if other in out:
                fails.append(f"{model} printed another lane's line: {other!r}")
        if model not in out.splitlines()[0]:
            fails.append(f"{model} is not named in the header: {out.splitlines()[0]!r}")
        if "the second one not counted" in out:
            fails.append(f"{model} left its second runs out of the median")
    # The Unsloth GGUF lane's n-gram lookup keeps every answer: a probe's second run finds its first one, at 273.4
    # tok/s where the first gave 36.0, and both went into the median (code review of v1.48.0, 2026-11-12). It has no
    # reference of its own yet, and its first runs alone count.
    out = run_bench("qwen3.8-flash-next-unsloth")
    if "qwen3.8-flash-next-unsloth" not in out.splitlines()[0]:
        fails.append(f"the Unsloth GGUF lane is not named in the header: {out.splitlines()[0]!r}")
    for other in ("Qwen3.8-27B NVFP4+DFlash2", REF_27B, "NVFP4+NEXTN", "FP4-Local"):
        if other in out:
            fails.append(f"the Unsloth GGUF lane printed another lane's line: {other!r}")
    probes = [ln for ln in out.splitlines() if re.match(r"^  \S.*\): .* tok/s", ln)]
    if ("only each probe's first run counts" not in out or len(probes) != 4
            or not all(ln.endswith("tok/s (the second one not counted)") for ln in probes)):
        fails.append(f"the Unsloth GGUF lane's second runs were not left out of its median:\n{out[:900]}")

    # An engine that does not answer /v1/models, or answers it with no name, must not stop
    # the benchmark. Only the second was simulated (a 200 with an empty id), so the path
    # that catches the error never ran (found in review, 2026-09-24).
    for model, what in ((None, "does not answer /v1/models"), ("", "answers it with no name")):
        out = run_bench(model)
        if "unknown" not in out:
            fails.append(f"an engine that {what} is not reported as unknown:\n{out[:400]}")
        if "greedy median" not in out:
            fails.append(f"the benchmark did not run when the engine {what}")

    # a cpu-hogs that fails is said as a failure, never as a quiet box (revue 627, 26/10):
    # an empty window used to read as "nothing outside the engine held half a core" even when
    # cpu-hogs.py itself died (missing file, crash, a non-numeric window from the caller)
    out = run_bench("qwen3.8-27b", window="not-a-number")
    if "cpu-hogs failed" not in out:
        fails.append(f"a failing cpu-hogs did not say so:\n{out[:400]}")
    # and why: its error was thrown away with its output (code review, 2026-10-26)
    if "invalid float value" not in out:
        fails.append(f"a failing cpu-hogs did not say why:\n{out[:400]}")
    out = run_bench("qwen3.8-27b", window="0.3")
    if "must be 0.5 to 60 s" not in out or "cpu-hogs failed (exit 2" not in out:
        fails.append(f"a window under 0.5 s did not fail with its reason:\n{out[:400]}")
    if "nothing outside the engine held half a core" in out:
        fails.append("a failing cpu-hogs still let the quiet-box claim through")

    # a busy process is named by its pid and name, never by its command line: this report gets pasted in
    # public, and a command line can hold a token (verification, 2026-10-26)
    spin = subprocess.Popen([sys.executable, "-c", "while True: pass", "--token", "hf_NOT_A_REAL_TOKEN_42"])
    try:
        time.sleep(0.3)
        out = run_bench("qwen3.8-27b", window="2.0")
    finally:
        spin.kill()
        spin.wait()
    if "hf_NOT_A_REAL_TOKEN_42" in out:
        fails.append("bench printed a busy process's command line, its token included")
    if f"{spin.pid} " not in out:
        fails.append(f"bench did not name the busy process {spin.pid}:\n{out[:400]}")

    # The physical ceiling bench.sh prints under a probe past 90 tok/s is the 27B's (about 11 tok/s alone, 8 tokens a
    # step): on the Qwen4 35B-A3B lane, 3B active per token, it called each of three probes out of four an artifact
    # under its own figure (2026-12-04). The fake engine's rates pass any ceiling: only the 27B lane says it.
    for model in ("qwen4-35b-a3b", "qwen3.8-flash-next", "lfm2.5-24b-a2b"):
        out = run_bench(model)
        if "measurement artifact" in out:
            fails.append(f"{model} was told the 27B's physical ceiling:\n{out[:600]}")
    out = run_bench("qwen3.8-27b")
    if "measurement artifact" not in out:
        fails.append(f"the 27B lane no longer says its physical ceiling:\n{out[:600]}")

    for f in fails:
        print("FAIL", f)
    print(f"bench lane detection: {'FAILED' if fails else 'ok'} ({len(fails)} problem(s))")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
