#!/usr/bin/env python3
"""The cockpit follows the ports its box was installed with.

PORT= and PROXY_PORT= are documented options, and install.sh itself says to use PORT= when the
port is taken. The cockpit talked to :30000 and :30001 whatever the units said: an engine on
another port was never healthy, and Smoke, Decide, Abort all, the probe, the memory floor's stop
and "Fit the limits" answered to nothing (found 2026-11-30). Here the proxy's unit, rendered from
its template, names the ports of two servers of the test's own.
"""
import http.server
import importlib.util
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

DASH = Path(__file__).resolve().parents[1]
REPO = DASH.parent
CLOSED = "http://127.0.0.1:1"
ENV_BEFORE = {}


def setUpModule():
    ENV_BEFORE.update(os.environ)


def tearDownModule():
    for name in set(os.environ) - set(ENV_BEFORE):
        del os.environ[name]
    os.environ.update(ENV_BEFORE)


class Answers(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        out = json.dumps(obj).encode()
        self.server.asked.append(self.path)
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        self._send({"status": "ok", "loads": [], "data": [{"id": "qwen3.8-27b"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "stopped": 1, "abort_all": True})


def serve():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answers)
    srv.daemon_threads, srv.asked = True, []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class Base(unittest.TestCase):
    def setUp(self):
        self.box = Path(tempfile.mkdtemp(prefix="cockpit-ports-"))
        self.addCleanup(shutil.rmtree, self.box, True)
        (self.box / "api-key").write_text("test-key\n")
        self.engine, self.proxy = serve(), serve()
        for srv in (self.engine, self.proxy):
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)

    def unit(self, engine=None, proxy=None):
        """The proxy's unit as install.sh renders it, with these ports."""
        text = (REPO / "qwen38-keepalive.service.template").read_text()
        text = text.replace("__PORT__", str(engine or self.engine.server_port)).replace(
            "__PROXY_PORT__", str(proxy or self.proxy.server_port))
        (self.box / "qwen38-keepalive.service").write_text(re.sub("__[A-Z_]+__", "x", text))

    def load(self, **env):
        os.environ.update(COCKPIT_DRY_RUN="1", COCKPIT_CONFIG_DIR=str(self.box), COCKPIT_REPO_DIR=str(REPO),
                          COCKPIT_SYSTEMD_DIR=str(self.box), COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0", COCKPIT_AUTOHEAL="0",
                          COCKPIT_IMAGE=CLOSED, COCKPIT_IMAGE_H3=CLOSED, COCKPIT_VIDEO=CLOSED, COCKPIT_TRANSCRIBE=CLOSED)
        for name in ("COCKPIT_ENGINE", "COCKPIT_PROXY"):
            os.environ.pop(name, None)
        os.environ.update(env)
        sys.path.insert(0, str(DASH))
        spec = importlib.util.spec_from_file_location("cockpit_ports_under_test", DASH / "cockpit.py")
        ck = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ck)
        return ck


class TheCockpitFollowsTheProxysUnit(Base):
    def test_the_engine_and_the_proxy_are_where_the_unit_says(self):
        self.unit()
        ck = self.load()
        self.assertEqual((ck.ENGINE_BASE, ck.PROXY_BASE), (f"http://127.0.0.1:{self.engine.server_port}",
                                                           f"http://127.0.0.1:{self.proxy.server_port}"))
        self.assertTrue(ck.collect_engine_fast().get("healthy"), "the engine on its own port is not seen")
        # what stops the generations goes to the proxy's own port too
        self.assertEqual(ck.engine_abort_all(floor=False)["via"], "proxy")
        self.assertIn("/proxy/stop", self.proxy.asked)

    def test_the_page_and_the_refusals_say_those_ports(self):
        self.unit(31000, 31001)
        ck = self.load()
        self.assertEqual(ck.STATE["config"]["data"]["ports"], {"engine": 31000, "proxy": 31001})
        with mock.patch.object(ck, "transcribe_serving", lambda: True):
            code, out = ck.start_action("smoke", {})
        self.assertEqual(code, 409)
        self.assertIn(":31000", out["reasons"][0])
        self.assertEqual(ck.lc.warn_reasons("unit", {"unit": "qwen38-sglang.service", "verb": "stop"}, {"qwen38-sglang.service": "ready"},
                                            proxy_port=ck.PROXY_PORT), ["clients on :31001 will get errors until an engine is back"])

    def test_a_drop_in_has_the_last_word_and_a_certificate_makes_it_https(self):
        # docs/clients.md, "Optional TLS": systemctl edit writes a drop-in, and the proxy then speaks TLS alone
        self.unit(31000, 31001)
        drop = self.box / "qwen38-keepalive.service.d"
        drop.mkdir()
        (drop / "override.conf").write_text("[Service]\n# Environment=UPSTREAM=http://127.0.0.1:9\nEnvironment=\"UPSTREAM=http://127.0.0.1:32000\" "
                                            "QWEN38_TLS_CERT=/etc/ssl/qwen38/cert.pem\n")
        ck = self.load()
        self.assertEqual((ck.ENGINE_BASE, ck.PROXY_BASE), ("http://127.0.0.1:32000", "https://127.0.0.1:31001"))

    def test_a_proxy_that_speaks_tls_alone_is_spoken_to(self):
        pem = self.box / "cert.pem"
        made = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(pem), "-out", str(pem), "-days", "1",
                               "-subj", "/CN=box.example"], capture_output=True, text=True)
        self.assertEqual(made.returncode, 0, made.stderr)
        # -keyout and -out on one file: the key, then the certificate, as load_cert_chain reads them
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(pem)
        self.proxy.socket = tls.wrap_socket(self.proxy.socket, server_side=True)
        self.unit()
        unit = self.box / "qwen38-keepalive.service"
        unit.write_text(unit.read_text().replace("Environment=KEEPALIVE_S=10", f"Environment=QWEN38_TLS_CERT={pem}"))
        ck = self.load()
        self.assertEqual(ck.engine_abort_all(floor=False)["via"], "proxy")
        self.assertEqual(ck.systemone_call({"state": "s", "questions": {"a": {"type": "noul", "instructions": "x"}}})[0], 200)
        self.assertEqual(self.proxy.asked, ["/proxy/stop", "/v1/systemone"])

    def test_the_variables_win_and_a_box_with_no_unit_keeps_the_defaults(self):
        ck = self.load()
        self.assertEqual((ck.ENGINE_BASE, ck.PROXY_BASE), ("http://127.0.0.1:30000", "http://127.0.0.1:30001"))
        self.unit(31000, 31001)
        ck = self.load(COCKPIT_ENGINE="http://127.0.0.1:1", COCKPIT_PROXY="http://127.0.0.1:2")
        self.assertEqual((ck.ENGINE_BASE, ck.PROXY_BASE), ("http://127.0.0.1:1", "http://127.0.0.1:2"))


class TheRestFollowsToo(unittest.TestCase):
    def test_the_fit_reads_the_engine_the_proxy_relays_to(self):
        # the cockpit's button, the cockpit's own fit and the command switch-model.sh prints name no engine
        spec = importlib.util.spec_from_file_location("oc_fit_ports_under_test", REPO / "oc-fit-limits.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        asked = []

        def info(base):
            asked.append(base)
            raise OSError("no engine here")
        mod.engine_info = info
        shown = "Environment=UPSTREAM=http://127.0.0.1:31000 PROMPT_CEILING_TOKENS=0\n"
        with mock.patch.object(mod, "CONFIG_DIR", Path(tempfile.gettempdir()) / "no-such-config"), \
                mock.patch.object(mod.subprocess, "run", lambda argv, **kw: mod.subprocess.CompletedProcess(argv, 0, stdout=shown, stderr="")), \
                mock.patch("builtins.print"):
            mod.main(["--dry-run"])
            mod.main(["--dry-run", "--engine", "http://127.0.0.1:9"])
            shown = ""
            mod.main(["--dry-run"])
        self.assertEqual(asked, ["http://127.0.0.1:31000", "http://127.0.0.1:9", "http://127.0.0.1:30000"])

    def test_the_cockpits_installer_restarts_it_when_the_proxys_unit_moved(self):
        # the unit is read at the cockpit's start: a run that moves a port restarts it, its code unchanged
        text = (DASH / "install-dashboard.sh").read_text()
        self.assertTrue(re.search(r'stale_since "\$UNIT" [^\n]*/etc/systemd/system/qwen38-keepalive\.service', text),
                        "the proxy's unit is not among the files that restart the cockpit")


if __name__ == "__main__":
    unittest.main(verbosity=2)
