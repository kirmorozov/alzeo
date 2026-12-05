"""The cockpit's HTTP and privileged-action surface, exercised for real.

This is the part of the repo that can start, stop and switch a serving engine
through a sudoers allowlist, and before this file it was the least tested: 14%
of cockpit.py, none of it the auth, the CSRF check, the static handler or the
action registry. Everything here runs against the REAL Handler and the REAL
Server on an ephemeral port, with COCKPIT_DRY_RUN=1 so no argv is ever executed
and COCKPIT_CONFIG_DIR pointing at a throwaway directory so the developer's own
API key and audit log are never touched.

What is asserted, in the order an attacker would try it:
  * nothing mutating is reachable without the session cookie
  * the cookie is signed, typed and aged, and cannot be forged or replayed
    across kinds
  * login is rate limited per address
  * every mutating POST needs a CSRF token this server issued
  * the static handler cannot be walked out of its directory
  * every action's parameters come from a closed set, and every rendered argv
    is a plain list of arguments with no shell anywhere near it
  * one job at a time, and the audit log records the exact argv
"""
import base64
import hmac
import http.client
import importlib.util
import json
import os
import pathlib
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve()
DASH = HERE.parents[1]
REPO = HERE.parents[2]

# The environment this module sets for the cockpit it loads is handed back when it ends,
# so the next module in the same process starts from what this one found.
ENV_BEFORE = {}


def setUpModule():
    ENV_BEFORE.update(os.environ)


def tearDownModule():
    for name in set(os.environ) - set(ENV_BEFORE):
        del os.environ[name]
    os.environ.update(ENV_BEFORE)


API_KEY = "test-key-not-a-real-one"
CLOSED = "http://127.0.0.1:1"        # nothing listens there: a request fails at once


def offline(url, timeout=5.0):
    """cockpit._get_json on a box with no route out."""
    raise OSError(f"offline test: {url}")


class FakeBox:
    """Answers cockpit.run() from a table keyed by a fragment of the argv, and keeps every
    argv. The routes read the box through run(): with the real one, this suite ran the
    real uninstall.sh --list, docker, journalctl and systemctl against the reference box,
    and sent eleven requests to Hugging Face and GitHub (found in review, 2026-09-24)."""

    def __init__(self):
        self.table, self.calls = {}, []

    def __call__(self, argv, timeout=5.0, merge_err=False):
        self.calls.append(list(argv))
        joined = " ".join(argv)
        return next((out for key, out in self.table.items() if key in joined), "")


def load_cockpit(config_dir: Path):
    """Import cockpit.py with its environment pointed at a throwaway box."""
    os.environ.update(
        COCKPIT_DRY_RUN="1",
        COCKPIT_CONFIG_DIR=str(config_dir),
        COCKPIT_REPO_DIR=str(REPO),
        COCKPIT_PORT="0",
        COCKPIT_AGENT_PORT="0",
        COCKPIT_AUTOHEAL="0",
        COCKPIT_ENGINE=CLOSED,
        COCKPIT_PROXY=CLOSED,
        COCKPIT_IMAGE=CLOSED, COCKPIT_IMAGE_H3=CLOSED, COCKPIT_VIDEO=CLOSED, COCKPIT_TRANSCRIBE=CLOSED,
        HOME=str(config_dir),        # the HF cache and opencode config it reads are there
    )
    sys.path.insert(0, str(DASH))
    spec = importlib.util.spec_from_file_location("cockpit_http_under_test",
                                                  DASH / "cockpit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Every unit the cockpit reads, this suite's own: on a box whose real units name the real
    # HF cache, /api/registry scanned it here and the local coverage was not the runner's
    # (C20, 2026-11-19). A fixed list of names missed a lane's unit once already (2026-10-16),
    # so every *_UNIT_PATH of the module is redirected, and UNIT_PATHS with them.
    units = config_dir / "units"
    units.mkdir(exist_ok=True)
    for name, value in list(vars(mod).items()):
        if name.endswith("_UNIT_PATH") and isinstance(value, Path):
            setattr(mod, name, units / value.name)
    mod.UNIT_PATHS = {k: units / Path(v).name for k, v in mod.UNIT_PATHS.items()}
    return mod


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="cockpit-http-"))
        (cls.tmp / "api-key").write_text(API_KEY + "\n")
        cls.cp = load_cockpit(cls.tmp)
        cls.box = FakeBox()
        cls.cp.run = cls.box
        cls.cp._get_json = offline
        cls.srv = cls.cp.Server(("127.0.0.1", 0), cls.cp.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.port = cls.srv.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        # the login rate limiter is process state: every test starts un-punished
        self.cp.LOGIN_FAILS.clear()

    # ---- helpers -------------------------------------------------------------
    def req(self, method, path, body=None, cookie=None, headers=None, raw_body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = dict(headers or {})
        if cookie:
            h["Cookie"] = cookie
        payload = raw_body
        if payload is None and body is not None:
            payload = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        try:
            c.request(method, path, payload, h)
            r = c.getresponse()
            data = r.read()
            return r.status, dict(r.getheaders()), data
        finally:
            c.close()

    def login(self):
        st, hdrs, _ = self.req("POST", "/api/login", {"key": API_KEY})
        self.assertEqual(st, 200)
        raw = hdrs.get("Set-Cookie", "")
        self.assertIn("HttpOnly", raw)
        self.assertIn("SameSite=Strict", raw)
        return raw.split(";")[0]

    def csrf(self, cookie):
        st, _, data = self.req("POST", "/api/csrf", {}, cookie=cookie)
        self.assertEqual(st, 200)
        return json.loads(data)["token"]


class Unauthenticated(Base):
    def test_health_is_the_only_public_endpoint(self):
        st, _, _ = self.req("GET", "/api/health")
        self.assertEqual(st, 200)

    def test_state_needs_a_session(self):
        st, _, data = self.req("GET", "/api/state")
        self.assertEqual(st, 401)
        self.assertEqual(json.loads(data)["error"], "auth")

    def test_action_needs_a_session(self):
        st, _, _ = self.req("POST", "/api/action",
                            {"name": "unit", "params": {"verb": "stop",
                                                        "unit": "qwen38-flash.service"}})
        self.assertEqual(st, 401)

    def test_csrf_token_is_not_handed_out_before_login(self):
        st, _, _ = self.req("POST", "/api/csrf", {})
        self.assertEqual(st, 401)

    # The routes are read from the handler, so a route added later is swept too. The list
    # this replaces named three routes that do not exist (/api/events, /api/jobs and
    # /api/config), took a 404 for a pass, and never asked for /api/stream, which sends the
    # whole state: moving it above the session check stayed green (found in review,
    # 2026-09-24).
    PUBLIC_GET = {"/api/health", "/login", "/favicon.ico", "/static/"}
    PUBLIC_POST = {"/api/login"}

    def routes(self, handler, until):
        """(checked before the session gate, checked after it) in one handler's source."""
        src = (DASH / "cockpit.py").read_text()
        start = src.index(f"    def {handler}(self")
        body = src[start:src.index(f"    def {until}(self", start)]
        gate = body.index("        if not self.authed():")
        def found(text):
            out = set(re.findall(r'path(?: == |\.startswith\()"(/[^"]*)"', text))
            for group in re.findall(r'path in \(([^)]*)\)', text):
                out.update(re.findall(r'"(/[^"]*)"', group))
            return out
        return found(body[:gate]), sorted(found(body[gate:]))

    def status(self, method, path):
        """The status, and the body only when it is the refusal (a stream never ends)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request(method, path, b"{}" if method == "POST" else None,
                      {"Content-Type": "application/json"} if method == "POST" else {})
            r = c.getresponse()
            return r.status, (r.read() if r.status == 401 else b"")
        finally:
            c.close()

    def test_only_the_public_routes_come_before_the_session_check(self):
        before, _ = self.routes("do_GET", "do_POST")
        self.assertEqual(before, self.PUBLIC_GET)
        before, _ = self.routes("do_POST", "serve_static")
        # the routes whose body may be larger are named there for its cap alone, before the check
        self.assertEqual(before - {"/api/image/edit", "/api/image/generate", "/api/video/generate", "/api/transcribe",
                                   "/api/systemone", "/api/ocr", "/api/ocr/save"}, self.PUBLIC_POST)

    def test_every_route_behind_the_session_check_refuses_without_one(self):
        _, get = self.routes("do_GET", "do_POST")
        _, post = self.routes("do_POST", "serve_static")
        self.assertIn("/api/stream", get, "the sweep no longer reads the handler it tests")
        self.assertIn("/api/action", post)
        for method, paths in (("GET", get), ("POST", post)):
            for path in paths:
                if path == "/":
                    continue                                  # the login page, below
                target = path + "x" if path.endswith("/") else path
                st, body = self.status(method, target)
                self.assertEqual(st, 401, f"{method} {target} answered {st} with no session")
                self.assertEqual(json.loads(body)["error"], "auth", f"{method} {target}")

    def test_the_root_without_a_session_is_the_login_page(self):
        st, _, page = self.req("GET", "/")
        self.assertEqual(st, 200)
        self.assertEqual(page, (DASH / "static/login.html").read_bytes())


class AStalledReaderDoesNotHoldTheState(Base):
    """/api/state wrote its answer while holding STATE_LOCK, which every sampler takes to
    publish, the 1 s tier that carries the memory floor's abort included. A reader that
    stops reading mid-answer held them all until the write gave up: about 15 minutes for
    a phone that loses its network, Linux retrying with tcp_retries2=15 (found in review,
    2026-09-24). The state is padded past any socket buffer so the write has to wait."""

    def test_the_lock_is_free_while_a_reader_stalls(self):
        cookie = self.login()
        with self.cp.STATE_LOCK:
            self.cp.STATE["zz_pad"] = {"data": "x" * 16_000_000, "ts": 0}
        self.addCleanup(self.cp.STATE.pop, "zz_pad", None)
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        s.connect(("127.0.0.1", self.port))
        try:
            s.sendall(f"GET /api/state HTTP/1.1\r\nHost: x\r\nCookie: {cookie}\r\n\r\n".encode())
            time.sleep(1.0)                    # the answer is being written, and nobody reads
            got = self.cp.STATE_LOCK.acquire(timeout=3)
            if got:
                self.cp.STATE_LOCK.release()
        finally:
            s.close()
        self.assertTrue(got, "a reader that stalls holds the lock every sampler publishes under")


class ARefusalBeforeTheBodyReachesTheClient(Base):
    """A refusal the cockpit sends before it reads a body (a body past its route's cap, a
    POST with no session) went out and the socket closed at once: the rest of the upload met
    a reset, and a client that stops at its failed write, as Python's http.client does, saw a
    broken pipe instead of the answer (found 2026-10-02). The proxy drains such a body since
    2026-09-24 (tests/test_proxy_refusal_reaches_client.py)."""

    def big_post(self, path, size):
        got = []
        for _ in range(5):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
            try:
                c.request("POST", path, b"x" * size, {"Content-Type": "application/json"})
                r = c.getresponse()
                got.append((r.status, r.read()[:60]))
            except OSError as e:
                got.append((type(e).__name__, b""))
            finally:
                c.close()
        return got

    def test_a_login_body_past_its_cap_gets_its_413(self):
        got = self.big_post("/api/login", 12 * 1024 * 1024)
        self.assertEqual([g[0] for g in got], [413] * 5, got)

    def test_a_big_post_with_no_session_gets_its_401(self):
        got = self.big_post("/api/image/generate", 20 * 1024 * 1024)
        self.assertEqual([g[0] for g in got], [401] * 5, got)


class Login(Base):
    def test_a_wrong_key_is_refused(self):
        st, hdrs, _ = self.req("POST", "/api/login", {"key": "wrong"})
        self.assertEqual(st, 403)
        self.assertNotIn("Set-Cookie", hdrs)

    def test_an_empty_and_a_missing_key_are_refused(self):
        for body in ({}, {"key": ""}, {"key": None}, {"other": API_KEY}):
            st, _, _ = self.req("POST", "/api/login", body)
            self.assertEqual(st, 403, body)

    def test_malformed_json_does_not_authenticate(self):
        st, _, _ = self.req("POST", "/api/login", raw_body=b"{not json",
                            headers={"Content-Type": "application/json"})
        self.assertEqual(st, 403)

    def test_the_right_key_sets_a_hardened_cookie(self):
        cookie = self.login()
        self.assertTrue(cookie.startswith("cockpit="))

    def test_five_failures_lock_the_address_for_a_minute(self):
        for _ in range(5):
            st, _, _ = self.req("POST", "/api/login", {"key": "wrong"})
            self.assertEqual(st, 403)
        st, _, data = self.req("POST", "/api/login", {"key": "wrong"})
        self.assertEqual(st, 429)
        # and the lock is not bypassed by then sending the RIGHT key
        st, hdrs, _ = self.req("POST", "/api/login", {"key": API_KEY})
        self.assertEqual(st, 429, "the rate limit let a correct key through while locked")
        self.assertNotIn("Set-Cookie", hdrs)

    def test_another_sites_page_spends_no_try_of_the_address(self):
        # a page open in the same browser could post five wrong keys at 127.0.0.1 a minute, and lock the cockpit's own login
        # out with them (2026-12-01): the browser says where a request comes from, and that one is refused before it counts
        # a page of another port of localhost is of the same site, and no more the cockpit's (review of v1.60.0)
        for key, site in (("wrong", "cross-site"), (API_KEY, "cross-site"), ("wrong", "same-site"), (API_KEY, "same-site")):
            for _ in range(7):
                st, hdrs, data = self.req("POST", "/api/login", {"key": key}, headers={"Sec-Fetch-Site": site})
                self.assertEqual(st, 403, site)
                self.assertIn("a login from another site's page is refused", json.loads(data)["error"])
                self.assertNotIn("Set-Cookie", hdrs)
        for site in ("same-origin", "none", None):
            st, hdrs, _ = self.req("POST", "/api/login", {"key": API_KEY}, headers={"Sec-Fetch-Site": site} if site else {})
            self.assertEqual(st, 200, site)
            self.assertIn("Set-Cookie", hdrs)

    def test_nor_over_plain_http_where_a_browser_says_its_origin_alone(self):
        # a browser sends no Sec-Fetch header to a tailnet or a LAN address over plain HTTP, the cockpit's own case (review
        # of v1.60.0): its Origin has to be the host it asked
        host = f"192.168.1.20:{self.port}"
        for origin in ("http://evil.example", "https://evil.example", "null", f"http://192.168.1.21:{self.port}", "http://192.168.1.20"):
            for _ in range(7):
                st, hdrs, data = self.req("POST", "/api/login", {"key": "wrong"}, headers={"Origin": origin, "Host": host})
                self.assertEqual(st, 403, origin)
                self.assertIn("another site's page", json.loads(data)["error"])
        for headers in ({"Origin": f"http://{host}", "Host": host}, {"Host": host},
                        {"Origin": "https://box.tail1234.ts.net", "Host": "box.tail1234.ts.net"},
                        # the browser's own word first: a proxy that speaks TLS and writes its own Host
                        {"Origin": "https://cockpit.example", "Host": "127.0.0.1:30090", "Sec-Fetch-Site": "same-origin"}):
            st, hdrs, _ = self.req("POST", "/api/login", {"key": API_KEY}, headers=headers)
            self.assertEqual(st, 200, headers)
            self.assertIn("Set-Cookie", hdrs)

    def test_it_proves_to_this_boxs_proxy_that_it_is_its_cockpit(self):
        nonce = "0123456789abcdef" * 2
        st, _, data = self.req("GET", "/api/health", headers={"X-Alzeo-Prove": nonce})
        want = hmac.new(API_KEY.encode(), b"alzeo cockpit " + nonce.encode(), "sha256").hexdigest()
        self.assertEqual((st, json.loads(data).get("proof")), (200, want))
        for headers in ({}, {"X-Alzeo-Prove": "short"}, {"X-Alzeo-Prove": nonce.upper()}, {"X-Alzeo-Prove": nonce + "0"}):
            st, _, data = self.req("GET", "/api/health", headers=headers)
            self.assertEqual((st, "proof" in json.loads(data)), (200, False), headers)

    def test_an_ipv6_address_in_the_bar_is_sent_on_to_localhost(self):
        # a content policy has no name for one: nothing of the Agent view opened under it (review of v1.60.0)
        for path in ("/", "/login"):
            st, hdrs, _ = self.req("GET", path, headers={"Host": "[::1]:30090"})
            self.assertEqual((st, hdrs.get("Location")), (302, f"http://localhost:30090{path}"))
        self.assertEqual(self.req("GET", "/login", headers={"Host": "localhost:30090"})[0], 200)
        self.assertEqual(self.req("GET", "/api/health", headers={"Host": "[::1]:30090"})[0], 200)

    def test_a_failure_is_audited(self):
        self.req("POST", "/api/login", {"key": "wrong"})
        log = self.tmp / "cockpit-audit.log"
        self.assertTrue(log.exists(), "a failed login left no audit trail")
        self.assertIn("login_fail", log.read_text())


class Cookies(Base):
    def test_a_forged_signature_is_rejected(self):
        good = self.login().split("=", 1)[1]
        kind, ts, sig = good.split(":")
        bad = f"{kind}:{ts}:{'0' * len(sig)}"
        st, _, _ = self.req("GET", "/api/state", cookie=f"cockpit={bad}")
        self.assertEqual(st, 401)

    def test_a_csrf_token_is_not_a_session(self):
        """Both are signed with the same secret; only the kind separates them."""
        cookie = self.login()
        tok = self.csrf(cookie)
        st, _, _ = self.req("GET", "/api/state", cookie=f"cockpit={tok}")
        self.assertEqual(st, 401, "a csrf token was accepted as a session cookie")

    def test_a_session_cookie_is_not_a_csrf_token(self):
        cookie = self.login()
        sess = cookie.split("=", 1)[1]
        st, _, data = self.req("POST", "/api/action",
                               {"name": "smoke", "params": {}, "csrf": sess},
                               cookie=cookie)
        self.assertEqual(st, 403, json.loads(data or b"{}"))

    def test_an_expired_session_is_rejected(self):
        old = f"sess:{int(time.time()) - 13 * 3600}"
        import hashlib
        import hmac
        sig = hmac.new(self.cp.SESSION_SECRET, old.encode(),
                       hashlib.sha256).hexdigest()[:32]
        st, _, _ = self.req("GET", "/api/state", cookie=f"cockpit={old}:{sig}")
        self.assertEqual(st, 401)

    def test_garbage_cookies_never_authenticate(self):
        for raw in ("", "cockpit=", "cockpit=a:b:c", "cockpit=sess:notanint:x" * 3,
                    "cockpit=" + "A" * 5000, "sess:1:2", "cockpit=sess:1"):
            st, _, _ = self.req("GET", "/api/state", cookie=raw)
            self.assertEqual(st, 401, f"{raw[:40]!r} authenticated")


class Csrf(Base):
    def test_an_action_without_a_token_is_refused(self):
        cookie = self.login()
        st, _, data = self.req("POST", "/api/action",
                               {"name": "smoke", "params": {}}, cookie=cookie)
        self.assertEqual(st, 403)
        self.assertEqual(json.loads(data)["error"], "csrf")

    def test_a_stale_token_is_refused(self):
        import hashlib
        import hmac
        old = f"csrf:{int(time.time()) - 3601}"
        sig = hmac.new(self.cp.SESSION_SECRET, old.encode(),
                       hashlib.sha256).hexdigest()[:32]
        cookie = self.login()
        st, _, _ = self.req("POST", "/api/action",
                            {"name": "smoke", "params": {}, "csrf": f"{old}:{sig}"},
                            cookie=cookie)
        self.assertEqual(st, 403)

    def test_a_jobs_stop_asks_a_session_and_its_token(self):
        self.assertEqual(self.req("POST", "/api/job/stop", {"id": "0" * 16})[0], 401)
        cookie = self.login()
        self.assertEqual(self.req("POST", "/api/job/stop", {"id": "0" * 16}, cookie=cookie)[0], 403)
        token = json.loads(self.req("POST", "/api/csrf", {}, cookie=cookie)[2])["token"]
        st, _, data = self.req("POST", "/api/job/stop", {"id": "0" * 16, "csrf": token}, cookie=cookie)
        self.assertEqual((st, json.loads(data)), (404, {"error": "no such job"}))

    def test_bad_json_on_a_mutating_post_is_a_400_not_an_action(self):
        cookie = self.login()
        st, _, _ = self.req("POST", "/api/action", raw_body=b"{",
                            headers={"Content-Type": "application/json"}, cookie=cookie)
        self.assertEqual(st, 400)


class Logout(Base):
    """The session cookie is the login: signing out expires it on the browser, and the
    next visit to / is the login page. A logout without the CSRF token is refused like
    every other mutating POST."""

    def test_logout_expires_the_cookie(self):
        cookie = self.login()
        token = self.csrf(cookie)
        st, hdrs, data = self.req("POST", "/api/logout", {"csrf": token}, cookie=cookie)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(data), {"ok": True})
        raw = hdrs.get("Set-Cookie", "")
        self.assertTrue(raw.startswith("cockpit=;"), raw)
        self.assertIn("Max-Age=0", raw)
        self.assertIn("Path=/", raw)
        self.assertIn("HttpOnly", raw)
        self.assertIn("SameSite=Strict", raw)

    def test_logout_without_its_token_is_refused(self):
        cookie = self.login()
        st, hdrs, data = self.req("POST", "/api/logout", {}, cookie=cookie)
        self.assertEqual(st, 403)
        self.assertEqual(json.loads(data)["error"], "csrf")
        self.assertNotIn("Set-Cookie", hdrs)


class MalformedJson(Base):
    """Valid JSON of the wrong SHAPE.

    Every case below crashed the handler thread before 2026-09-10, dropping the
    connection with no answer and printing a traceback into the journal. Five of
    them are reachable BEFORE authentication, on the one route that has to be.
    The bug was one assumption in three places: that json.loads of a request body
    returns a dict, and that a field a client controls has the type it should.
    """

    NOT_OBJECTS = [b"[]", b'"x"', b"5", b"null", b"true", b"[1,2,3]", b"-0.0"]
    NOT_STRINGS = [None, 123, {}, [], True, 1.5, {"nested": "dict"}]

    def test_a_non_object_login_body_is_a_refusal_not_a_crash(self):
        for raw in self.NOT_OBJECTS:
            self.cp.LOGIN_FAILS.clear()
            st, _, _ = self.req("POST", "/api/login", raw_body=raw,
                                headers={"Content-Type": "application/json"})
            self.assertEqual(st, 403, f"login body {raw!r}")

    def test_a_non_string_key_is_a_refusal_not_a_crash(self):
        for key in self.NOT_STRINGS:
            self.cp.LOGIN_FAILS.clear()
            st, hdrs, _ = self.req("POST", "/api/login", {"key": key})
            self.assertEqual(st, 403, f"key={key!r}")
            self.assertNotIn("Set-Cookie", hdrs, f"key={key!r} authenticated")

    def test_a_non_object_action_body_is_a_400(self):
        cookie = self.login()
        for raw in self.NOT_OBJECTS:
            st, _, data = self.req("POST", "/api/action", raw_body=raw,
                                   headers={"Content-Type": "application/json"},
                                   cookie=cookie)
            self.assertEqual(st, 400, f"action body {raw!r}")
            self.assertEqual(json.loads(data)["error"], "bad json")

    def test_non_object_params_are_a_400(self):
        cookie = self.login()
        tok = self.csrf(cookie)
        for params in ([1, 2], "s", 5, None, True, 0.5):
            st, _, _ = self.req("POST", "/api/action",
                                {"name": "unit", "params": params, "csrf": tok},
                                cookie=cookie)
            self.assertEqual(st, 400, f"params={params!r}")

    def test_start_action_validates_its_own_params(self):
        """It is also called by the autoheal, which is not the HTTP layer."""
        for params in ([1, 2], "s", 5, True, 0.5):
            code, out = self.cp.start_action("unit", params)
            self.assertEqual(code, 400, f"params={params!r}")
            self.assertIn("object", out["error"])

    def test_a_non_string_action_name_is_a_404(self):
        cookie = self.login()
        tok = self.csrf(cookie)
        for name in (None, 123, [], {}, True):
            st, _, _ = self.req("POST", "/api/action",
                                {"name": name, "params": {}, "csrf": tok},
                                cookie=cookie)
            self.assertEqual(st, 404, f"name={name!r}")



class BodyLimits(Base):
    def test_a_huge_body_is_refused_before_it_is_parsed(self):
        cookie = self.login()
        st, _, _ = self.req("POST", "/api/action", raw_body=b"x" * 70000,
                            headers={"Content-Type": "application/json"}, cookie=cookie)
        self.assertEqual(st, 413)

    def test_a_huge_login_body_is_refused_too(self):
        st, _, _ = self.req("POST", "/api/login", raw_body=b"x" * 70000,
                            headers={"Content-Type": "application/json"})
        self.assertEqual(st, 413)

    def raw_post(self, length_header, body=b"", close_write=False):
        """A POST whose Content-Length http.client would never write for us."""
        import socket
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        try:
            s.sendall(b"POST /api/login HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      b"Content-Length: " + length_header + b"\r\n\r\n" + body)
            if close_write:
                s.shutdown(socket.SHUT_WR)
            return s.recv(200).split(b"\r\n")[0]
        finally:
            s.close()

    def test_a_negative_length_is_refused_without_reading_the_body(self):
        # int() accepts "-1", `-1 > cap` is false, and rfile.read(-1) reads until the
        # client hangs up: with no session at all, a client could make the cockpit
        # hold as much memory as it cared to send (256 MiB took it from 22 to 281 MiB
        # on the reference box, 2026-09-24). The answer must come while the client is
        # still connected, not when it gives up.
        first = self.raw_post(b"-1", b"x" * 65536)
        self.assertTrue(first.startswith(b"HTTP/1."), first)
        self.assertIn(b" 400 ", first + b" ")

    def test_a_length_that_is_not_a_number_is_a_400_not_a_dropped_connection(self):
        # int() also takes "+5", which RFC 9110 does not (Content-Length = 1*DIGIT)
        for bad in (b"abc", b"1e3", b"+5", b"\xb2", b"0x10", b"5 5"):
            with self.subTest(length=bad):
                self.assertIn(b" 400 ", self.raw_post(bad, close_write=True) + b" ")
        st, _, _ = self.req("GET", "/api/health")
        self.assertEqual(st, 200)


class StaticFiles(Base):
    ESCAPES = [
        "/static/../cockpit.py",
        "/static/../../keepalive-proxy.py",
        "/static/....//cockpit.py",
        "/static/%2e%2e%2fcockpit.py",
        "/static/..%2fcockpit.py",
        "/static//etc/passwd",
        "/static/../../../../../../etc/passwd",
        "/static/./../cockpit.py",
    ]

    def test_the_login_page_is_served(self):
        st, hdrs, body = self.req("GET", "/login")
        self.assertEqual(st, 200)
        self.assertIn("text/html", hdrs.get("Content-Type", ""))
        self.assertTrue(body)

    def test_no_static_file_is_served_with_no_type(self):
        """application/octet-stream says nothing of what a file is: the Qwen4 card's art (a WebP) went
        out so until v1.44.1, the fonts' and marks' licences and the images' notices until v1.44.2, and a
        browser saves such a licence instead of showing it. Every file under static/ has its type."""
        root = pathlib.Path(self.cp.STATIC_DIR)
        files = sorted(p for p in root.rglob("*") if p.is_file())
        for suffix in (".webp", ".txt", ".md"):
            self.assertTrue(any(p.suffix == suffix for p in files), "the test needs a %s file" % suffix)
        for p in files:
            name = p.relative_to(root).as_posix()
            st, hdrs, body = self.req("GET", "/static/" + name)
            with self.subTest(file=name):
                self.assertEqual(st, 200)
                self.assertTrue(hdrs.get("Content-Type"), "served with no Content-Type")
                self.assertNotIn("octet-stream", hdrs.get("Content-Type"))
        st, hdrs, body = self.req("GET", "/static/img/qwen4-27b.webp")
        self.assertEqual(hdrs.get("Content-Type"), "image/webp")
        self.assertEqual((body[:4], body[8:12]), (b"RIFF", b"WEBP"))
        for name in ("img/NOTICE.md", "fonts/OFL-Geist.txt"):
            st, hdrs, body = self.req("GET", "/static/" + name)
            self.assertEqual(hdrs.get("Content-Type"), "text/plain; charset=utf-8", name)

    def test_no_request_walks_out_of_the_static_directory(self):
        for path in self.ESCAPES:
            st, _, body = self.req("GET", path)
            self.assertEqual(st, 404, f"{path} was served ({len(body)} bytes)")
            self.assertNotIn(b"SESSION_SECRET", body)
            self.assertNotIn(b"root:", body)

    def test_a_sibling_named_like_the_directory_is_outside_it(self):
        """/static/ is served before the session check, and containment was a string
        prefix: a neighbour such as dashboard/static.bak/ passed for the static directory,
        and /static/../static.bak/x was served to anyone (found in review, 2026-09-24).
        A throwaway static directory with such a neighbour, for this test only."""
        root = Path(tempfile.mkdtemp(prefix="cockpit-static-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        (root / "static").mkdir()
        (root / "static" / "login.html").write_text("<p>the page</p>")
        (root / "static.bak").mkdir()
        (root / "static.bak" / "notes.txt").write_text("NOT-FOR-ANYONE")
        saved = self.cp.STATIC_DIR
        self.cp.STATIC_DIR = root / "static"
        self.addCleanup(setattr, self.cp, "STATIC_DIR", saved)
        st, _, body = self.req("GET", "/static/login.html")
        self.assertEqual((st, body), (200, b"<p>the page</p>"), "the throwaway directory is not the one served")
        for path in ("/static/../static.bak/notes.txt", "/static/./../static.bak/notes.txt"):
            st, _, body = self.req("GET", path)
            self.assertEqual(st, 404, f"{path} was served ({len(body)} bytes)")
            self.assertNotIn(b"NOT-FOR-ANYONE", body)

    def test_security_headers_are_on_every_kind_of_answer(self):
        for path in ("/login", "/api/health"):
            _, hdrs, _ = self.req("GET", path)
            csp = hdrs.get("Content-Security-Policy", "")
            self.assertIn("default-src 'self'", csp, path)
            self.assertIn("frame-ancestors 'none'", csp, path)
            self.assertEqual(hdrs.get("X-Content-Type-Options"), "nosniff", path)
            self.assertEqual(hdrs.get("Referrer-Policy"), "no-referrer", path)


class ReadRoutes(Base):
    """The whole GET surface. Every one of these was uncovered, and one of them
    is a boundary: /api/logs/<name> takes a name from the URL and hands it to a
    command, so the allowlist is the only thing between a URL and an arbitrary
    journal unit."""

    def get(self, path, cookie=None):
        st, hdrs, data = self.req("GET", path, cookie=cookie)
        return st, (json.loads(data) if data and hdrs.get(
            "Content-Type", "").startswith("application/json") else data)

    def test_the_registry_reads_no_cache_but_this_suite_s_own(self):
        # C20 (2026-11-19): on a box whose real units name the real HF cache, /api/registry
        # scanned it here through lane_caches(), so the local coverage was not the runner's;
        # every unit path points at this suite's own directory
        own = os.path.realpath(self.tmp) + os.sep
        outside = [c for c in self.cp.lane_caches() if not os.path.realpath(c).startswith(own)]
        self.assertEqual(outside, [], "caches read outside this suite's tmp: " + ", ".join(outside))

    def test_the_action_registry_is_published_without_its_argv(self):
        """The UI needs the parameters to render a selector; it must never be
        handed the command template."""
        cookie = self.login()
        st, body = self.get("/api/actions", cookie)
        self.assertEqual(st, 200)
        self.assertEqual(set(body), set(self.cp.ACTIONS))
        for name, spec in body.items():
            self.assertEqual(set(spec), {"danger", "params"}, name)
        self.assertNotIn("sudo", json.dumps(body))
        self.assertNotIn("systemctl", json.dumps(body))

    def test_the_state_endpoint_returns_the_sampler_state(self):
        cookie = self.login()
        st, body = self.get("/api/state", cookie)
        self.assertEqual(st, 200)
        self.assertIn("config", body)

    def test_the_cached_snapshots_answer_or_explain_themselves(self):
        """upstream, registry and recipes each reach the network or the disk and
        each isolates its own failure: a 500 with a reason, never a traceback
        through the handler."""
        cookie = self.login()
        for path in ("/api/upstream", "/api/registry", "/api/recipes"):
            st, body = self.get(path, cookie)
            self.assertIn(st, (200, 500), path)
            self.assertIsInstance(body, dict, path)
            if st == 500:
                self.assertIn("error", body, path)

    def test_the_load_plan_takes_a_known_target_and_a_session(self):
        self.assertEqual(self.get("/api/load-plan?target=stock")[0], 401)
        cookie = self.login()
        st, body = self.get("/api/load-plan?target=stock", cookie)
        self.assertEqual((st, body.get("target"), sorted(body)), (200, "stock", ["free", "mount", "state", "target"]), body)
        for bad in ("", "nope", "../etc"):
            self.assertEqual(self.get(f"/api/load-plan?target={bad}", cookie)[0], 400, bad)

    def test_a_box_with_no_route_out_reads_offline_row_by_row(self):
        """Offline is a status of each row, not a failure of the route."""
        cookie = self.login()
        st, body = self.get("/api/upstream?refresh=1", cookie)
        self.assertEqual(st, 200, body)
        self.assertTrue(body["models"])
        for row in body["models"]:
            self.assertEqual(row["status"], "offline", row)
            self.assertIn("offline test", row["detail"])
        self.assertIsNone(body["release"]["latest"])

    def test_a_pin_is_same_or_moved_against_what_upstream_answers(self):
        pins = self.cp.registry_snapshot(max_age=0.0)["pins"]
        var, pin = next((v, p) for v, p in pins.items() if v in self.cp.rg.PIN_MODELS)
        moved = self.cp.rg.PIN_MODELS[var]
        answers = {"releases/latest": {"tag_name": "v9.9.9"}}

        def fake(url, timeout=5.0):
            if "api.github.com" in url:
                return answers["releases/latest"]
            return {"sha": "0" * 40 if f"/{moved}/" in url else pins[next(
                v for v, m in self.cp.rg.PIN_MODELS.items() if f"/{m}/" in url)]}
        self.cp._get_json = fake
        try:
            cookie = self.login()
            st, body = self.get("/api/upstream?refresh=1", cookie)
        finally:
            self.cp._get_json = offline
            self.cp.upstream_snapshot(max_age=0.0)
        self.assertEqual(st, 200, body)
        status = {row["var"]: row["status"] for row in body["models"]}
        self.assertEqual(status.pop(var), "moved")
        self.assertTrue(status and set(status.values()) == {"same"}, status)
        self.assertEqual(body["release"]["latest"], "v9.9.9")
        self.assertEqual(pin[:10], next(r for r in body["models"] if r["var"] == var)["pin"])

    def test_the_release_line_compares_numbers_not_strings(self):
        # Library's release line compared the two tags as strings, so a box ahead of the
        # newest release, as one that develops this repo is, was told an update was out
        # (found in review, 2026-10-14): the route says behind or ahead, by number, as the
        # update banner decides it. The release a box runs is the one its last install
        # recorded (installed.json, 2026-10-17): this box ran the clone it has.
        rec = self.cp.CONFIG_DIR / "installed.json"
        rec.write_text(json.dumps({"schema": 1, "release": self.cp.clone_release(), "path": "full", "choices": {}}))
        self.addCleanup(rec.unlink, missing_ok=True)
        local = self.cp.installed_release()
        seen = {}
        for latest in ("v9.9.9", "v0.0.1", local):
            self.cp._get_json = (lambda url, timeout=5.0, tag=latest:
                                 {"tag_name": tag} if "api.github.com" in url else {"sha": "0" * 40})
            try:
                seen[latest] = self.cp.upstream_snapshot(max_age=0.0)["release"]
            finally:
                self.cp._get_json = offline
        self.cp.upstream_snapshot(max_age=0.0)
        self.assertEqual((seen["v9.9.9"]["behind"], seen["v9.9.9"]["ahead"]), (True, False))
        self.assertEqual((seen["v0.0.1"]["behind"], seen["v0.0.1"]["ahead"]), (False, True))
        self.assertEqual((seen[local]["behind"], seen[local]["ahead"]), (False, False))

    def test_refresh_bypasses_the_cache_without_breaking_the_answer(self):
        cookie = self.login()
        for path in ("/api/registry?refresh=1", "/api/recipes?refresh=1"):
            st, body = self.get(path, cookie)
            self.assertIn(st, (200, 500), path)
            self.assertIsInstance(body, dict, path)

    def test_the_plan_of_a_runtimes_delete_takes_a_known_item_alone(self):
        """What Library shows before a runtime's Delete is confirmed: an item of a closed list, never a path, asked by
        a signed-in browser alone."""
        path = "/api/registry/runtime-plan?item="
        self.assertEqual(self.req("GET", path + "image")[0], 401)
        cookie = self.login()
        for item in ("", "../../etc", "/etc", "image/../../x", "qwen38-image"):
            st, body = self.get(path + item, cookie)
            self.assertEqual((st, list(body)), (409, ["refused"]), item)
        st, body = self.get(path + "image", cookie)
        self.assertEqual((st, body["item"], body["paths"]), (200, "image", []))

    def test_the_inventory_is_parsed_into_typed_rows(self):
        """What uninstall.sh --list prints, read into rows. The listing is canned: the
        real script reads /etc, docker and the HF caches of the box it runs on."""
        listing = ("qwen38 install inventory:\n"
                   "  unit      /etc/systemd/system/qwen38-sglang.service (enabled)\n"
                   "  drop-ins  /etc/systemd/system/qwen38-keepalive.service.d (switch-model.sh ceiling override)\n"
                   "  config    /home/u/.config/qwen38 (12M): api-key, patched templates\n"
                   "  image     lmsysorg/sglang@sha256:abc (39.2GB)\n"
                   "  weights   /home/u/.cache/huggingface/hub/models--x (18G)\n"
                   "not a row\n"
                   "  surprise  something this cockpit does not list\n")
        self.box.table = {"uninstall.sh --list": listing}
        try:
            cookie = self.login()
            st, body = self.get("/api/inventory", cookie)
        finally:
            self.box.table = {}
        self.assertEqual(st, 200)
        self.assertEqual([(i["kind"], i["what"].split()[0]) for i in body["items"]],
                         [("unit", "/etc/systemd/system/qwen38-sglang.service"),
                          ("drop-ins", "/etc/systemd/system/qwen38-keepalive.service.d"),
                          ("config", "/home/u/.config/qwen38"),
                          ("image", "lmsysorg/sglang@sha256:abc"),
                          ("weights", "/home/u/.cache/huggingface/hub/models--x")])
        self.assertIn(["bash", str(REPO / "uninstall.sh"), "--list"], self.box.calls)

    def test_the_inventory_lists_every_kind_of_row_the_script_prints(self):
        """Nine of its twenty-one kinds were read: the lanes' runtimes, the flash lanes' tables and the diffusion
        caches, what takes the most room after the weights, were dropped (discussion 78, 2026-11-30)."""
        text = (REPO / "uninstall.sh").read_text()
        printed = set(re.findall(r'echo "  ([a-z-]+) +',
                                 text[text.index('echo "── Inventory'):text.index('echo "──"\n')]))
        self.assertGreaterEqual(len(printed), 21, printed)
        self.box.table = {"uninstall.sh --list": "".join(f"  {k:<9} what of {k}\n" for k in sorted(printed))}
        try:
            st, body = self.get("/api/inventory", self.login())
        finally:
            self.box.table = {}
        self.assertEqual((st, [i["kind"] for i in body["items"]]), (200, sorted(printed)))
        self.assertEqual(set(self.cp.INVENTORY_KINDS), printed)      # none it would read and nothing prints

    def test_only_allowlisted_log_sources_are_readable(self):
        """The name comes from the URL. Anything not on the list is a 404, so a
        URL can never name a journal unit or a container of its own choosing."""
        cookie = self.login()
        # qwen38-flash is NOT in this list: it is the container's real name and
        # therefore allowed. The refused set is everything else.
        for name in ("sshd", "docker", "../../etc/passwd", "cloudflared.service",
                     "qwen38-flash.service.evil", "", "..%2f..%2fetc", "*",
                     "qwen38-flash%20", "QWEN38-FLASH", "unsloth-studio.service"):
            st, body = self.get(f"/api/logs/{name}", cookie)
            self.assertEqual(st, 404, f"/api/logs/{name} answered {st}")
            self.assertEqual(body["error"], "unknown source", name)
        # and the allowlist is exactly these: the lanes' containers and this repo's units.
        # A truthiness check of the union could not fail (found in review, 2026-09-24).
        self.assertEqual(set(self.cp.CONTAINERS), {"qwen38-sglang", "qwen38-flash", "qwen38-kolibri", "qwen38-nemotron",
                                                   "qwen38-nemotron-super", "qwen38-flash-local", "qwen38-ornith-122b",
                                                   "qwen38-flash-unsloth", "qwen38-transcribe", "qwen38-lfm25",
                                                   "qwen38-lfm3", "qwen38-inkling", "qwen38-qwen4-35b", "qwen38-embed",
                                                   "qwen38-clipstral", "qwen38-ocr"})
        self.assertEqual(set(self.cp.JOURNAL_UNITS), {
            "qwen38-sglang.service", "qwen38-flash.service", "qwen38-image.service",
            "qwen38-video.service", "qwen38-kolibri.service", "qwen38-nemotron.service",
            "qwen38-nemotron-super.service", "qwen38-flash-local.service", "qwen38-ornith-122b.service",
            "qwen38-flash-unsloth.service", "qwen38-image-h3.service", "qwen38-transcribe.service", "qwen38-lfm25.service",
            "qwen38-lfm3.service", "qwen38-inkling.service", "qwen38-qwen4-35b.service", "qwen38-embed.service",
            "qwen38-clipstral.service",
            "qwen38-ocr.service", "qwen38-keepalive.service", "opencode-web.service",
            # the speech lane, on the CPU beside any lane (v1.58.0): its journal is read like the others
            "qwen38-speech.service",
            # and this cockpit's own, where Settings sends for why a file of its was not read (2026-11-30)
            "qwen38-dashboard.service"})

    def test_a_known_log_source_answers_with_bounded_lines(self):
        cookie = self.login()
        known = list(self.cp.CONTAINERS) + list(self.cp.JOURNAL_UNITS)
        self.assertTrue(known)
        long_log = "\n".join(f"line {i}" for i in range(300))
        self.box.table = {"docker logs": long_log, "journalctl": long_log}
        try:
            for name in known:
                st, body = self.get(f"/api/logs/{name}", cookie)
                self.assertEqual(st, 200, name)
                self.assertEqual(body["name"], name)
                self.assertEqual(body["lines"], [f"line {i}" for i in range(180, 300)], name)
                argv = self.box.calls[-1]
                self.assertEqual(argv[-1] if name in self.cp.CONTAINERS else argv[2], name)
        finally:
            self.box.table = {}

    def test_an_unknown_job_id_is_a_404(self):
        cookie = self.login()
        for jid in ("nope", "../../etc", "", "0" * 64):
            st, body = self.get(f"/api/jobs/{jid}", cookie)
            self.assertEqual(st, 404, jid)
            self.assertEqual(body["error"], "no such job")

    def test_a_known_job_is_returned_with_its_log_tail(self):
        cookie = self.login()
        job = self.cp.Job("smoke", None, 10)
        job.append("a line the tail must carry")
        self.cp.JOBS[job.id] = job
        try:
            st, body = self.get(f"/api/jobs/{job.id}", cookie)
            self.assertEqual(st, 200)
            self.assertEqual(body["id"], job.id)
            self.assertIn("a line the tail must carry", body["lines"])
        finally:
            self.cp.JOBS.pop(job.id, None)

    # What only each page has: the login form, and the app's lane selector. "<" and the
    # product name are in both, so either page passed for the other (found in review,
    # 2026-09-24).
    LOGIN_MARK, APP_MARK = b'<form class="gate" id="f">', b'id="serving"'

    def test_the_root_serves_the_login_page_without_a_session(self):
        st, _, body = self.req("GET", "/")
        self.assertEqual(st, 200)
        self.assertIn(self.LOGIN_MARK, body)
        self.assertNotIn(self.APP_MARK, body)

    def test_the_root_serves_the_app_with_a_session(self):
        cookie = self.login()
        st, _, body = self.req("GET", "/", cookie=cookie)
        self.assertEqual(st, 200)
        self.assertIn(self.APP_MARK, body)
        self.assertNotIn(self.LOGIN_MARK, body)

    def test_an_unknown_api_route_is_a_404_and_not_a_static_file(self):
        cookie = self.login()
        for path in ("/api/nope", "/api/", "/nope", "/api/state/extra"):
            st, body = self.get(path, cookie)
            self.assertEqual(st, 404, path)

    def test_the_event_stream_sends_state_and_stops_when_the_client_leaves(self):
        """The SSE endpoint is an infinite loop by design; what is asserted is
        that it starts with a real payload and that a client walking away does
        not raise in the handler thread."""
        import http.client
        cookie = self.login()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/api/stream", None, {"Cookie": cookie})
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.assertIn("text/event-stream", r.getheader("Content-Type", ""))
        chunk = r.read(64)
        self.assertTrue(chunk.startswith(b"data: "), chunk[:40])
        c.close()                      # walk away mid-stream
        time.sleep(0.2)
        st, _, _ = self.req("GET", "/api/health")
        self.assertEqual(st, 200, "the server did not survive a client leaving the stream")


    def test_the_page_is_sent_what_changed_and_every_other_reader_the_whole_state(self):
        """2.6 whole frames a second were 77 KB/s for each open tab (found in the audit of 2026-11-30)."""
        import http.client
        cookie = self.login()

        def frames(path, n):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            c.request("GET", path, None, {"Cookie": cookie})
            r = c.getresponse()
            out = []
            while len(out) < n:
                line = r.fp.readline()
                if line.startswith(b"data: "):
                    out.append(json.loads(line[6:]))
                    # between two frames: "a" read again with the same data, "b" with another, "big" not read
                    with self.cp.STATE_LOCK:
                        self.cp.STATE["a"] = {"data": {"v": 1}, "ts": time.time()}
                        self.cp.STATE["b"] = {"data": {"v": len(out)}, "ts": time.time()}
                    with self.cp.EVENT:
                        self.cp.EVENT.notify_all()
            c.close()
            return out
        with mock.patch.dict(self.cp.STATE, {"big": {"data": {"x": "y" * 20000}, "ts": 1.0}, "a": {"data": {"v": 1}, "ts": 1.0},
                                             "b": {"data": {"v": 0}, "ts": 1.0}}, clear=True):
            first, second = frames("/api/stream?changes=1", 2)
            self.assertEqual(set(first), {"here", "big", "a", "b"})     # here: how this very connection came in (v1.59.1)
            self.assertEqual(set(second), {"a", "b"})
            self.assertEqual(set(second["a"]), {"ts"})
            self.assertGreater(second["a"]["ts"], 1.0)
            self.assertEqual(second["b"]["data"], {"v": 1})
            for frame in frames("/api/stream", 2):          # a page an update has not reloaded yet
                self.assertEqual(set(frame), {"here", "big", "a", "b"})
                self.assertIn("data", frame["a"])

    def test_a_collector_that_hands_the_same_object_changed_is_sent(self):
        obj, sent = {"v": 1}, {}
        self.assertIn("data", self.cp.state_changes({"c": {"data": obj, "ts": 1}}, sent)["c"])
        obj["v"] = 2
        self.assertEqual(self.cp.state_changes({"c": {"data": obj, "ts": 2}}, sent)["c"], {"data": {"v": 2}, "ts": 2})


class AVideoIsReadByRanges(Base):
    """Safari, on a Mac or an iPhone, plays no <video> whose server does not answer byte ranges ("Configuring Your Server",
    developer.apple.com), and a player anywhere seeks without loading the file again only with them: the route answered
    every Range with the whole file and no Accept-Ranges (found in an audit, 2026-11-30)."""

    BODY = bytes(range(256)) * 20

    def setUp(self):
        kept = self.cp.video_content
        self.cp.video_content = lambda vid: (200, self.BODY, "video/mp4") if vid == "v1" else (404, b"", "")
        self.addCleanup(setattr, self.cp, "video_content", kept)
        self.cookie = self.login()

    def get(self, rng=None, vid="v1", **headers):
        h = dict(headers, **({"Range": rng} if rng else {}))
        st, hd, data = self.req("GET", f"/api/video/content?id={vid}", cookie=self.cookie, headers=h)
        hd = {k.lower(): v for k, v in dict(hd).items()}
        return st, hd, data

    def test_the_whole_file_says_it_takes_ranges(self):
        st, hd, data = self.get()
        self.assertEqual((st, data, hd["accept-ranges"], hd["content-type"], hd["content-length"]),
                         (200, self.BODY, "bytes", "video/mp4", str(len(self.BODY))))
        self.assertNotIn("content-range", hd)

    def test_a_range_is_answered_by_its_bytes(self):
        n = len(self.BODY)
        for rng, a, b in (("bytes=0-1", 0, 1), ("bytes=0-", 0, n - 1), ("bytes=100-199", 100, 199), (f"bytes={n - 1}-", n - 1, n - 1),
                          ("bytes=-5", n - 5, n - 1), (f"bytes=-{n + 9}", 0, n - 1), (f"bytes=10-{n + 99}", 10, n - 1), ("bytes = 3 - 4".replace(" ", ""), 3, 4)):
            with self.subTest(range=rng):
                st, hd, data = self.get(rng)
                self.assertEqual((st, data), (206, self.BODY[a:b + 1]))
                self.assertEqual((hd["content-range"], hd["content-length"], hd["accept-ranges"], hd["content-type"]),
                                 (f"bytes {a}-{b}/{n}", str(b - a + 1), "bytes", "video/mp4"))

    def test_a_range_past_the_end_is_a_416(self):
        n = len(self.BODY)
        for rng in (f"bytes={n}-", f"bytes={n + 5}-{n + 9}", "bytes=-0"):
            with self.subTest(range=rng):
                st, hd, _ = self.get(rng)
                self.assertEqual((st, hd["content-range"]), (416, f"bytes */{n}"))

    def test_what_is_no_single_byte_range_is_the_whole_file(self):
        # RFC 9110 14.2: a Range that is not understood, or several at once, may be ignored; one under If-Range is, as no
        # validator is sent
        for rng in ("bytes=5-2", "bytes=a-b", "items=0-1", "bytes=0-1,5-6", "bytes=", "bytes=-"):
            with self.subTest(range=rng):
                self.assertEqual(self.get(rng)[:1], (200,))
        self.assertEqual(self.get("bytes=0-1", **{"If-Range": '"x"'})[0], 200)

    def test_a_video_that_is_not_there_is_a_404_whatever_the_range(self):
        self.assertEqual(self.get("bytes=0-1", vid="v2")[0], 404)


class ActionRegistry(Base):
    """The registry itself, as data. No HTTP, no job: what CAN be built."""

    SHELL = set(";|&$`><\n\r*?()[]{}!#~'\"\\ ")

    def test_every_action_declares_a_closed_parameter_set(self):
        for name, spec in self.cp.ACTIONS.items():
            self.assertIn("params", spec, name)
            self.assertIsInstance(spec["params"], dict, name)
            for key, allowed in spec["params"].items():
                self.assertIsInstance(allowed, (list, tuple, set, frozenset),
                                      f"{name}.{key} is not a closed set")
                if isinstance(allowed, self.cp._Scanned):
                    # Library's Deletes (v1.51.0): a name the last scan listed, read when the value is checked, and
                    # nothing else: no path, no name of the test's own (its scan lists nothing)
                    for v in ("x", "../..", "/etc", "a/b", "", None, 1):
                        self.assertNotIn(v, allowed, f"{name}.{key} accepts {v!r}")
                    continue
                self.assertTrue(len(allowed) > 0, f"{name}.{key} allows nothing")
                self.assertLess(len(allowed), 200, f"{name}.{key} is not a small enum")

    def test_every_action_has_a_timeout_and_a_danger_level(self):
        for name, spec in self.cp.ACTIONS.items():
            self.assertIn(spec.get("danger"), ("low", "medium", "high"), name)
            self.assertIsInstance(spec.get("timeout"), (int, float), name)
            self.assertGreater(spec["timeout"], 0, name)

    def _every_combination(self, spec):
        import itertools
        keys = list(spec["params"])
        pools = [list(spec["params"][k]) for k in keys]
        for combo in itertools.product(*pools) if pools else [()]:
            yield dict(zip(keys, combo))

    def test_every_reachable_argv_is_a_plain_argument_list(self):
        """Not one rendered command may contain a shell metacharacter, and the
        program must be an absolute path: this is what keeps the sudoers
        allowlist meaningful."""
        seen = 0
        for name, spec in self.cp.ACTIONS.items():
            if not spec["argv"]:
                continue
            for params in self._every_combination(spec):
                argv = spec["argv"](params)
                seen += 1
                self.assertIsInstance(argv, list, name)
                self.assertTrue(argv, name)
                for a in argv:
                    self.assertIsInstance(a, str, f"{name} {params}: {a!r} is not a string")
                for a in argv[1:]:
                    bad = self.SHELL & set(a)
                    # a path may contain a space in principle; nothing here does
                    self.assertFalse(bad, f"{name} {params}: {a!r} carries {bad}")
                prog = argv[0]
                self.assertTrue(prog.startswith("/") or prog in ("sudo", "bash", "python3"),
                                f"{name}: {prog!r} is not an absolute program")
                if prog == "sudo":
                    self.assertEqual(argv[1], "-n",
                                     f"{name}: sudo without -n can wait on a password prompt")
        self.assertGreater(seen, 5, "the combination walk covered almost nothing")

    def test_no_action_interpolates_a_parameter_into_one_argument(self):
        """A parameter must BE an argument, never a piece of one: that is what
        makes the closed enum a real boundary."""
        # The checkout's own path is not a parameter: a clone under a folder named like a
        # target (~/image-lab/...) failed here on unchanged code (found in review,
        # 2026-09-24). What follows it is still checked.
        repo = str(self.cp.REPO_DIR)
        for name, spec in self.cp.ACTIONS.items():
            if not spec["argv"]:
                continue
            for params in self._every_combination(spec):
                argv = spec["argv"](params)
                for val in params.values():
                    if not isinstance(val, str):
                        continue
                    for a in argv:
                        rest = a[len(repo):] if a.startswith(repo + "/") else a
                        if val in rest:
                            self.assertEqual(a, val,
                                             f"{name}: {val!r} is embedded inside {a!r}")


class ActionValidation(Base):
    """start_action, called directly. DRY_RUN means nothing is executed."""

    def tearDown(self):
        """Wait for the job thread to release the single-job lock, never take it
        from under it: releasing a lock its owner still holds made run_job's own
        release raise 'release unlocked lock' in a background thread, which is
        test pollution that reads like a product bug."""
        for _ in range(200):                      # DRY_RUN jobs finish at once
            if not self.cp.JOB_LOCK.locked():
                break
            time.sleep(0.02)
        else:
            self.fail("a dry-run job never released the job lock")
        self.cp.JOB_CURRENT["id"] = None

    def test_dry_run_is_really_on(self):
        self.assertTrue(self.cp.DRY_RUN, "these tests would execute real commands")

    def test_an_unknown_action_is_a_404(self):
        code, out = self.cp.start_action("rm", {})
        self.assertEqual(code, 404)
        self.assertEqual(out["error"], "unknown action")

    def test_an_action_name_is_not_a_path(self):
        for name in ("../unit", "unit;ls", "UNIT", "unit ", "", "__class__"):
            code, _ = self.cp.start_action(name, {})
            self.assertEqual(code, 404, f"{name!r} resolved to an action")

    def test_a_parameter_outside_the_enum_is_a_400(self):
        cases = [
            {"verb": "restart; rm -rf /", "unit": "qwen38-flash.service"},
            {"verb": "restart", "unit": "../../etc/shadow"},
            {"verb": "restart", "unit": "qwen38-flash"},          # no .service suffix
            {"verb": "start", "unit": "docker.service"},          # not ours
            {"verb": "disable", "unit": "qwen38-flash.service"},  # disable is the lanes beside's alone too
            {"verb": "enable", "unit": "qwen38-flash.service"},   # enable is the lanes beside's alone
            {"verb": "enable", "unit": "qwen38-sglang.service"},  # (an engine lane takes the boot by its switch)
            {"verb": None, "unit": None},
            {},
        ]
        for params in cases:
            code, out = self.cp.start_action("unit", params)
            self.assertEqual(code, 400, f"{params} was accepted")
            self.assertTrue(out["error"].startswith("invalid"), out)

    def test_a_switch_target_outside_the_enum_is_a_400(self):
        for target in ("stock; id", "../stock", "flash-nvda ", "gpt5", "", None):
            code, _ = self.cp.start_action("switch", {"target": target})
            self.assertEqual(code, 400, f"{target!r} was accepted")

    def test_extra_parameters_are_ignored_not_forwarded(self):
        code, out = self.cp.start_action("smoke", {"evil": "; rm -rf /"})
        self.assertEqual(code, 202, out)
        self.assertNotIn("evil", json.dumps(out))

    def test_only_one_job_runs_at_a_time(self):
        code, first = self.cp.start_action("smoke", {})
        self.assertEqual(code, 202, first)
        code, second = self.cp.start_action("smoke", {})
        self.assertEqual(code, 409, second)
        self.assertEqual(second["error"], "busy")

    def test_a_started_job_is_audited_with_its_exact_argv(self):
        log = self.tmp / "cockpit-audit.log"
        before = log.read_text() if log.exists() else ""
        code, out = self.cp.start_action("fit_opencode", {})
        self.assertEqual(code, 202, out)
        for _ in range(100):
            if log.exists() and len(log.read_text()) > len(before):
                break
            time.sleep(0.02)
        added = log.read_text()[len(before):]
        self.assertIn("job_start", added)
        rec = [json.loads(ln) for ln in added.splitlines() if ln.strip()]
        starts = [r for r in rec if r.get("kind") == "job_start"]
        self.assertTrue(starts, added)
        self.assertEqual(starts[0]["action"], "fit_opencode")
        self.assertTrue(starts[0]["dry_run"], "the audit line does not say it was a dry run")
        # the argv itself, which the name promises and nothing read (found in review,
        # 2026-09-24): an audit that recorded None passed
        self.assertEqual(starts[0]["argv"],
                         ["python3", str(self.cp.REPO_DIR / "oc-fit-limits.py"), "--restart-agent"])
        self.assertEqual(starts[0]["argv"], out["argv"], "the audit and the answer disagree")


class UpdateCheck(Base):
    """An update nobody is told about is an update nobody installs. The answer existed
    before this behind a button in a tab; what is tested here is that it is now a fact
    the cockpit volunteers, that it never claims an update that is not there, and that a
    box with no network says so instead of looking broken."""

    def setUp(self):
        super().setUp()
        self.cp._RELEASE.update(latest=None, ts=0.0, fails=0, answered=False)

    def tearDown(self):
        self.cp._RELEASE.update(latest=None, ts=0.0, fails=0, answered=False)
        self.cp.UPDATE_CHECK = True

    def test_a_version_number_is_read_as_numbers_not_as_a_string(self):
        """v1.9.0 sorts after v1.15.0 as text, which would announce an update that is
        eleven releases old."""
        self.assertEqual(self.cp._semver("v1.15.2"), (1, 15, 2))
        self.assertEqual(self.cp._semver("1.15"), (1, 15, 0))
        self.assertGreater(self.cp._semver("v1.15.0"), self.cp._semver("v1.9.0"))
        for bad in ("main", "", None, "v1.15.2-rc1", "latest"):
            self.assertIsNone(self.cp._semver(bad), bad)

    def _with_latest(self, tag, installed="v1.15.0", described="v1.0.0"):
        """`installed` is the release the last install recorded in installed.json (none when
        empty) and the one the checkout's CHANGELOG names; `described` is what its tags say,
        which since v1.20.2 the clone's release reads only when the file names none."""
        self.cp._get_json = lambda url, timeout=5.0: {"tag_name": tag}
        real_run, real_release = self.cp.run, self.cp._release
        self.cp.run = lambda argv, **k: described if "describe" in argv else real_run(argv, **k)
        self.cp._release = lambda: installed.lstrip("v") if installed else "unknown"
        rec = self.cp.CONFIG_DIR / "installed.json"
        if installed:
            rec.write_text(json.dumps({"schema": 1, "release": installed, "path": "full", "choices": {}}))
        try:
            return self.cp.collect_update()
        finally:
            self.cp.run, self.cp._release = real_run, real_release
            rec.unlink(missing_ok=True)

    def test_the_release_a_box_runs_is_the_one_its_files_name_not_its_tags(self):
        """get.sh fetched main and no tag, so a box updated by the one-liner described
        itself as the release it was first cloned at, and the cockpit announced the release
        it ran as an update (v1.19.0 on the reference box running v1.20.1, 2026-10-01)."""
        out = self._with_latest("v1.20.1", installed="v1.20.1", described="v1.19.0")
        self.assertEqual(out["installed"], "v1.20.1")
        self.assertFalse(out["behind"])

    def test_a_checkout_that_names_no_release_falls_back_on_its_tags(self):
        out = self._with_latest("v1.20.1", installed="", described="v1.19.0")
        self.assertEqual(out["clone"], "v1.19.0")
        # and nothing recorded what the services run: a release before v1.36.0, which
        # claims nothing against v1.20.1 (2026-10-17)
        self.assertEqual(out["installed"], "before v1.36.0")
        self.assertFalse(out["behind"])

    def test_a_newer_published_release_is_reported_as_behind(self):
        out = self._with_latest("v1.15.2")
        self.assertTrue(out["behind"])
        self.assertEqual(out["latest"], "v1.15.2")
        self.assertEqual(out["installed"], "v1.15.0")

    def test_the_same_release_is_not_an_update(self):
        self.assertFalse(self._with_latest("v1.15.0")["behind"])

    def test_a_box_ahead_of_the_newest_tag_is_never_nagged(self):
        """This repo is developed on a box that runs it, and that box is regularly ahead
        of the newest published tag. A plain inequality would nag it forever."""
        self.assertFalse(self._with_latest("v1.15.0", installed="v1.16.0")["behind"])

    def test_a_tag_that_is_not_a_version_is_ignored_rather_than_compared(self):
        out = self._with_latest("nightly")
        self.assertFalse(out["behind"])
        self.assertIsNone(out["latest"])

    def test_no_network_says_unknown_and_never_behind(self):
        def boom(url, timeout=5.0):
            raise OSError("no route to host")

        self.cp._get_json = boom
        out = self.cp.collect_update()
        self.assertIsNone(out["latest"])
        self.assertFalse(out["behind"])
        self.assertGreaterEqual(self.cp._RELEASE["fails"], 1)

    def test_a_failing_check_backs_off_instead_of_asking_every_tier(self):
        calls = []

        def boom(url, timeout=5.0):
            calls.append(1)
            raise OSError("offline")

        self.cp._get_json = boom
        for _ in range(5):
            self.cp.collect_update()
        self.assertEqual(len(calls), 1, "an offline box asked GitHub once per collection")

    def test_the_first_retry_after_a_failure_is_a_minute_not_an_hour(self):
        """This unit starts in the same second network-online.target does, so the probe
        most likely to fail is the first one of a fresh boot. An hour-scale first step
        left a rebooted box unable to learn about an update for two hours (measured on
        the reference box, 2026-09-22): the box that most needs the check is the one that
        just came back."""
        calls = []

        def boom(url, timeout=5.0):
            calls.append(time.time())
            raise OSError("no route to host")

        self.cp._get_json = boom
        self.cp.collect_update()
        self.assertEqual(len(calls), 1)
        # one failure: the next probe is due a minute later, not an hour
        self.cp._RELEASE["ts"] = time.time() - 61
        self.cp.collect_update()
        self.assertEqual(len(calls), 2, "a box that failed once waited more than a minute")
        # and it keeps doubling rather than hammering
        self.cp._RELEASE["ts"] = time.time() - 61
        self.cp.collect_update()
        self.assertEqual(len(calls), 2, "the second failure did not back off")

    def test_the_operator_can_turn_the_outbound_check_off(self):
        asked = []
        self.cp._get_json = lambda url, timeout=5.0: (asked.append(url), {"tag_name": "v9.9.9"})[1]
        self.cp.UPDATE_CHECK = False
        out = self.cp.collect_update()
        self.assertEqual(asked, [], "COCKPIT_UPDATE_CHECK=0 still called GitHub")
        self.assertIs(out["checked"], False)
        self.assertNotIn("latest", out)

    def test_code_older_than_the_files_on_disk_is_reported(self):
        self.cp.CODE_AT_START = dict(self.cp.code_fingerprint())
        self.cp.CODE_AT_START["static/js/base.js"] = "0:0"
        self.cp.UPDATE_CHECK = False
        self.assertIn("static/js/base.js", self.cp.collect_update().get("stale_code", []))


class SystemOneRoute(Base):
    """The Decide tab is a browser sending someone else's state to a lane. Two
    things matter and neither is the answer: the serving key never leaves this process,
    and the browser cannot choose anything but the state and the questions."""

    def test_the_run_route_needs_a_session_and_a_csrf_token(self):
        st, _, _ = self.req("POST", "/api/systemone", {"state": "s", "questions": {"q": {}}})
        self.assertEqual(st, 401, "a typed decision was accepted with no session")
        cookie = self.login()
        st, _, body = self.req("POST", "/api/systemone",
                               {"state": "s", "questions": {"q": {}}}, cookie=cookie)
        self.assertEqual(st, 403, body)

    def test_a_call_with_nothing_to_ask_is_refused_before_the_proxy(self):
        cookie = self.login()
        for payload, why in (({"state": "", "questions": {"q": {"type": "noul"}}}, "empty state"),
                             ({"state": "s", "questions": {}}, "no question"),
                             ({"state": "s", "questions": []}, "questions as a list"),
                             ({"state": 5, "questions": {"q": {}}}, "a state that is not text")):
            payload["csrf"] = self.csrf(cookie)
            st, _, body = self.req("POST", "/api/systemone", payload, cookie=cookie)
            self.assertEqual(st, 400, f"{why} was forwarded: {body}")

    def test_the_state_it_takes_is_the_same_in_every_script(self):
        # 48,000 characters promised, 65,536 bytes of body taken: 22,000 Chinese characters or 33,000 accented ones got
        # "body too large", which names no limit (found in an audit, 2026-11-30)
        cookie = self.login()
        n = self.cp.SYSTEMONE_MAX_STATE
        questions = {f"q{i}": {"type": "noul", "instructions": "x" * 900} for i in range(40)}
        for ch in ("x", "\u00e9", "\u0436", "\u6f22", "\U0001f600", "\n"):
            with self.subTest(character=ch):
                raw = json.dumps({"state": "a" + ch * (n - 1), "questions": questions, "csrf": self.csrf(cookie)}, ensure_ascii=False).encode()
                st, _, data = self.req("POST", "/api/systemone", raw_body=raw, cookie=cookie, headers={"Content-Type": "application/json"})
                self.assertNotIn(st, (400, 413), data[:200])
                raw = json.dumps({"state": "a" + ch * n, "questions": questions, "csrf": self.csrf(cookie)}, ensure_ascii=False).encode()
                st, _, data = self.req("POST", "/api/systemone", raw_body=raw, cookie=cookie, headers={"Content-Type": "application/json"})
                self.assertEqual(st, 400)
                self.assertIn(f"at most {n} characters", json.loads(data)["error"])

    def test_a_body_past_the_route_is_told_the_limit(self):
        cookie = self.login()
        st, _, data = self.req("POST", "/api/systemone", raw_body=b"x" * 400_000, cookie=cookie, headers={"Content-Type": "application/json"})
        self.assertEqual(st, 413)
        self.assertIn("at most 48000 characters", json.loads(data)["error"])

    def test_a_state_past_the_cap_is_refused_with_the_number(self):
        cookie = self.login()
        big = {"state": "x" * (self.cp.SYSTEMONE_MAX_STATE + 1),
               "questions": {"q": {"type": "noul", "instructions": "i"}},
               "csrf": self.csrf(cookie)}
        st, _, body = self.req("POST", "/api/systemone", big, cookie=cookie)
        self.assertEqual(st, 400)
        self.assertIn(str(self.cp.SYSTEMONE_MAX_STATE), json.loads(body)["error"])

    def test_the_browser_chooses_the_state_and_the_questions_and_nothing_else(self):
        """A page that could name the path or the key would be a page that can reach
        anything this process can reach."""
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["body"] = json.loads(req.data)
            seen["auth"] = req.headers.get("Authorization")
            raise self.cp.urllib.error.HTTPError(req.full_url, 422, "x", {}, None)

        cookie = self.login()
        real = self.cp.urllib.request.urlopen
        self.cp.urllib.request.urlopen = fake_urlopen
        try:
            self.req("POST", "/api/systemone",
                     {"state": "s", "questions": {"q": {"type": "noul", "instructions": "i"}},
                      "model": "jev-latest", "path": "/v1/chat/completions",
                      "upstream": "http://evil.example", "csrf": self.csrf(cookie)},
                     cookie=cookie)
        finally:
            self.cp.urllib.request.urlopen = real
        self.assertTrue(seen["url"].endswith("/v1/systemone"), seen["url"])
        self.assertNotIn("evil", seen["url"])
        self.assertEqual(set(seen["body"]), {"state", "questions", "model"})
        self.assertTrue(seen["auth"].startswith("Bearer "))

    def a_text_lane_is_ready(self):
        """The probe is only sent with a text lane up; without one the answer is its own
        test (test_page_facts.SystemOneIsAnsweredByATextLane)."""
        with self.cp.LIFE_LOCK:
            saved = dict(self.cp.LIFE.get("states", {}))
            self.cp.LIFE["states"] = {"qwen38-sglang.service": "ready"}

        def restore():
            with self.cp.LIFE_LOCK:
                self.cp.LIFE["states"] = saved
        self.addCleanup(restore)

    def test_the_probe_reports_a_proxy_that_does_not_serve_the_route(self):
        """A cockpit whose proxy predates v6.19 must say so rather than look broken."""
        def fake_urlopen(req, timeout=None):
            raise self.cp.urllib.error.HTTPError(req.full_url, 404, "x", {}, None)

        self.a_text_lane_is_ready()
        real = self.cp.urllib.request.urlopen
        self.cp.urllib.request.urlopen = fake_urlopen
        try:
            self.cp.SYSTEMONE_CACHE.update(data=None, ts=0.0)
            out = self.cp.systemone_available(max_age=0.0)
        finally:
            self.cp.urllib.request.urlopen = real
            self.cp.SYSTEMONE_CACHE.update(data=None, ts=0.0)
        self.assertFalse(out["available"])
        self.assertIn("v6.19", out["reason"])

    def test_the_probe_reads_a_schema_refusal_as_the_route_being_served(self):
        def fake_urlopen(req, timeout=None):
            raise self.cp.urllib.error.HTTPError(req.full_url, 422, "x", {}, None)

        self.a_text_lane_is_ready()
        real = self.cp.urllib.request.urlopen
        self.cp.urllib.request.urlopen = fake_urlopen
        try:
            self.cp.SYSTEMONE_CACHE.update(data=None, ts=0.0)
            out = self.cp.systemone_available(max_age=0.0)
        finally:
            self.cp.urllib.request.urlopen = real
            self.cp.SYSTEMONE_CACHE.update(data=None, ts=0.0)
        self.assertTrue(out["available"])
        self.assertEqual(out["reason"], "")


class _LaneAnswer:
    """What urllib.request.urlopen returns, with the context manager image_call and
    transcribe_call use around it."""

    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeLane:
    """Stands in for urllib.request.urlopen in front of the transcribe lane: records the
    request, answers like llama-server does ({"type": "transcript.text.done", "text": ...})."""

    def __init__(self, answer=None, error=None):
        self.seen = []
        self.answer = {"type": "transcript.text.done", "text": "bonjour le monde",
                       "usage": {"type": "tokens", "input_tokens": 40, "output_tokens": 3, "total_tokens": 43}} \
            if answer is None else answer
        self.error = error

    def __call__(self, req, timeout=None):
        self.seen.append(req)
        if self.error is not None:
            raise self.error
        return _LaneAnswer(json.dumps(self.answer).encode())


class TheTranscribeRelay(Base):
    """The Transcription tab is a browser sending one audio file to the NVIDIA Nemotron
    Transcribe lane on its own port. The route relays it with the box's key read here, so the
    key never reaches the page, and bounds the file before it is read."""

    # a small RIFF/WAVE header plus samples: the lane sniffs the magic bytes, not the size
    AUDIO = ("data:audio/wav;base64,"
             + base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x10" * 16 + b"data" + b"\x01\x02" * 32).decode())

    def declared_only(self, path, length):
        """The status a POST gets for its declared length alone: its body never comes."""
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        try:
            s.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {length}\r\n\r\n".encode())
            head = s.recv(4096)
        except socket.timeout:
            head = b""
        finally:
            s.close()
        return int(head.split()[1]) if head.startswith(b"HTTP/1.1 ") else None

    def with_lane(self, lane):
        real = self.cp.urllib.request.urlopen
        self.cp.urllib.request.urlopen = lane
        self.addCleanup(setattr, self.cp.urllib.request, "urlopen", real)

    def post_tr(self, body, cookie):
        body = dict(body)
        body["csrf"] = self.csrf(cookie)
        return self.req("POST", "/api/transcribe", body, cookie=cookie)

    def test_the_status_route_reports_the_lane_for_the_tab(self):
        st, _, _ = self.req("GET", "/api/transcribe")
        self.assertEqual(st, 401)
        # no unit file of its own in this tmp: the box the tests run on has one
        saved = self.cp.TRANSCRIBE_UNIT_PATH
        self.cp.TRANSCRIBE_UNIT_PATH = self.tmp / "no-such-unit.service"
        self.addCleanup(setattr, self.cp, "TRANSCRIBE_UNIT_PATH", saved)
        cookie = self.login()
        st, _, data = self.req("GET", "/api/transcribe", cookie=cookie)
        self.assertEqual(st, 200)
        out = json.loads(data)
        self.assertEqual(out["unit"], "qwen38-transcribe.service")
        self.assertEqual(out["port"], 30036)          # no unit file: the fallback
        self.assertFalse(out["installed"])
        self.assertFalse(out["available"])

    def test_the_status_route_reports_the_lock(self):
        # the page reads "busy" to say another transcription is running on the lane
        cookie = self.login()
        saved = self.cp.TRANSCRIBE_UNIT_PATH
        self.cp.TRANSCRIBE_UNIT_PATH = self.tmp / "no-such-unit.service"
        self.addCleanup(setattr, self.cp, "TRANSCRIBE_UNIT_PATH", saved)
        st, _, data = self.req("GET", "/api/transcribe", cookie=cookie)
        self.assertEqual(st, 200)
        self.assertIs(json.loads(data)["busy"], False)
        self.cp.TRANSCRIBE_LOCK.acquire()
        try:
            st, _, data = self.req("GET", "/api/transcribe", cookie=cookie)
        finally:
            self.cp.TRANSCRIBE_LOCK.release()
        self.assertEqual(st, 200)
        self.assertIs(json.loads(data)["busy"], True)

    def test_the_post_needs_a_session_and_a_csrf_token(self):
        st, _, _ = self.req("POST", "/api/transcribe", {"audio": self.AUDIO})
        self.assertEqual(st, 401, "an audio file was accepted with no session")
        cookie = self.login()
        st, _, body = self.req("POST", "/api/transcribe", {"audio": self.AUDIO}, cookie=cookie)
        self.assertEqual((st, json.loads(body)), (403, {"error": "csrf"}))

    def test_the_cap_is_refused_before_the_body_is_read(self):
        # declared alone, no session: the cap is checked before the auth and before any read
        self.assertEqual(self.declared_only("/api/transcribe", self.cp.TRANSCRIBE_MAX_POST + 1), 413)
        self.assertEqual(self.declared_only("/api/transcribe", 30_000_000), 401)
        self.assertEqual(self.declared_only("/api/action", self.cp.TRANSCRIBE_MAX_POST + 1), 413,
                         "the transcribe cap leaked onto the other routes")

    def test_bad_payloads_are_refused_before_the_lane_is_called(self):
        cookie = self.login()
        lane = FakeLane()
        self.with_lane(lane)
        cases = [
            ({}, "no audio"),
            ({"audio": "RIFF...."}, "not a data URL"),
            ({"audio": "data:audio/wav;base64,"}, "empty base64"),
            ({"audio": "data:audio/wav;base64,!!!not base64!!!"}, "invalid base64"),
            ({"audio": "data:audio/wav;base64," + base64.b64encode(b"").decode()}, "empty file"),
            ({"audio": self.AUDIO, "language": "fr; rm -rf /"}, "language as a prompt injection"),
            ({"audio": self.AUDIO, "language": 5}, "language not a string"),
        ]
        for body, why in cases:
            st, _, data = self.post_tr(body, cookie)
            self.assertEqual(st, 400, f"{why} was forwarded: {data}")
        self.assertEqual(lane.seen, [], "a refused payload reached the lane")
        # a language of two or three lowercase letters is what llama-server puts in its prompt
        st, _, _ = self.post_tr({"audio": self.AUDIO, "language": "fr"}, cookie)
        self.assertEqual(st, 200)
        self.assertEqual(len(lane.seen), 1)
        # empty language is the auto detect
        st, _, _ = self.post_tr({"audio": self.AUDIO, "language": ""}, cookie)
        self.assertEqual(st, 200)
        self.assertEqual(len(lane.seen), 2)

    def test_the_audio_cap_is_the_decoded_size_with_the_number(self):
        cookie = self.login()
        lane = FakeLane()
        self.with_lane(lane)
        saved = self.cp.TRANSCRIBE_MAX_AUDIO
        self.cp.TRANSCRIBE_MAX_AUDIO = 1024
        self.addCleanup(setattr, self.cp, "TRANSCRIBE_MAX_AUDIO", saved)
        big = "data:audio/wav;base64," + base64.b64encode(b"\x00" * 2048).decode()
        st, _, data = self.post_tr({"audio": big}, cookie)
        self.assertEqual(st, 400)
        self.assertIn("1024", json.loads(data)["error"])
        self.assertEqual(lane.seen, [])

    def test_a_mime_that_breaks_the_multipart_headers_is_refused(self):
        # the data URL's MIME lands in the multipart part's Content-Type header on its way to
        # the lane, so it is a whitelist (the types the lane reads), never a pass-through: a CRLF
        # in it would inject whole headers, and a hostile file name must not either
        cookie = self.login()
        lane = FakeLane()
        self.with_lane(lane)
        evil = "data:audio/wav\r\nX-Injected: yes;base64," + base64.b64encode(b"RIFF....WAVE").decode()
        st, _, data = self.post_tr({"audio": evil, "filename": 'a\r\nX-Evil: 1.wav'}, cookie)
        self.assertEqual(st, 400, f"an injectable MIME was forwarded: {data}")
        self.assertEqual(lane.seen, [], "the injected payload reached the lane")
        # every type the lane reads is accepted, and sent as a clean lowercased Content-Type
        for mime in ("audio/wav", "audio/x-wav", "audio/wave", "audio/mpeg", "audio/mp3",
                     "audio/flac", "audio/x-flac", "application/flac", "application/x-flac", "AUDIO/WAV"):
            st, _, data = self.post_tr(
                {"audio": f"data:{mime};base64," + base64.b64encode(b"RIFF....").decode()}, cookie)
            self.assertEqual(st, 200, f"{mime} was refused: {data}")
        line = lane.seen[-1].data.split(b"Content-Type: ", 1)[1].split(b"\r\n", 1)[0]
        self.assertEqual(line, b"audio/wav")
        self.assertFalse(any(b"X-Injected" in r.data or b"X-Evil" in r.data for r in lane.seen),
                         "an injected header reached the lane")
        # anything else is refused, base64 or not
        for mime in ("audio/webm", "audio/ogg", "audio/mp4", "text/plain", "", "audio/wav\r\nX: y"):
            st, _, _ = self.post_tr(
                {"audio": f"data:{mime};base64," + base64.b64encode(b"RIFF....").decode()}, cookie)
            self.assertEqual(st, 400, f"{mime!r} was forwarded")
        self.assertEqual(len(lane.seen), 10)

    def test_the_call_reaches_the_lane_with_the_box_key_and_the_file(self):
        cookie = self.login()
        lane = FakeLane()
        self.with_lane(lane)
        st, _, data = self.post_tr({"audio": self.AUDIO, "language": "fr", "filename": "meeting.wav"}, cookie)
        self.assertEqual(st, 200, data[:300])
        out = json.loads(data)
        self.assertEqual(out["text"], "bonjour le monde")
        self.assertEqual(out["usage"]["total_tokens"], 43)
        self.assertNotIn(API_KEY, data.decode(), "the box key came back to the browser")
        req = lane.seen[0]
        self.assertEqual(req.full_url, CLOSED + "/v1/audio/transcriptions")
        self.assertEqual(req.headers.get("Authorization"), "Bearer " + API_KEY)
        body = req.data
        self.assertIn(b'name="file"; filename="meeting.wav"', body)
        self.assertIn(b"RIFF", body)                                   # the audio bytes themselves
        self.assertIn(b'name="language"\r\n\r\nfr\r\n', body)
        self.assertIn(b'name="response_format"\r\n\r\njson\r\n', body)
        self.assertNotIn(API_KEY.encode(), body)                       # the key is a header, not a field
        # a hostile file name is reduced to plain characters, not refused and not passed through
        st, _, _ = self.post_tr({"audio": self.AUDIO, "filename": 'x"; evil\r\nX: y.wav'}, cookie)
        self.assertEqual(st, 200)
        line = lane.seen[-1].data.split(b'name="file"', 1)[1].split(b"\r\n", 1)[0]
        self.assertEqual(line, b'; filename="x___evil__X__y.wav"')

    def test_a_lane_refusal_is_passed_on_as_it_is(self):
        cookie = self.login()
        self.with_lane(FakeLane(error=self.cp.urllib.error.HTTPError(
            CLOSED + "/v1/audio/transcriptions", 400, "x", {},
            __import__("io").BytesIO(b'{"detail": "Unable to read WAV audio file from buffer"}'))))
        st, _, data = self.post_tr({"audio": self.AUDIO}, cookie)
        self.assertEqual(st, 400)
        self.assertIn("WAV", json.loads(data)["refused"]["detail"])

    def test_a_lane_401_is_a_lane_error_not_a_session_expiry(self):
        # the lane answers 401 when its key is not the box's (its key file changed while it runs):
        # the page reads any 401 as an expired session and sends the user to the login, so the
        # relay dresses it as a lane error (502) that says what happened
        cookie = self.login()
        self.with_lane(FakeLane(error=self.cp.urllib.error.HTTPError(
            CLOSED + "/v1/audio/transcriptions", 401, "x", {},
            __import__("io").BytesIO(b'{"detail": "invalid api key"}'))))
        st, _, data = self.post_tr({"audio": self.AUDIO}, cookie)
        self.assertEqual(st, 502, f"a lane 401 leaked as a session expiry: {st} {data}")
        out = json.loads(data)
        self.assertIn("key", out["error"])
        self.assertIn("401", out["error"])
        self.assertNotIn(API_KEY, data.decode(), "the box key came back to the browser")

    def test_a_lane_that_does_not_answer_says_how_to_start_it(self):
        cookie = self.login()
        self.with_lane(FakeLane(error=OSError("connection refused")))
        st, _, data = self.post_tr({"audio": self.AUDIO}, cookie)
        self.assertEqual(st, 502)
        out = json.loads(data)
        self.assertIn("Load", out["error"])
        self.assertIn("transcribe", out["error"])
        self.assertNotIn(API_KEY, json.dumps(out))

    def test_one_transcription_at_a_time(self):
        cookie = self.login()
        lane = FakeLane()
        self.with_lane(lane)
        self.cp.TRANSCRIBE_LOCK.acquire()
        try:
            st, _, data = self.post_tr({"audio": self.AUDIO}, cookie)
        finally:
            self.cp.TRANSCRIBE_LOCK.release()
        self.assertEqual(st, 409)
        self.assertEqual(lane.seen, [])

    def test_the_lock_is_taken_before_anything_is_decoded(self):
        # while the lane is busy, a second request is refused at once: its base64 is not even
        # decoded (up to 64 MB would be held on the unified memory this process shares with the
        # lane), nor the multipart body built (up to about 90 MB more)
        cookie = self.login()
        lane = FakeLane()
        self.with_lane(lane)
        real = self.cp.base64.b64decode
        def forbidden(*a, **k):
            raise AssertionError("base64 was decoded while the lane was busy")
        self.cp.base64.b64decode = forbidden
        self.addCleanup(setattr, self.cp.base64, "b64decode", real)
        self.cp.TRANSCRIBE_LOCK.acquire()
        try:
            st, _, data = self.post_tr({"audio": self.AUDIO}, cookie)
            self.assertEqual(st, 409, data)
            st, _, data = self.post_tr({"audio": "data:audio/wav;base64,!!!not base64!!!"}, cookie)
            self.assertEqual(st, 409, f"an invalid payload was decoded before the lock: {data}")
        finally:
            self.cp.TRANSCRIBE_LOCK.release()
        self.assertEqual(lane.seen, [])


class TheOcrRoutes(Base):
    """The OCR view's two routes: a document relayed to the OCR lane's front and its pages streamed back, and its Markdown saved
    for the agent. Both behind the session and the CSRF token, the document's cap checked before its body is read, two documents
    relayed at once at most (their bodies are held here while they are read), and nothing sent while the lane is not ready."""

    PDF = "data:application/pdf;base64,JVBERi0xLjcK"

    def lane(self):
        """The lane's front on a port of its own, named by a unit as the installer writes it, and ready for the lifecycle."""
        import http.server

        class Front(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            seen = []

            def log_message(self, *a):
                pass

            def do_GET(self):
                out = json.dumps({"object": "list", "data": [{"id": "ovisocr3", "object": "model",
                                                               "modes": ["document", "markdown", "summary"]}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_POST(self):
                Front.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b'data: {"type": "page", "page": {"index": 0, "markdown": "# A"}}\n\ndata: {"type": "done"}\n\n')
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Front)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        unit = self.cp.OCR_UNIT_PATH
        unit.write_text(f"ExecStart=/bin/bash -c '/usr/bin/python3 -I -B /x/ocr-server.py --host 127.0.0.1 --port {srv.server_address[1]} "
                        "--engine http://127.0.0.1:30034 & front=$!; /usr/bin/docker run --rm --name qwen38-ocr img --port 30034 & engine=$!'\n")
        self.addCleanup(unit.unlink)
        with self.cp.LIFE_LOCK:
            self.cp.LIFE["states"][self.cp.OCR_UNIT] = "ready"
        self.addCleanup(lambda: self.cp.LIFE["states"].pop(self.cp.OCR_UNIT, None))
        return Front

    def post(self, path, body, cookie):
        return self.req("POST", path, {**body, "csrf": self.csrf(cookie)}, cookie=cookie)

    def test_the_status_says_the_lane_and_what_it_serves(self):
        self.assertEqual(self.req("GET", "/api/ocr")[0], 401)
        cookie = self.login()
        out = json.loads(self.req("GET", "/api/ocr", cookie=cookie)[2])
        self.assertEqual((out["installed"], out["available"], out["port"], out["modes"]), (False, False, 30032, []))
        self.lane()
        out = json.loads(self.req("GET", "/api/ocr", cookie=cookie)[2])
        self.assertEqual((out["installed"], out["available"], out["model"]), (True, True, "ovisocr3"))
        self.assertEqual(out["modes"], ["document", "markdown"], "a mode this view does not know was offered")

    def test_a_document_is_relayed_and_its_pages_stream_back(self):
        front = self.lane()
        cookie = self.login()
        st, hdrs, data = self.post("/api/ocr", {"document": self.PDF, "name": "a.pdf", "mode": "markdown"}, cookie)
        self.assertEqual(st, 200, data[:300])
        self.assertTrue(hdrs["Content-Type"].startswith("text/event-stream"))
        self.assertIn(b'"markdown": "# A"', data)
        self.assertEqual(front.seen[-1]["document"], {"type": "document_url", "document_url": self.PDF, "document_name": "a.pdf"})
        self.assertNotIn("csrf", front.seen[-1])

    def test_session_csrf_and_the_lane_come_before_anything_is_sent(self):
        front = self.lane()
        self.assertEqual(self.req("POST", "/api/ocr", {"document": self.PDF})[0], 401)
        cookie = self.login()
        st, _, body = self.req("POST", "/api/ocr", {"document": self.PDF}, cookie=cookie)
        self.assertEqual((st, json.loads(body)), (403, {"error": "csrf"}))
        self.assertEqual(self.post("/api/ocr", {"document": "data:text/html;base64,PGI+"}, cookie)[0], 400)
        with self.cp.LIFE_LOCK:
            self.cp.LIFE["states"][self.cp.OCR_UNIT] = "loading-weights"
        self.assertEqual(self.post("/api/ocr", {"document": self.PDF}, cookie)[0], 409)
        self.assertEqual(front.seen, [], "a document reached the lane past a refusal")

    def test_a_third_document_at_once_is_refused_before_its_body_is_read(self):
        front = self.lane()
        cookie = self.login()
        token = self.csrf(cookie)
        self.assertTrue(self.cp.OCR_SLOTS.acquire(blocking=False))
        self.assertTrue(self.cp.OCR_SLOTS.acquire(blocking=False))
        try:
            st, _, body = self.req("POST", "/api/ocr", {"document": self.PDF, "csrf": token}, cookie=cookie)
        finally:
            self.cp.OCR_SLOTS.release()
            self.cp.OCR_SLOTS.release()
        self.assertEqual(st, 429)
        self.assertTrue(json.loads(body)["busy"])
        self.assertEqual(front.seen, [])
        self.assertEqual(self.post("/api/ocr", {"document": self.PDF}, cookie)[0], 200, "a slot was not given back")

    def test_the_cap_is_checked_before_the_body_is_read(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        try:
            s.sendall(f"POST /api/ocr HTTP/1.1\r\nHost: x\r\nContent-Length: {self.cp.ocr_view.MAX_POST + 1}\r\n\r\n".encode())
            head = s.recv(4096)
        finally:
            s.close()
        self.assertTrue(head.startswith(b"HTTP/1.1 413"), head[:60])

    def test_the_markdown_is_saved_for_the_agent_in_a_file_of_the_users_own(self):
        was = self.cp.ocr_view.SAVE_DIR
        self.cp.ocr_view.SAVE_DIR = self.tmp / "ocr"
        self.addCleanup(setattr, self.cp.ocr_view, "SAVE_DIR", was)
        cookie = self.login()
        self.assertEqual(self.req("POST", "/api/ocr/save", {"name": "a.pdf", "markdown": "# A"}, cookie=cookie)[0], 403)
        st, _, body = self.post("/api/ocr/save", {"name": "a.pdf", "markdown": "# A"}, cookie)
        self.assertEqual(st, 200, body)
        out = json.loads(body)
        self.assertEqual(Path(out["path"]), self.tmp / "ocr" / "a.md")
        self.assertEqual((self.tmp / "ocr" / "a.md").read_text(), "# A\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
