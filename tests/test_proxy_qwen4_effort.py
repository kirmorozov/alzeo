#!/usr/bin/env python3
"""The Qwen4 35B-A3B lane (decisions 1703 and 1707, 2026-12-04): Qwen's tokenizer for Qwen4 (encoding_qwen4.py, the one
the lane serves with) takes the reasoning efforts xhigh, high, low and off alone, and raises on any other ("unsupported
reasoning_effort value"), medium included, which most clients send, as the family's Jinja template did on SGLang 1.0.0 (a
400, "Unexpected reasoning effort medium. Supported efforts are xhigh, high, low and off.", measured 2026-12-04). The box
maps the levels clients send onto those four as SGLang's cookbook does (none off, minimal and low low, medium and high
high, xhigh, max and ultra xhigh),
written in chat_template_kwargs (SGLang's enum has no "off"); an off level sets enable_thinking false beside it, over the
request's own, and a level that keeps the reasoning leaves a request's enable_thinking false alone (the tokenizer raises on
the two disagreeing). Every other lane, route or doubt goes as it came. And POST /v1/systemone is refused on a Qwen4 lane
(decision 1713): nothing of it is measured there, and its levers write Qwen3.8's chat format."""
import http.server
import io
import json
import os
import socket
import sys
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_proxy_vllm_lane import KEY, FakeVllm, _keep_env, load_proxy  # noqa: E402

QWEN4 = "qwen4-35b-a3b"
CHAT = "/v1/chat/completions"


class TheTranslation(unittest.TestCase):
    """qwen4_effort alone: what each level becomes, and what it leaves alone."""

    @classmethod
    def setUpClass(cls):
        _keep_env(cls)
        os.environ["UPSTREAM"] = "http://127.0.0.1:9"
        cls.mod = load_proxy("kproxy_qwen4_effort_pure")

    def setUp(self):
        self.mod._SERVED.update(names=(QWEN4,), engine="sglang", ts=time.time())

    def go(self, body, path=CHAT):
        raw = json.dumps(body).encode() if not isinstance(body, bytes) else body
        out, level = self.mod.qwen4_effort(raw, path)
        if level is None:
            return (json.loads(out) if out != raw else None), None
        return json.loads(out), level           # a level already in its place comes back as it was: that is a body too

    def test_every_level_a_client_sends_becomes_one_the_tokenizer_takes(self):
        want = {"none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high",
                "xhigh": "xhigh", "max": "xhigh", "ultra": "xhigh"}
        for engine in ("sglang", "vllm"):
            self.mod._SERVED.update(names=(QWEN4,), engine=engine)
            for level, sent_level in want.items():
                for where in ("top", "kwargs"):
                    with self.subTest(engine=engine, level=level, where=where):
                        body = {"model": QWEN4, "messages": [{"role": "user", "content": "hi"}]}
                        if where == "top":
                            body["reasoning_effort"] = level
                        else:
                            body["chat_template_kwargs"] = {"reasoning_effort": level}
                        sent, got = self.go(body)
                        self.assertEqual(got, level)
                        want_kw = {"reasoning_effort": sent_level, **({"enable_thinking": False} if sent_level == "off" else {})}
                        self.assertEqual(sent["chat_template_kwargs"], want_kw)
                        self.assertNotIn("reasoning_effort", sent)
                        self.assertIn(sent_level, ("xhigh", "high", "low", "off"))

    def test_the_kwargs_level_wins_over_the_top_level_one(self):
        sent, got = self.go({"model": QWEN4, "reasoning_effort": "high", "messages": [],
                             "chat_template_kwargs": {"reasoning_effort": "none", "keep": 1}})
        self.assertEqual(got, "none")
        self.assertEqual(sent["chat_template_kwargs"], {"reasoning_effort": "off", "enable_thinking": False, "keep": 1})
        self.assertNotIn("reasoning_effort", sent)

    def test_an_off_level_wins_over_the_requests_own_enable_thinking(self):
        # the tokenizer raises on enable_thinking true with reasoning_effort off
        for level in ("none", "off"):
            with self.subTest(level=level):
                sent, got = self.go({"model": QWEN4, "reasoning_effort": level, "messages": [],
                                     "chat_template_kwargs": {"enable_thinking": True}})
                self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False, "reasoning_effort": "off"})

    def test_a_level_that_keeps_it_leaves_the_requests_enable_thinking_false_alone(self):
        # the tokenizer raises on enable_thinking false with a level other than off: the request's own switch wins
        sent, got = self.go({"model": QWEN4, "reasoning_effort": "medium", "messages": [],
                             "chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(got, "medium")
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", sent)
        sent, _ = self.go({"model": QWEN4, "reasoning_effort": "max", "messages": [],
                           "chat_template_kwargs": {"enable_thinking": True}})
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": True, "reasoning_effort": "xhigh"})

    def test_another_lane_route_level_or_shape_goes_as_it_came(self):
        body = {"model": QWEN4, "reasoning_effort": "medium", "messages": []}
        for names, engine in ((("qwen3.8-27b",), "sglang"), (("qwen3.8-flash-next",), "sglang"),
                              (("qwen3.8-flash-next-fp4",), "vllm"), (("ornith-1.5-122b",), "vllm"), ((), ""),
                              (("qwen4",), "sglang"), (("my-qwen4-27b",), "sglang")):
            with self.subTest(names=names, engine=engine):
                self.mod._SERVED.update(names=names, engine=engine)
                out, level = self.mod.qwen4_effort(json.dumps(body).encode(), CHAT)
                self.assertIsNone(level)
                self.assertEqual(json.loads(out), body)
        self.mod._SERVED.update(names=(QWEN4,), engine="sglang")
        self.assertEqual(self.go(body, path="/v1/completions"), (None, None))
        self.assertEqual(self.go({"model": QWEN4, "messages": []}), (None, None))
        self.assertEqual(self.go({"model": QWEN4, "reasoning_effort": "turbo", "messages": []}), (None, None))
        self.assertEqual(self.go({"model": QWEN4, "reasoning_effort": 3, "messages": []}), (None, None))
        self.assertEqual(self.go({"model": QWEN4, "reasoning_effort": "low", "chat_template_kwargs": "x"}), (None, None))
        self.assertEqual(self.go(b'{"reasoning_effort": "medium", not json'), (None, None))
        self.assertEqual(self.go(b'["reasoning_effort"]'), (None, None))

    def test_the_qwen_none_translation_after_it_leaves_its_off_alone(self):
        # qwen_effort_none runs after it in the chain (SGLang lanes: none becomes enable_thinking false); on the Qwen4
        # lane the none is already off, and nothing turns it back
        out, level = self.mod.qwen4_effort(json.dumps({"model": QWEN4, "reasoning_effort": "none", "messages": [],
                                                       "tool_choice": "none"}).encode(), CHAT)
        again, off = self.mod.qwen_effort_none(out, CHAT)
        self.assertFalse(off)
        self.assertEqual(json.loads(again)["chat_template_kwargs"], {"enable_thinking": False, "reasoning_effort": "off"})


class TheCardsSamplingWithoutTheReasoning(unittest.TestCase):
    """Decision 1714 (Hasan, 2026-12-04): Qwen's card for Qwen4 gives a sampling set with the reasoning (temperature 1.0,
    top_p 0.95, top_k 20: the checkpoint's generation_config.json, which SGLang applies to a request that sets none) and
    one without it (temperature 0.7, top_p 0.80, top_k 20, min_p 0, presence_penalty 1.5, repetition_penalty 1.0). A
    Qwen4 chat request that turns the reasoning off and sets none of its sampling gets the three values that differ, as
    the proxy's chain runs (qwen4_effort, then qwen4_sampling); one that sets any is left as it came."""
    SET = {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}
    FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty")

    @classmethod
    def setUpClass(cls):
        _keep_env(cls)
        os.environ["UPSTREAM"] = "http://127.0.0.1:9"
        cls.mod = load_proxy("kproxy_qwen4_sampling")

    def setUp(self):
        self.mod._SERVED.update(names=(QWEN4,), engine="sglang", ts=time.time())

    def chain(self, body, path=CHAT):
        raw = json.dumps(body).encode() if not isinstance(body, bytes) else body
        out, _ = self.mod.qwen4_effort(raw, path)
        out, filled = self.mod.qwen4_sampling(out, path)
        return json.loads(out) if out != raw else None, filled

    def test_a_request_without_the_reasoning_and_no_sampling_gets_the_cards(self):
        for off in ({"reasoning_effort": "none"}, {"reasoning_effort": "off"},
                    {"chat_template_kwargs": {"reasoning_effort": "off"}},
                    {"chat_template_kwargs": {"enable_thinking": False}},
                    {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "medium"}},
                    {"chat_template_kwargs": {"enable_thinking": False}, "temperature": None}):
            with self.subTest(off=off):
                out, filled = self.chain({"model": QWEN4, "messages": [{"role": "user", "content": "hi"}], **off})
                self.assertTrue(filled)
                self.assertEqual({k: out.get(k) for k in self.SET}, self.SET)
                self.assertIs(out["chat_template_kwargs"]["enable_thinking"], False)
                for k in ("top_k", "min_p", "repetition_penalty", "frequency_penalty"):
                    self.assertNotIn(k, out)          # the checkpoint's and SGLang's own, the same in both sets

    def test_with_the_reasoning_the_checkpoints_set_stays(self):
        for on in ({}, {"reasoning_effort": "high"}, {"reasoning_effort": "minimal"},
                   {"chat_template_kwargs": {"enable_thinking": True}},
                   {"chat_template_kwargs": {"reasoning_effort": "xhigh"}}):
            with self.subTest(on=on):
                out, filled = self.chain({"model": QWEN4, "messages": [], **on})
                self.assertFalse(filled)
                self.assertFalse(out and any(k in out for k in self.SET))

    def test_a_request_that_sets_any_of_its_sampling_is_left_as_it_came(self):
        for field in self.FIELDS:
            for value in (0, 0.5):
                with self.subTest(field=field, value=value):
                    out, filled = self.chain({"model": QWEN4, "messages": [], field: value,
                                              "chat_template_kwargs": {"enable_thinking": False}})
                    self.assertFalse(filled)
                    self.assertIsNone(out)            # the very bytes it came with

    def test_another_lane_or_route_goes_as_it_came(self):
        body = {"model": QWEN4, "messages": [], "chat_template_kwargs": {"enable_thinking": False}}
        for path in ("/v1/completions", "/v1/messages", "/v1/responses", "/generate"):
            with self.subTest(path=path):
                self.assertEqual(self.chain(body, path), (None, False))
        for names in (("qwen3.8-27b",), ("inkling-2-mini",), ()):
            with self.subTest(names=names):
                self.mod._SERVED.update(names=names)
                self.assertEqual(self.chain(body), (None, False))
        self.mod._SERVED.update(names=(QWEN4,))
        for raw in (b"not json", b"[1]", json.dumps({"chat_template_kwargs": "x", "enable_thinking": False}).encode()):
            with self.subTest(raw=raw):
                self.assertEqual(self.mod.qwen4_sampling(raw, CHAT), (raw, False))


class SystemOneIsRefusedThere(unittest.TestCase):
    """Decision 1713 (Hasan, 2026-12-04): System One is measured on the 27B and the flash lanes. On a Qwen4 lane its one
    token could be a label, and still nothing of it is measured there, and its answer prefix and thinking lever write
    Qwen3.8's format: a 400 that names the lanes it serves on, never an answer that says a decision."""

    @classmethod
    def setUpClass(cls):
        _keep_env(cls)
        os.environ["UPSTREAM"] = "http://127.0.0.1:9"
        cls.mod = load_proxy("kproxy_qwen4_systemone")

    def serving(self, names, engine="sglang"):
        saved = self.mod.served_models, dict(self.mod._SERVED)
        self.mod.served_models = lambda: names
        self.mod._SERVED.update(names=names, engine=engine, ts=time.time())
        self.addCleanup(lambda: (setattr(self.mod, "served_models", saved[0]), self.mod._SERVED.clear(),
                                 self.mod._SERVED.update(saved[1])))

    def test_a_qwen4_lane_is_refused_by_every_name(self):
        for served in (QWEN4, "qwen4-27b"):
            self.serving((served,))
            for asked in ("jev-latest", "jev", served):
                with self.subTest(served=served, asked=asked):
                    with self.assertRaises(self.mod.SystemOneUsage) as e:
                        self.mod.systemone_model(asked)
                    self.assertIn(f"this box serves {served} now, a Qwen4 lane", str(e.exception))
                    self.assertIn("the 27B and the flash lanes", str(e.exception))

    def test_the_27b_and_the_flash_still_answer_it(self):
        for served in ("qwen3.8-27b", "qwen3.8-flash-next"):
            with self.subTest(served=served):
                self.serving((served,))
                self.assertEqual(self.mod.systemone_model("jev-latest"), served)


class ThroughTheProxy(unittest.TestCase):
    """A fake SGLang serving qwen4-35b-a3b behind the real proxy: the level and the sampling reach it as the chain writes
    them (_served_name runs qwen4_effort, then qwen4_sampling), each said once in the proxy's journal."""

    @classmethod
    def setUpClass(cls):
        _keep_env(cls)
        cls.engine = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
        cls.engine.daemon_threads = True
        threading.Thread(target=cls.engine.serve_forever, daemon=True).start()
        os.environ.update(UPSTREAM=f"http://127.0.0.1:{cls.engine.server_port}", KEEPALIVE_S="0.4",
                          CLIENT_IO_S="5", PROMPT_CEILING_TOKENS="0", FLASH_PROMPT_CEILING_TOKENS="0")
        cls.mod = load_proxy("kproxy_qwen4_through")
        cls.mod._api_key = lambda: KEY
        cls.lines = []
        cls.mod.log = lambda msg: cls.lines.append(f"[proxy] {msg}")
        cls.err = redirect_stderr(io.StringIO())
        cls.err.__enter__()
        cls.proxy = cls.mod.Server(("127.0.0.1", 0), cls.mod.H)
        threading.Thread(target=cls.proxy.serve_forever, daemon=True).start()
        cls.port = cls.proxy.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.err.__exit__(None, None, None)
        cls.proxy.shutdown()
        cls.proxy.server_close()
        cls.engine.shutdown()
        cls.engine.server_close()
        FakeVllm.served, FakeVllm.owner = "kolibri-1", "vllm"

    def setUp(self):
        FakeVllm.served, FakeVllm.owner = QWEN4, "sglang"
        with FakeVllm.lock:
            FakeVllm.bodies.clear()
        self.mod.invalidate_pool()
        self.mod.served_models()

    def post(self, body):
        raw = json.dumps(body).encode()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=20)
        s.sendall(f"POST {CHAT} HTTP/1.1\r\nHost: p\r\nAuthorization: Bearer {KEY}\r\n"
                  f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n".encode() + raw)
        s.settimeout(20)
        got = b""
        while True:
            c = s.recv(65536)
            if not c:
                break
            got += c
        s.close()
        self.assertTrue(got.startswith(b"HTTP/1.1 200"), got[:300])
        return FakeVllm.bodies[-1]

    def test_none_reaches_it_off_with_the_cards_sampling_for_that_mode(self):
        sent = self.post({"model": QWEN4, "reasoning_effort": "none", "max_tokens": 8,
                          "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False, "reasoning_effort": "off"})
        self.assertNotIn("reasoning_effort", sent)
        self.assertEqual({k: sent.get(k) for k in ("temperature", "top_p", "presence_penalty")},
                         {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5})
        self.assertTrue(any("relayed with the card's set for that mode" in ln for ln in self.lines), self.lines[-5:])
        self.assertTrue(any("reasoning_effort none is not a level Qwen4's tokenizer takes: relayed as reasoning_effort off"
                            in ln for ln in self.lines), self.lines[-5:])

    def test_medium_reaches_it_as_high_with_the_checkpoints_sampling(self):
        sent = self.post({"model": QWEN4, "reasoning_effort": "medium", "max_tokens": 8,
                          "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(sent["chat_template_kwargs"], {"reasoning_effort": "high"})
        self.assertFalse([k for k in ("temperature", "top_p", "presence_penalty") if k in sent], sent)

    def test_a_request_that_sets_its_sampling_keeps_it(self):
        sent = self.post({"model": QWEN4, "temperature": 0, "max_tokens": 8,
                          "chat_template_kwargs": {"enable_thinking": False},
                          "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(sent["temperature"], 0)
        self.assertNotIn("presence_penalty", sent)
        self.assertNotIn("top_p", sent)


if __name__ == "__main__":
    unittest.main()
