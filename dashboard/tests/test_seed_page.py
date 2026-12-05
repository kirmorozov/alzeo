#!/usr/bin/env python3
"""The Image and Video views say "empty is random" of the seed, and say the seed a call used (issue #77,
2026-11-27): the cockpit rolls one for an empty box and answers with it, so that a picture worth keeping
can be made again. The call copied from the page goes straight to the lane, which takes the same seed at
every call that names none: the copy says so. Same harness as test_page_behaviour.py."""
import pathlib
import subprocess
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_page_behaviour import run  # noqa: E402

IMAGE = r"""
let n = 1000;
__fetch = async (url, init) => url === '/api/csrf' ? __response(200, {token: 't'})
  : url === '/api/image/generate' ? (window.__sent = JSON.parse(init.body), n += 7,
      __response(200, {image: {data: Array.from({length: window.__sent.n || 1}, () => ({b64_json: 'AAAA'}))}, seconds: 2, seed: n}))
  : url === '/api/image' ? __response(200, {available: true, installed: true, progress: {}}) : new Promise(() => {});
feed({lifecycle: life({'qwen38-sglang.service': eng('stopped'), 'qwen38-image.service': eng('ready', {target: 'image'})})});
$('img-prompt').value = 'a cat'; imgSync();
const tags = () => [...$('img-meta').querySelectorAll('.tag')].map(t => t.textContent);
"""
VIDEO = r"""
__fetch = async (url, init) => url === '/api/csrf' ? __response(200, {token: 't'})
  : url === '/api/video' ? __response(200, {installed: true, available: true, state: 'ready', progress: {}, run: {}})
  : url === '/api/video/generate' ? (window.__sent = JSON.parse(init.body), __response(STATUS, ANSWER))
  : new Promise(() => {});
feed({lifecycle: life({'qwen38-video.service': eng('ready', {target: 'video'})})});
await vidLane(); $('vid-prompt').value = 'a fox'; vidSync();
"""


class TheSeedACallUsedIsSaid(unittest.TestCase):
    def test_an_image_says_it_and_so_does_its_history(self):
        r = run(self, IMAGE + r"""
        await imgRun(); const first = tags();
        await imgRun(); const second = tags();
        [...$('img-history').querySelectorAll('button')][1].click();
        report({first, second, again: tags(), sent: window.__sent, box: $('img-seed').value});
        """)
        self.assertIn("seed 1007", r["first"])
        self.assertIn("seed 1014", r["second"])
        self.assertIn("seed 1007", r["again"], "the one before, shown again from the history")
        self.assertNotIn("seed", r["sent"], "the box was empty: the cockpit rolls it")
        self.assertEqual(r["box"], "", "kept in the box it would make the same picture at the next try")

    def test_several_images_of_a_call_say_theirs(self):
        r = run(self, IMAGE + r"""
        $('img-n').value = '3'; imgSync();
        await imgRun(); report(tags());
        """)
        self.assertIn("seeds 1007 to 1009", r)

    def test_a_video_says_it(self):
        r = run(self, VIDEO.replace("STATUS", "200").replace("ANSWER", "{video_id: 'v1', seconds: 600, seed: 77}") + r"""
        await vidRun();
        report({meta: [...$('vid-meta').querySelectorAll('.tag')].map(t => t.textContent), sent: window.__sent});
        """)
        self.assertIn("4 s, 480p, 50 steps, seed 77", r["meta"])
        self.assertNotIn("seed", r["sent"])

    def test_a_parked_video_keeps_it_for_when_it_is_done(self):
        r = run(self, VIDEO.replace("STATUS", "504").replace("ANSWER", "{error: 'still running', video_id: 'v1', seed: 77}") + r"""
        await vidRun(); report({seed: VS.req.seed, parked: VS.parked});
        """)
        self.assertEqual(r["seed"], 77)


class TheCopiedCallSaysWhatNoSeedDoesThere(unittest.TestCase):
    SAID = "no seed in it: the lane then takes the same one at every call"

    def test_an_image_call(self):
        r = run(self, IMAGE + r"""
        const out = {};
        for (const mode of ['t2i', 'edit']) { IS.mode = mode; IS.refs = [{name: 'a.png', dataUrl: 'data:image/png;base64,AAAA', w: 1, h: 1}];
          $('img-seed').value = ''; imgCurl(); out[mode + '-empty'] = txt('img-curl');
          $('img-seed').value = '0'; imgCurl(); out[mode + '-typed'] = txt('img-curl'); }
        report(out);
        """)
        for mode in ("t2i", "edit"):
            self.assertIn(self.SAID, r[mode + "-empty"])
            self.assertNotIn(self.SAID, r[mode + "-typed"])
            # pasted in a terminal it is a comment, and the call runs
            p = subprocess.run(["bash", "-c", "curl(){ echo CALLED; }\n" + r[mode + "-empty"]],
                               capture_output=True, text=True, timeout=20)
            self.assertEqual((p.returncode, p.stdout.strip()), (0, "CALLED"), p.stderr)

    def test_a_video_call(self):
        r = run(self, VIDEO.replace("STATUS", "200").replace("ANSWER", "{}") + r"""
        $('vid-seed').value = ''; vidSync(); const empty = txt('vid-curl');
        $('vid-seed').value = '0'; vidSync(); report({empty, typed: txt('vid-curl')});
        """)
        self.assertIn(self.SAID, r["empty"])
        self.assertNotIn(self.SAID, r["typed"])


class ASeedTheBrowserWouldRoundIsRefused(unittest.TestCase):
    def test_on_the_image_view_as_on_the_video_view(self):
        r = run(self, r"""
        const seed = v => { $('img-seed').value = v; return imgProblem(); };
        report([seed('9007199254740991'), seed('9007199254740993'), seed('abc'), seed('')]);
        """)
        self.assertEqual((r[0], r[3]), ("", ""))
        self.assertIn("9,007,199,254,740,991", r[1])
        self.assertIn("whole number", r[2])


if __name__ == "__main__":
    unittest.main()
