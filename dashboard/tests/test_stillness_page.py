#!/usr/bin/env python3
"""The page of 2026-11-30, whose boxes no value moves (stability-check.mjs measures them in a browser): the parts of it a
DOM without layout can hold. What serves in three parts, its state never the one that is cut; one line of notices that is
always there, and the whole of each a press away; a lane's card with three facts in sight and the rest a press away; the lanes by kind."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_page_behaviour import css_rules, run  # noqa: E402

READY = r"""
feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
"""


class WhatServesIsInThreeParts(unittest.TestCase):
    """The capsule was sized to its text: 161 px from "Nothing is serving" to a lane's longest name, and all the head with it."""

    def test_the_state_is_an_element_of_its_own_and_the_whole_is_under_the_mouse(self):
        r = run(self, READY + r"""
        const n = $('serving-name'), parts = () => [...n.children].map(e => [e.className, e.textContent]);
        const ready = {parts: parts(), cls: n.className, title: $('serving').title, btn: txt('lanebtn'), tab: document.title};
        feed({lifecycle: life({'qwen38-sglang.service': eng('loading-weights', {elapsed: 106, eta: 212})})});
        const boots = {parts: parts(), beam: $('beam').className, width: $('beam').firstChild.style.width};
        feed({lifecycle: life({})});
        report({ready, boots, none: {parts: parts(), btn: txt('lanebtn'), primary: $('lanebtn').classList.contains('primary'), beam: $('beam').className.trim(), tab: document.title}});
        """)
        self.assertEqual(r["ready"]["parts"], [["fam", "Qwen3.8 27B"], ["ver", " NVFP4 · RadixArk"], ["sep", ", "], ["st", "ready"]])
        self.assertEqual((r["ready"]["cls"], r["ready"]["btn"], r["ready"]["tab"]), ("ok", "Change lane", "Qwen3.8 27B, ready · Alzeo"))
        self.assertTrue(r["ready"]["title"].startswith("Qwen3.8 27B NVFP4 · RadixArk, ready\n"), r["ready"]["title"])
        self.assertEqual((r["boots"]["parts"][-1], r["boots"]["beam"], r["boots"]["width"]), (["st", "loading weights"], "beam load", "50.0%"))
        self.assertEqual(r["none"], {"parts": [["fam", "Nothing is serving"]], "btn": "Load a lane", "primary": True, "beam": "beam", "tab": "Alzeo cockpit"})

    def test_it_takes_the_heads_room_and_its_state_is_never_cut(self):
        rules = {s: d.replace(" ", "") for s, m, d in css_rules() if not m}
        self.assertIn("flex:110", rules[".serving"])
        self.assertIn("flex:none", rules[".serving .what .st"])
        # the job button's place is kept while there is no job: it moved the pool's gauge by 276 px as it came
        self.assertIn("visibility:hidden", rules[".jobpip[hidden]"])


class OneLineOfNotices(unittest.TestCase):
    """A banner pushed what was under it by 120 to 420 px as it came and went."""

    def test_the_gravest_and_their_number_and_the_whole_a_press_away(self):
        r = run(self, r"""
        const line = () => ({cls: $('notices').className, strong: txt('notice-strong'), n: txt('notice-n'), off: $('notice').disabled, said: txt('notice-say'), open: $('notice').getAttribute('aria-expanded')});
        feed({config: CONFIG, units: UNITS, lifecycle: life({})}); const quiet = line();
        feed({update: {behind: true, latest: 'v9', installed: 'v8', stale_code: ['x.js']}, lifecycle: life({'qwen38-sglang.service': eng('wedged')})}); const three = line();
        $('notice').click(); const opened = line();
        document.dispatchEvent({type: 'keydown', key: 'Escape'}); const closed = {open: line().open, focus: document.activeElement === $('notice')};
        $('notice').click();
        feed({update: {}, lifecycle: life({})});
        report({quiet, three, opened, closed, after: line(), full: txt('banners')});
        """)
        self.assertEqual((r["quiet"]["cls"], r["quiet"]["strong"], r["quiet"]["off"], r["quiet"]["said"]), ("notices quiet", "Nothing to report.", True, ""))
        self.assertIn("err", r["three"]["cls"].split())
        self.assertEqual((r["three"]["strong"], r["three"]["n"]), ("Qwen3.8 27B is wedged.", "3 notices"))
        self.assertTrue(r["three"]["said"].startswith("Qwen3.8 27B is wedged. "), r["three"]["said"])
        self.assertEqual((r["three"]["open"], r["opened"]["open"]), ("false", "true"))
        self.assertEqual(r["closed"], {"open": "false", "focus": True})
        self.assertEqual((r["after"]["cls"], r["after"]["open"]), ("notices quiet", "false"), "nothing left to read: it closes")

    def test_one_that_comes_under_the_gravest_is_said_too(self):
        # the line kept the gravest's words alone, and a reader was told nothing of any other (review of v1.60.0)
        r = run(self, r"""
        const W = {'qwen38-sglang.service': eng('wedged')}, said = () => txt('notice-say');
        feed({config: CONFIG, units: UNITS, lifecycle: life(W)}); const one = said();
        feed({update: {behind: true, latest: 'v9', installed: 'v8', stale_code: ['x.js']}, lifecycle: life(W)}); const more = said();
        report({one, more, live: $('notice-say').getAttribute('aria-live')});
        """)
        self.assertTrue(r["one"])
        self.assertTrue(r["more"].startswith(r["one"]) and len(r["more"]) > len(r["one"]), r)
        self.assertEqual(r["live"], "polite")

    def test_the_notices_lie_over_the_page_and_not_in_its_flow(self):
        rules = {s: d.replace(" ", "") for s, m, d in css_rules() if not m}
        self.assertIn("position:absolute", rules[".banners"])
        self.assertIn("display:none", rules[".banners"])
        self.assertIn("display:flex", rules[".notices.open .banners"])



class ALanesCardIsShort(unittest.TestCase):
    def test_three_facts_in_sight_and_the_rest_a_press_away(self):
        r = run(self, READY + r"""
        const c = LCARDS.get('qwen38-flash.service'), keys = dl => [...dl.children].filter(n => n.localName === 'dt').map(n => n.textContent);
        const shut = {main: keys(c.main), hidden: c.rest.hidden, exp: c.more.getAttribute('aria-expanded'), kind: c.kind.textContent};
        c.more.click();
        report({shut, open: {hidden: c.rest.hidden, exp: c.more.getAttribute('aria-expanded'), label: c.more.textContent, all: keys(c.right)},
                serving: LCARDS.get('qwen38-sglang.service').root.classList.contains('serves')});
        """)
        self.assertEqual(r["shut"], {"main": ["Engine", "Boot takes", "At boot"], "hidden": True, "exp": "false", "kind": "Text, 262K tokens of context"})
        self.assertEqual((r["open"]["hidden"], r["open"]["exp"], r["open"]["label"]), (False, "true", "Less"))
        for k in ("Checkpoint", "At boot", "Boot takes"):
            self.assertIn(k, r["open"]["all"])
        self.assertTrue(r["serving"])

    def test_the_lanes_by_kind_the_installed_ones_and_the_way_to_the_one_that_serves(self):
        r = run(self, r"""
        const U = JSON.parse(JSON.stringify(UNITS)); U.units['qwen38-kolibri.service'] = {active: 'inactive', enabled: ''};
        feed({config: CONFIG, units: U, lifecycle: life({'qwen38-sglang.service': eng('ready')}), speech: {installed: true, active: 'inactive', host: '127.0.0.1', port: 30024}});
        const bar = [...$('lanes-kinds').children], shown = () => [...LCARDS].filter(([, c]) => !c.root.hidden).map(([u]) => u.slice(7, -8));
        const labels = bar.map(b => b.textContent), all = shown().length;
        bar.find(b => b.dataset.kind === 'image').click(); const images = shown();
        bar.find(b => b.dataset.kind === 'voice').click(); const voice = {lanes: shown(), speech: !$('speech-box').hidden};
        bar.find(b => b.dataset.kind === 'all').click(); $('lanes-here').checked = true; $('lanes-here').dispatchEvent({type: 'change'});
        const here = {kolibri: shown().includes('kolibri'), n: shown().length, lab: txt('lanes-here-lab')};
        bar.find(b => b.dataset.kind === 'video').click(); $('lanes-jump').click();
        report({labels, all, images, voice, here, jump: txt('lanes-jump-txt'), back: shown().length, focus: document.activeElement === LCARDS.get('qwen38-sglang.service').more});
        """)
        self.assertEqual(r["labels"], ["All 20", "Text 12", "Images 2", "Video 1", "Voice 2", "Embeddings 2", "Documents 1"])
        self.assertEqual((r["all"], r["images"]), (19, ["image", "image-h3"]))
        self.assertEqual(r["voice"], {"lanes": ["transcribe"], "speech": True})
        self.assertEqual(r["here"], {"kolibri": False, "n": 18, "lab": "Installed only, 19 of 20"})
        self.assertEqual((r["jump"], r["back"], r["focus"]), ("To Qwen3.8 27B", 19, True))


class TheWayOutOfAFailureStaysInSight(unittest.TestCase):
    def test_a_broken_lanes_card_keeps_start_and_its_journal_at_every_width(self):
        # on a phone its card said to read the journal, then to start the unit, and showed neither button (review of v1.60.0)
        put_away = [(s, m) for s, m, d in css_rules() if "display:none" in d.replace(" ", "") and ".lane-panel:not(" in s and (".l-start" in s or ".l-logs" in s)]
        self.assertEqual(len(put_away), 2, put_away)
        for selector, media in put_away:
            self.assertIn(":not(.open, .broken)", selector, media)
        # in the one row every other card has there, so that a failure moves no card under it: Start, or the Load where there is
        # no Start, the journal, and More
        phone = {s: d.replace(" ", "") for s, m, d in css_rules() if m}
        row = ".lane-panel.broken:not(.open) .lane-acts"
        self.assertIn("min-width:0", phone[f"{row} > .btn:not([hidden])"])
        self.assertIn("flex:none", phone[f"{row} > :is(.l-logs, .l-more):not([hidden])"])
        self.assertIn("display:none", phone[f"{row}:has(> .l-start:not([hidden])) > .l-load"])


class AReadoutsWordsAreNoFigure(unittest.TestCase):
    def test_a_word_wears_the_words_size(self):
        r = run(self, r"""
        feed({config: CONFIG, units: UNITS, lifecycle: life({}), engine_fast: {load: null}}); const none = ['tr-run', 'tr-tok'].map(id => $(id).classList.contains('word'));
        feed({lifecycle: life({'qwen38-sglang.service': eng('ready')}), engine_fast: {load: [{num_reqs: 1248, num_used_tokens: 889001}]}});
        report([none, ['tr-run', 'tr-tok'].map(id => $(id).classList.contains('word'))]);
        """)
        self.assertEqual(r, [[True, True], [False, False]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
