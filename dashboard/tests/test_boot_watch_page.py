#!/usr/bin/env python3
"""What the page says of a start: its usual time, longer than that, barely moving, and the one that ended before.

From the median on, seven places said "about 0 s left" for as long as a start took, 5 min 21 s of it on 2026-11-29. The
page runs in node on its own markup (pagejs.py), its state as the server's collectors deliver it.
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pagejs  # noqa: E402
from test_page_behaviour import HELPERS  # noqa: E402

PAGE = HELPERS + r"""
const I = 'qwen38-inkling.service';
const USUAL = {s: 232, n: 5, long: 290};
const W = over => Object.assign({level: 'normal', still_s: null, line: '[2026-11-29 02:34:53 PID135] Found local HF snapshot', line_age: 14,
  line_least: false, taken: 20e9, took: 90e9, read: 7.2e9, size: 20.4e9, read_rate: 155e6, mem_rate: 168e6, gpu_w: 14, gpu_use: 2,
  causes: [], todo: [], pace_s: null}, over || {});
const start = (state, elapsed, watch, more) => eng(state, Object.assign({target: 'inkling', elapsed, usual: USUAL, eta: 232, boots: [377, 232.9, 231.1, 232, 231.9],
  stage_done: ['init'], stages: ['init', 'loading-weights', 'loading-draft', 'allocating-kv', 'capturing-graphs', 'warming-up'], watch}, more || {}));
const STILL = W({level: 'still', still_s: 396, read: 4096, read_rate: 0, mem_rate: 3.1e6, gpu_w: 5, gpu_use: 1, line_age: 396, pace_s: 6580,
  causes: ["The GPU's clock is held at 942 MHz of 3,003, 5 W, while this lane loads; the driver says what limits it: reliability policy (0x400).",
           'The NVIDIA driver is 615.71.09; this lane last started under 580.178.04, on 2026-11-24.'],
  todo: ['Read its journal, then stop it: nothing of a start is kept, and a stop costs only this one.', 'If it barely moves again, go back to NVIDIA driver 580.178.04.']});
const box = e => { const U = JSON.parse(JSON.stringify(UNITS)); U.units['qwen38-sglang.service'] = {active: 'inactive', enabled: 'disabled'}; U.units[I] = {active: 'active', enabled: 'disabled'};
  feed({config: CONFIG, units: U, lifecycle: life({[I]: e})}); };
const card = () => [...$('lanes-list').children].find(c => c.textContent.includes('Inkling 2 Mini'));
const bay = () => [...$('rack').children].find(c => c.textContent.includes('Inkling 2 Mini'));
const said = () => ({card: card().textContent, bay: bay().textContent, capsule: txt('serving-sub'), name: txt('serving-name'),
  act: txt('act-v') + ' | ' + txt('act-facts'), banners: txt('banners')});
"""


def run(test, body, **kw):
    return pagejs.run(test, PAGE + body, **kw)


class AStartSaysWhereItIs(unittest.TestCase):
    def test_nothing_ever_says_about_0_s_left(self):
        r = run(self, r"""
        const out = [];
        for (const [state, t, w] of [['starting', 3, W()], ['loading-weights', 60, W()], ['loading-weights', 231.8, W()], ['loading-weights', 232, W()],
                                     ['capturing-graphs', 260, W()], ['warming-up', 400, W({level: 'long'})], ['loading-weights', 453, STILL]]){
          box(start(state, t, w)); out.push(Object.values(said()).join(' # '));
        }
        report(out);""")
        for txt in r:
            self.assertNotRegex(txt, r"about 0 s left|about -|NaN|undefined|null")

    def test_its_buttons_stay_while_its_facts_change(self):
        """The list of causes holds watts and MHz: the banner was drawn again at each reading, and its Stop with it, focus and
        all, in the one case it is for (found in review, 2026-11-30)."""
        r = run(self, r"""
        box(start('loading-weights', 453, STILL));
        const stop = () => [...$('banners').querySelectorAll('button')].find(b => /Stop/.test(b.textContent));
        const first = stop(), was = txt('banners');
        const next = JSON.parse(JSON.stringify(STILL)); next.causes[0] = next.causes[0].replace('942', '937').replace('5 W', '6 W');
        box(start('loading-weights', 456, next));
        report({same: first === stop(), there: !!first, was, now: txt('banners')});""")
        self.assertTrue(r["there"])
        self.assertTrue(r["same"], "the same button")
        self.assertIn("942 MHz", r["was"])
        self.assertIn("937 MHz", r["now"])
        self.assertNotIn("942 MHz", r["now"])

    def test_before_its_usual_time_it_says_what_is_left_and_of_how_many_starts(self):
        r = run(self, "box(start('loading-weights', 60, W())); report(said());")
        for place in ("card", "bay", "capsule", "act"):
            self.assertIn("about 2 min 52 left (median of 5 starts)", r[place], place)
        self.assertEqual(r["banners"], "")

    def test_between_the_median_and_long_it_is_at_its_usual_time(self):
        r = run(self, "box(start('loading-weights', 250, W())); report(said());")
        for place in ("card", "bay", "capsule", "act"):
            self.assertIn("at its usual time, 3 min 52 (median of 5 starts)", r[place], place)

    def test_longer_than_usual_says_its_time_and_the_median(self):
        r = run(self, "box(start('capturing-graphs', 345, W({level: 'long'}))); report(said());")
        for place in ("card", "bay", "capsule", "act"):
            self.assertRegex(r[place].lower(), r"longer than usual: 3 min 52 \(median of 5 starts\)", place)
        self.assertIn("5 min 45", r["card"])
        self.assertEqual(r["banners"], "", "a start that is long is no alarm")

    def test_a_lane_with_no_start_recorded_says_the_reference_box(self):
        r = run(self, "box(start('loading-weights', 60, W(), {usual: {s: 240, n: 0, long: 480}, eta: null, boots: []})); report(said());")
        self.assertIn("about 3 min 00 left (the reference box)", r["card"])

    def test_a_cockpit_of_before_is_still_read(self):
        # usual and watch absent: a page reloaded before its cockpit restarted
        r = run(self, "box(eng('loading-weights', {target: 'inkling', elapsed: 600, eta: 232, boots: [232]})); report(said());")
        self.assertIn("at its usual time, 3 min 52 (the one start recorded here)", r["card"])

    def test_the_facts_of_a_start(self):
        r = run(self, "box(start('loading-weights', 60, W())); report(said());")
        for place in ("card", "act"):
            for fact in ("7.2 of 20.4 GB read, 155 MB/s", "18.6 GiB taken (83.8 GiB last time, once ready), +168 MB/s", "2 %, 14 W",
                         "14 s ago: Found local HF snapshot"):
                self.assertIn(fact, r[place], place)

    def test_what_was_not_read_is_not_said(self):
        r = run(self, """box(start('loading-weights', 60, W({line: null, taken: null, read: null, size: null, read_rate: null, mem_rate: null, gpu_w: null, gpu_use: null})));
        report(said());""")
        self.assertNotRegex(r["card"], r"Disk|Last log line|taken|NaN|undefined|null")
        r = run(self, "box(start('loading-weights', 60, W({line_least: true, size: null, took: null, taken: -5}))); report(said());")
        self.assertIn("at least 14 s ago", r["card"])
        self.assertIn("0.0 GiB taken, +168 MB/s", r["card"])
        self.assertIn("7.2 GB read, 155 MB/s", r["card"])

    def test_a_start_the_guard_holds_says_that_alone(self):
        r = run(self, "box(start('starting', null, null, {held: 'the GPU driver holds 50.9 GiB'})); report(said());")
        self.assertIn("Waiting for GPU memory: the GPU driver holds 50.9 GiB", r["card"])
        self.assertNotIn("Last log line", r["card"])


class AStartThatBarelyMoves(unittest.TestCase):
    def test_every_place_says_it_and_the_banner_says_what_to_do(self):
        r = run(self, r"""box(start('loading-weights', 453, STILL));
        report(Object.assign(said(), {label: card().querySelector('.cap').className, meter: card().querySelector('.meter').className,
          lis: [...$('banners').querySelectorAll('li')].map(x => x.textContent), buttons: [...$('banners').querySelectorAll('button')].map(b => b.textContent)}));""")
        self.assertIn("Inkling 2 Mini barely moves.", r["banners"])
        self.assertIn("6 min of loading weights with no log line, next to no disk and memory, the GPU at rest. At this pace its 20.4 GB take 1 h 50. Read its journal",
                      r["banners"])
        self.assertIn("nothing read of its 20.4 GB checkpoint", r["card"])
        self.assertNotIn(", serving", r["card"])
        self.assertIn("go back to NVIDIA driver 580.178.04", r["banners"])
        self.assertEqual(len(r["lis"]), 2)
        self.assertIn("reliability policy (0x400)", r["lis"][0])
        self.assertEqual(r["buttons"], ["Read its journal", "Stop Inkling 2 Mini"])
        self.assertIn("barely moving", r["name"])
        self.assertIn("Barely moving", r["act"])
        for place in ("card", "bay", "capsule"):
            self.assertRegex(r[place].lower(), "barely moving for 6 min 36", place)
        self.assertIn("err", r["label"])
        self.assertIn("err", r["meter"])

    def test_its_buttons_open_the_journal_and_ask_to_stop(self):
        r = run(self, r"""box(start('loading-weights', 453, STILL));
        const [read, stop] = $('banners').querySelectorAll('button');
        __fetch = async () => __response(200, {lines: []});
        read.click(); await __settle(); const view = activeView, src = $('log-src').value;
        stop.click(); report({view, src, sheet: !$('scrim').hidden, cmd: txt('sh-cmd')});""")
        self.assertEqual((r["view"], r["src"], r["sheet"]), ("logs", "qwen38-inkling", True), "its container's log")
        self.assertIn("stop qwen38-inkling.service", r["cmd"])

    def test_the_banner_is_the_same_node_from_tick_to_tick_and_its_text_moves_by_the_minute(self):
        r = run(self, r"""box(start('loading-weights', 453, STILL));
        const node = $('banners').firstChild, text = node.textContent, btn = $('banners').querySelector('button'); btn.focus();
        box(start('loading-weights', 455, Object.assign({}, STILL, {still_s: 398})));
        const same = $('banners').firstChild === node && $('banners').firstChild.textContent === text && document.activeElement === btn;
        box(start('loading-weights', 480, Object.assign({}, STILL, {still_s: 423})));
        report({same, moved: $('banners').firstChild === node && $('banners').textContent.includes('7 min of loading weights')});""")
        self.assertEqual(r, {"same": True, "moved": True})

    def test_it_goes_once_it_moves(self):
        r = run(self, "box(start('loading-weights', 453, STILL)); box(start('loading-weights', 456, W({level: 'long'}))); report(said());")
        self.assertEqual(r["banners"], "")
        self.assertIn("loading weights", r["name"])


class TheGpusClockIsHeld(unittest.TestCase):
    GPU = """const gpu = over => Object.assign({power_w: 5, temp_c: 49, use_pct: 1, procs: [], driver: '615.71.09', kernel: '6.17.0-1032-nvidia', max_mhz: 3003,
      smi: null, limits: ['reliability policy (0x400)'], held: null, clock: {mhz: 942, nvidia_smi: true, kept: 'none', set: null}}, over || {});
    const HELD = {unit: I, doing: 'loading', mhz: 942, max_mhz: 3003, watts: 5.1, reasons: 1024, limits: ['reliability policy (0x400)']};"""

    def test_the_banner_while_a_lane_loads_and_the_machine_view(self):
        r = run(self, self.GPU + "box(start('loading-weights', 100, W())); feed({gpu: gpu({held: HELD})});"
                      "report({b: txt('banners'), lim: txt('gpu-lim'), drv: txt('gpu-drv'), cls: $('gpu-lim').className});")
        self.assertIn("The GPU’s clock is held low.", r["b"])
        self.assertIn("It reads 942 MHz at most of 3,003 while Inkling 2 Mini loads; the driver says what limits it: reliability policy (0x400) "
                      "(NVIDIA driver 615.71.09).", r["b"])
        self.assertIn("cut its power for a minute", r["b"])
        self.assertEqual((r["lim"], r["drv"]), ("held at 942 MHz of 3,003: reliability policy (0x400)", "NVIDIA 615.71.09, Linux 6.17.0-1032-nvidia"))
        self.assertIn("err-t", r["cls"])

    def test_a_driver_that_gives_no_reason_is_said_so(self):
        r = run(self, self.GPU + "box(eng('ready', {target: 'inkling'})); feed({gpu: gpu({held: Object.assign({}, HELD, {doing: 'serving', limits: []}), driver: '595.99.02'})});"
                      "report({b: txt('banners'), lim: txt('gpu-lim')});")
        self.assertIn("while Inkling 2 Mini answers; the driver gives no reason (NVIDIA driver 595.99.02).", r["b"])
        self.assertEqual(r["lim"], "held at 942 MHz of 3,003: the driver gives no reason")

    def test_one_banner_for_a_start_that_barely_moves(self):
        r = run(self, self.GPU + "box(start('loading-weights', 453, STILL)); feed({gpu: gpu({held: HELD})}); report($('banners').children.length);")
        self.assertEqual(r, 1)

    def test_what_the_machine_view_says_otherwise(self):
        r = run(self, self.GPU + """const out = [];
        for (const g of [{limits: []}, {limits: ['software thermal slowdown']}, {limits: null}, {driver: null, smi: 'Failed to initialize NVML: Driver/library version mismatch', limits: null},
                         {driver: null}]){ feed({config: CONFIG, gpu: gpu(g)}); out.push([txt('gpu-lim'), txt('gpu-drv')]); }
        report({out, b: txt('banners')});""")
        self.assertEqual([x[0] for x in r["out"]], ["nothing", "software thermal slowdown", "n/a", "n/a", "reliability policy (0x400)"])
        self.assertEqual([x[1] for x in r["out"]][3:], ["nvidia-smi does not answer: Failed to initialize NVML: Driver/library version mismatch", "n/a"])
        self.assertEqual(r["b"], "")


class TheLastStart(unittest.TestCase):
    CUT = "stopped after 7 min 33 s while loading its weights, barely moving, NVIDIA driver 615.71.09"

    def test_one_that_ended_before_it_was_ready_is_on_its_card(self):
        r = run(self, f"box(eng('stopped', {{target: 'inkling', elapsed: null, cut: '{self.CUT}'}})); report(card().textContent);")
        self.assertIn("Last start" + self.CUT, r)
        r = run(self, "box(eng('stopped', {target: 'inkling', elapsed: null, cut: null})); report(card().textContent);")
        self.assertNotIn("Last start", r)


class TheOtherViews(unittest.TestCase):
    """The Image, Video and Transcription views draw the same start."""

    def test_they_say_it_in_the_same_words(self):
        for unit, view, target in (("qwen38-image.service", "img-lane", "image"), ("qwen38-video.service", "vid-lane", "video"),
                                   ("qwen38-transcribe.service", "tcr-lane", "transcribe")):
            with self.subTest(view=view):
                r = run(self, f"""const U = JSON.parse(JSON.stringify(UNITS)); U.units['qwen38-sglang.service'] = {{active: 'inactive', enabled: 'disabled'}};
                U.units['{unit}'] = {{active: 'active', enabled: 'disabled'}};
                const at = (t, w) => {{ feed({{config: CONFIG, units: U, lifecycle: life({{'{unit}': start('loading-weights', t, w, {{target: '{target}'}})}})}});
                  return [...document.querySelectorAll('.eta')].map(x => x.textContent).join('|'); }};
                report([at(60, W()), at(250, W()), at(300, W({{level: 'long'}})), at(453, STILL)]);""")
                for got, want in zip(r, ("about 2 min 52 left", "at its usual time", "longer than usual", "barely moving for 6 min 36")):
                    self.assertIn(want, got)


class TheCode(unittest.TestCase):
    def test_no_place_counts_down_by_itself_any_more(self):
        for f in sorted((pagejs.STATIC / "js").glob("*.js")):
            self.assertIsNone(re.search(r"Math\.max\(0, eta - ", f.read_text()), f.name)


if __name__ == "__main__":
    unittest.main()
