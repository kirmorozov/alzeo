#!/usr/bin/env python3
"""The cockpit page's smaller defects, run: each class is one of the review's low findings
on the interface (U18 to U43, 2026-09-24), a finding of the video lane's reviews
(September 2026), or one met while the page was rebuilt, reproduced before it was fixed.
Same harness as test_page_behaviour.py."""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pagejs  # noqa: E402
from test_page_behaviour import HELPERS, css_rules  # noqa: E402

PAGE = (pagejs.STATIC / "index.html").read_text()


def run(test, body, **kw):
    return pagejs.run(test, HELPERS + body, **kw)


class TheVideoViewGuardsTheWire(unittest.TestCase):
    """The view refuses what the server refuses, and what the server would silently drop:
    a seed of 'abc' used to ride out as seed:null and the user got a random video (found in
    review, 2026-09-28). A seed past 2**53 is refused too: a browser rounds the number it
    sends, so the video would not be the one the seed names (found rebuilding the page).
    The tenth of slack under the lock is the other half of the same refusal
    (TheEstimateParity holds the numbers equal to the server's)."""

    def test_a_seed_that_is_not_a_whole_number_never_reaches_the_wire(self):
        r = run(self, r"""
        $('vid-prompt').value = 'a cat';
        const seed = v => { $('vid-seed').value = v; return vidProblem(); };
        report([seed('abc'), seed('e5'), seed('1.5'), seed('-1'), seed('123'), seed(''), seed('9007199254740991'), seed('9007199254740993')]);
        """)
        for bad in r[:4]:
            self.assertIn("seed is a whole number", bad.lower())
        self.assertEqual(r[4:7], ["", "", ""])
        self.assertIn("rounds", r[7])

    def test_720p_is_admitted_at_the_4_s_it_was_measured_at_and_no_longer(self):
        """A video's memory grows far faster than its length (9.4 GiB for 4 s at 480p,
        76.5 GiB for 15 s), and 4 s at 720p already peaks at 80 GiB of 121.6: the time
        budget alone let 720p run to 15 s, which cannot fit and hangs the box. The page
        refuses what the server refuses (TheMemoryCeilingOfLongVideos), and the length
        slider ends where the size was measured."""
        r = run(self, r"""
        $('vid-prompt').value = 'a cat';
        VS.size = '1280x720'; $('vid-secs').value = '8'; const long = vidProblem();
        vidSync(); const clamped = {max: $('vid-secs').max, value: $('vid-secs').value, ok: vidProblem()};
        VS.size = '864x480'; vidSync(); $('vid-secs').value = '15'; $('vid-steps').value = '100';
        const small = vidProblem(), max480 = $('vid-secs').max;
        report({long, clamped, small, max480});
        """)
        self.assertIn("720p is measured here at 4 s only", r["long"])
        self.assertIn("hangs", r["long"])
        self.assertEqual(r["clamped"], {"max": "4", "value": "4", "ok": ""})
        self.assertEqual(r["small"], "")   # 480p keeps its 15 s and its 100 steps
        self.assertEqual(r["max480"], "15")

    def test_a_missing_steps_field_does_not_throw(self):
        r = run(self, r"""
        $('vid-prompt').value = 'a cat';
        $('vid-steps').remove();
        report({problem: vidProblem(), body: vidWireBody().num_inference_steps});
        """)
        self.assertEqual(r["problem"], "")
        self.assertEqual(r["body"], 50)

    def test_the_wire_body_is_what_the_lane_requires(self):
        r = run(self, r"""
        $('vid-prompt').value = "it's a fox"; $('vid-secs').value = '6'; VS.size = '864x480'; $('vid-seed').value = '42';
        const t = vidWireBody();
        VS.mode = 'fl2v'; VS.frames.first = {name: 'a.png', dataUrl: 'data:image/png;base64,AA'};
        const k = vidWireBody();
        report({t, k});
        """)
        self.assertEqual(r["t"]["task"], "t2va")
        self.assertEqual(r["t"]["target"], {"short_edge": 480, "aspect_ratio": "16:9", "duration_seconds": 6})
        self.assertEqual(r["t"]["seed"], 42)
        self.assertEqual(r["k"]["task"], "fl2va")
        self.assertEqual([c["frame_index"] for c in r["k"]["conditions"]], [0], "only the frame that was attached")


class AProblemIsSaidOnceTheFormIsTouched(unittest.TestCase):
    """The old Video tab opened on "A prompt is required." in red under an empty form, and
    greyed Generate with no reason while the lane was stopped (seen live, 2026-09-29)."""

    def test_an_empty_form_is_quiet_and_a_stopped_lane_says_why(self):
        r = run(self, r"""
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-flash.service': eng('ready', {target: 'flash'}), 'qwen38-video.service': eng('stopped', {target: 'video'})})});
        vidSync();
        const quiet = $('vid-problem').hidden;
        const why = txt('vid-why'), off = $('vid-run').disabled;
        $('vid-prompt').dispatchEvent({type: 'blur'});
        report({quiet, why, off, after: $('vid-problem').hidden, lane: txt('vid-lane')});
        """)
        self.assertTrue(r["quiet"], "no error under a form nobody touched")
        self.assertTrue(r["off"])
        self.assertIn("not serving", r["why"])
        self.assertFalse(r["after"], "once touched, the missing prompt is said")
        self.assertIn("Load MiniMax-H3", r["lane"])
        self.assertIn("Qwen3.8 Flash-Next", r["lane"], "and it says which lane holds the box")


class TheVideoShowsTheLanesRealProgress(unittest.TestCase):
    """The lane's API says "queued", progress 0, from the POST to the end, and the old tab
    drew exactly that for twelve minutes (seen live, 2026-09-29). The server now reads the
    phase and the step from the lane's journal; the view draws those."""

    def test_the_step_and_the_time_left(self):
        r = run(self, r"""
        __fetch = async url => url === '/api/video' ? __response(200, {installed: true, available: true, state: 'ready',
            progress: {id: 'v9', status: 'queued', progress: 0},
            run: {phase: 'denoise', step: 26, steps: 49, s_per_step: 14.75, left_s: 339, label: 'denoising'}}) : new Promise(() => {});
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-video.service': eng('ready', {target: 'video'})})});
        await vidLane();
        report({lab: txt('vid-prog-lab'), eta: txt('vid-prog-eta'), hidden: $('vid-prog').hidden, spine: txt('serving-sub'),
                off: $('vid-run').disabled, why: txt('vid-why'), phases: [...document.querySelectorAll('#vid-phases span')].map(s => s.className)});
        """)
        self.assertFalse(r["hidden"])
        self.assertIn("step 26 of 49", r["lab"])
        self.assertIn("Someone else", r["lab"], "a video this page did not ask for is said to be another's")
        self.assertIn("left", r["eta"])
        self.assertIn("14.8 s per step", r["eta"])
        self.assertEqual(r["phases"], ["done", "now", ""])
        self.assertTrue(r["off"])
        self.assertIn("one at a time", r["why"])


class TheParkedVideoSurvivesAReload(unittest.TestCase):
    """The 504's address only lived in one page run: an F5 during the second hour lost the
    link to a video the lane was still making (found in review, 2026-09-28). The id is kept
    in the browser, so a reload still says "your video" and shows it when it is done."""

    BODY = r"""
    let done = false;
    __fetch = async url => url === '/api/video' ? __response(200, done
        ? {installed: true, available: true, state: 'ready', progress: {}, run: {}}
        : {installed: true, available: true, state: 'ready', progress: {id: 'vid-parked-9', status: 'queued'},
           run: {phase: 'denoise', step: 40, steps: 49, s_per_step: 55, left_s: 500, label: 'denoising'}}) : new Promise(() => {});
    feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-video.service': eng('ready', {target: 'video'})})});
    """

    def test_a_parked_video_is_still_yours_after_a_reload(self):
        r = run(self, self.BODY + r"""
        localStorage.setItem('cockpit.video.parked', 'vid-parked-9');
        await vidLane(); const lab = txt('vid-prog-lab');
        done = true; await vidLane();
        const v = document.querySelector('#vid-screen video');
        report({lab, src: v ? v.src : null, kept: localStorage.getItem('cockpit.video.parked')});
        """)
        self.assertIn("Still making your video", r["lab"])
        self.assertIn("/api/video/content?id=vid-parked-9", r["src"] or "")
        self.assertIsNone(r["kept"], "the id is forgotten once the video is shown")

    def test_a_stranger_is_not_played_by_itself(self):
        r = run(self, self.BODY + r"""
        await vidLane(); done = true; await vidLane();
        report({video: !!document.querySelector('#vid-screen video'), offer: txt('vid-meta')});
        """)
        self.assertFalse(r["video"])
        self.assertIn("Play the video that just finished", r["offer"])

    def test_a_finished_video_leaves_no_stale_generating_text(self):
        """The old tab kept "c3da273b still generating" and "the lane is still making this
        video" on screen after the video was done, until a reload (seen live, 2026-09-29)."""
        r = run(self, self.BODY + r"""
        await vidLane(); done = true; await vidLane();
        report({prog: $('vid-prog').hidden, page: txt('view-video')});
        """)
        self.assertTrue(r["prog"])
        self.assertNotIn("still generating", r["page"].lower())
        self.assertNotIn("Someone else", r["page"])


class AFinishedJobsLogIsReadToItsEnd(unittest.TestCase):
    """U18: the log held the lines of the job's last running snapshot; the lines it printed
    after that were never fetched, so an open log stopped short of its end."""

    def test_the_last_lines_are_fetched_when_it_ends(self):
        r = run(self, r"""
        const job = (status, lines) => ({id: 'j1', action: 'smoke', params: {}, status, lines,
                                         started: Date.now() / 1000 - 5, elapsed: 5});
        __fetch = async url => url === '/api/jobs/j1' ? __response(200, {lines: ['1', '2', '3', 'the end']}) : new Promise(() => {});
        feed({job: {current: job('running', ['1', '2']), recent: []}});
        feed({job: {current: null, recent: [Object.assign(job('done'), {ended: Date.now() / 1000, rc: 0})]}});
        await __settle();
        report({fetched: __fetches.filter(f => f.url === '/api/jobs/j1').length, log: txt('dock-pre'), shown: !$('dock').hidden});
        """)
        self.assertEqual(r["fetched"], 1)
        self.assertTrue(r["log"].endswith("the end"), r["log"])
        self.assertTrue(r["shown"])


class ADownloadCanBeStoppedFromTheDock(unittest.TestCase):
    """A download is no longer ended for taking long (2026-11-30), so the dock offers to stop one: while the job says it can
    be (the server's word: a switch past its download goes to its end)."""

    JOB = """const job = (status, extra) => Object.assign({id: 'j4', action: 'fetch', params: {target: 'flash'}, status,
            argv: ['bash', '/r/switch-model.sh', 'flash', '--fetch'], lines: ['downloading'], started: Date.now() / 1000 - 9, elapsed: 9}, extra || {});"""

    def test_stop_shows_for_a_job_that_can_be_and_sends_its_id_once(self):
        r = run(self, self.JOB + r"""
        const sent = [];
        let answer = __response(202, {ok: true});
        __fetch = async (url, init) => { if (url === '/api/csrf') return __response(200, {token: 't'});
          if (url === '/api/job/stop'){ sent.push(JSON.parse(init.body)); return answer; } return __response(200, {}); };
        feed({job: {current: job('running', {stoppable: false}), recent: []}});
        const hidden = $('dock-stop').hidden;
        feed({job: {current: job('running', {stoppable: true}), recent: []}});
        const shown = !$('dock-stop').hidden;
        $('dock-stop').click();
        const asked = $('dock-stop').disabled;
        $('dock-stop').click();
        await __settle();
        feed({job: {current: job('running', {stoppable: true}), recent: []}});
        const still = $('dock-stop').disabled;
        feed({job: {current: null, recent: [job('failed', {rc: -15, ended: Date.now() / 1000, result: {ok: false, stopped: true}, stoppable: false})]}});
        report({hidden, shown, asked, still, sent, after: $('dock-stop').hidden, last: txt('dock-last')});
        """)
        self.assertEqual((r["hidden"], r["shown"], r["asked"], r["still"], r["after"]), (True, True, True, True, True))
        self.assertEqual([s["id"] for s in r["sent"]], ["j4"])
        self.assertEqual(r["last"], "stopped: what came is kept, and starting it again goes on from there")

    def test_a_refusal_is_said_and_the_button_comes_back(self):
        r = run(self, self.JOB + r"""
        __fetch = async url => url === '/api/csrf' ? __response(200, {token: 't'})
          : url === '/api/job/stop' ? __response(409, {error: 'its download is done'}) : __response(200, {});
        feed({job: {current: job('running', {stoppable: true}), recent: []}});
        $('dock-stop').click();
        await __settle();
        report({disabled: $('dock-stop').disabled, said: document.body.textContent.includes('its download is done')});
        """)
        self.assertEqual((r["disabled"], r["said"]), (False, True))


class WhatASwitchSaysItRewrites(unittest.TestCase):
    def test_it_names_no_proxy_ceiling_which_follows_the_lane_by_itself(self):
        # the switch has not written one since v1.18.7: the proxy follows the lane that serves
        r = run(self, r"""report(['stock', 'fp8', 'flash', 'flash-nvda'].map(t => EXPLAIN.switch({target: t})));""")
        for said in r:
            self.assertIn("rewrites its unit", said)
            self.assertNotIn("ceiling", said)


class ASituationTooLongIsSaidBeforeItIsSent(unittest.TestCase):
    def test_the_page_and_the_cockpit_hold_one_limit_in_characters(self):
        cap = int(re.search(r"^SYSTEMONE_MAX_STATE = ([0-9_]+)", (pathlib.Path(__file__).resolve().parents[1] / "cockpit.py").read_text(), re.M).group(1))
        r = run(self, r"""
        s1Questions = [{id: 'q', type: 'noul', instructions: 'x'}];
        const at = (ch, n) => { $('s1-state').value = ch.repeat(n); return s1Problem(); };
        report({max: S1_MAX_STATE, ok: at('\u6f22', S1_MAX_STATE), astral: at('\u{1f600}', S1_MAX_STATE), over: at('\u6f22', S1_MAX_STATE + 1)});
        """)
        self.assertEqual((r["max"], r["ok"], r["astral"]), (cap, "", ""))
        self.assertIn("48,001 characters", r["over"])


class AStopSaysItStops(unittest.TestCase):
    """Issue #64 (2026-11-08, a user's capture on a wide screen): a Stop said "starting…" in the dock at the bottom
    right while systemctl stopped the lane, its toast "started", and its log "(no output yet)" after it had ended with
    exit code 0. systemctl prints nothing, and the page said nothing else."""

    ARGV = ["sudo", "-n", "/usr/bin/systemctl", "stop", "qwen38-sglang.service"]

    def test_the_dock_says_stopping_and_its_log_the_command(self):
        r = run(self, r"""
        const job = (status, extra) => Object.assign({id: 'j9', action: 'unit', params: {verb: 'stop', unit: 'qwen38-sglang.service'},
            status, argv: %s, lines: [], started: Date.now() / 1000 - 7, elapsed: 7}, extra || {});
        __fetch = async url => url === '/api/jobs/j9' ? __response(200, job('done', {rc: 0, ended: Date.now() / 1000}))
          : new Promise(() => {});
        feed({job: {current: job('running'), recent: []}});
        const running = {last: txt('dock-last'), log: txt('dock-pre')};
        feed({job: {current: null, recent: [job('done', {rc: 0, ended: Date.now() / 1000})]}});
        await __settle();
        const ended = {last: txt('dock-last'), log: txt('dock-pre')};
        feed({job: {current: null, recent: [job('done', {rc: 0, ended: Date.now() / 1000})]}});
        report({running, ended, again: txt('dock-pre')});
        """ % json.dumps(self.ARGV))
        cmd = "$ " + " ".join(self.ARGV)
        self.assertEqual(r["running"], {"last": "stopping, nothing printed yet", "log": cmd + "\n(nothing printed yet)"})
        self.assertEqual(r["ended"], {"last": "finished, exit code 0", "log": cmd + "\n(it printed nothing)"})
        self.assertEqual(r["again"], r["ended"]["log"], "the next job event keeps what the fetch said")

    def test_a_page_opened_after_the_end_says_nothing_it_has_not_read(self):
        # review of v1.45.0: "(it printed nothing)" was said of a job whose lines had not been read yet, and for good
        # when reading them failed
        r = run(self, r"""
        __fetch = url => url === '/api/jobs/j7' ? Promise.resolve(__response(500, {})) : new Promise(() => {});
        const done = {id: 'j7', action: 'switch', params: {target: 'flash'}, status: 'done', rc: 0,
                      argv: ['bash', '/r/switch-model.sh', 'flash'], started: Date.now() / 1000 - 30, ended: Date.now() / 1000 - 2, elapsed: 28};
        feed({job: {current: null, recent: [done]}});
        await __settle();
        feed({job: {current: null, recent: [done]}});
        report({log: txt('dock-pre')});
        """)
        self.assertEqual(r["log"], "$ bash /r/switch-model.sh flash\n(reading its log…)")

    def test_a_dry_run_shows_no_command_as_run(self):
        # review of v1.45.0: "$ sudo ... stop ..." over the server's "[dry run] would run: ..." said it had run
        r = run(self, r"""
        feed({job: {current: {id: 'j6', action: 'unit', params: {verb: 'stop', unit: 'qwen38-sglang.service'}, status: 'running',
              dry_run: true, argv: %s, lines: ['[dry run] would run: sudo -n /usr/bin/systemctl stop qwen38-sglang.service'],
              started: Date.now() / 1000 - 1, elapsed: 1}, recent: []}});
        report({log: txt('dock-pre')});
        """ % json.dumps(self.ARGV))
        self.assertEqual(r["log"], "[dry run] would run: sudo -n /usr/bin/systemctl stop qwen38-sglang.service")

    def test_a_job_that_prints_keeps_its_lines_under_its_command(self):
        r = run(self, r"""
        feed({job: {current: {id: 'j8', action: 'switch', params: {target: 'flash'}, status: 'running', elapsed: 3,
              argv: ['bash', '/r/switch-model.sh', 'flash'], lines: ['fetching', 'done'], started: Date.now() / 1000 - 3}, recent: []}});
        report({last: txt('dock-last'), log: txt('dock-pre')});
        """)
        self.assertEqual(r, {"last": "done", "log": "$ bash /r/switch-model.sh flash\nfetching\ndone"})

    def test_the_sheet_and_the_toast_of_a_stop_never_say_started(self):
        r = run(self, r"""
        let answer;
        __fetch = (url, init) => url === '/api/csrf' ? __response(200, {token: 't'})
          : url === '/api/action' ? new Promise(res => { answer = res; }) : new Promise(() => {});
        askAction('unit', {verb: 'stop', unit: 'qwen38-sglang.service'});
        $('sh-go').click(); await __settle();
        const between = txt('sh-status');
        answer(__response(202, {job: 'j9', argv: %s, warnings: [], dry_run: false})); await __settle();
        report({between, toast: toastText()});
        """ % json.dumps(self.ARGV))
        self.assertEqual(r["between"], "sending…")
        self.assertIn(": running. The dock follows it.", r["toast"])
        self.assertNotIn("start", (r["between"] + r["toast"]).lower())


class ThePageFitsEveryScreen(unittest.TestCase):
    """Hasan, 2026-11-08: "que le cockpit s'affiche bien partout, mobile, énorme écran, tablette, pc". A user's capture at
    2563 px (issue #64) showed the page held at 1560 px on the left of the screen and nothing on the rest, and every
    view's head took about 100 px, a 40 px title over its sentence (captures at ten sizes, from 3440 px to 375 px)."""

    def rules(self, selector, media=None):
        return [d.replace(" ", "") for s, m, d in css_rules()
                if selector in [x.strip() for x in s.split(",")] and m == ([media] if media else [])]

    def test_the_page_grows_with_a_wide_screen_then_stays_centred(self):
        (d,) = self.rules(".stage")
        self.assertIn("max-width:3200px", d)
        self.assertIn("margin-inline:auto", d)

    def test_its_lists_take_more_columns_on_a_wide_screen(self):
        cols = lambda n: f"grid-template-columns:repeat({n},minmax(0,1fr))"
        # the rack shares its row with the column of Activity since 2026-11-30: its columns wait for a wider screen
        self.assertIn(cols(4), self.rules(".rack", "@media (min-width:2300px)")[0])
        self.assertIn(cols(2), self.rules("#lanes-list", "@media (min-width:1700px)")[0])
        self.assertIn(cols(2), self.rules("#lanes-list", "@media (min-width:2300px)")[0])
        self.assertIn(cols(5), self.rules(".rack", "@media (min-width:2800px)")[0])
        self.assertIn(cols(4), self.rules(".wide4", "@media (min-width:3000px)")[0])
        self.assertIn('<div class="grid g2 wide4">', (pagejs.STATIC / "index.html").read_text(), "the Machine view's four panels")

    def test_four_versions_stand_two_by_two_only_where_two_fit(self):
        # the CI's click storm (2026-11-08): two fixed columns of "Abliterated NVFP4 · edp1096" (224 px) ran 45 px off
        # a 390 px phone; the columns now come from the width, one under the other where two do not fit
        (d,) = self.rules(".pick:has(> .opt:nth-child(4))")
        self.assertIn("grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr))", d)
        self.assertNotIn("1fr1fr", d)

    def test_a_toolbar_field_is_never_wider_than_its_row(self):
        # captures of 2026-11-08: the Logs source, as wide as "Qwen3.8 Flash-Next FP4-Local container", ran 11 px off
        # a 375 px phone
        (d,) = self.rules(".toolbar .input")
        self.assertIn("max-width:100%", d)
        self.assertIn("min-width:0", d)

    def test_a_views_head_is_its_name_with_its_sentence_beside_it(self):
        (h1,) = self.rules(".vhead h1")
        self.assertIn("font-size:var(--t-24)", h1)
        (row,) = self.rules(".vhead-title")
        self.assertIn("display:flex", row)
        self.assertIn("flex-wrap:wrap", row)
        page = (pagejs.STATIC / "index.html").read_text()
        self.assertEqual(page.count('<div class="vhead">'), page.count('<div class="vhead-title"><h1'), "each head names its title")
        (lede,) = self.rules(".vhead p")
        self.assertIn("font-size:var(--t-14)", lede)
        self.assertNotIn("margin-top", lede)


class ANewLaneIsNotNamedAfterTheOldCheckpoint(unittest.TestCase):
    """U19: the served target comes from the text engine's /server_info, read every 30 s,
    and outlived a change of lane: a flash lane that had just replaced the 27B read
    "flash 176B stock" until the next read."""

    def test_label_spine_and_selector(self):
        r = run(self, r"""
        feed({units: UNITS, engine_info: {served_target: 'stock', prompt_ceiling_tokens: 0,
              info: {served_model_name: 'qwen3.8-27b', max_total_num_tokens: 800000, context_length: 1048576}},
              lifecycle: life({'qwen38-sglang.service': eng('ready')})});
        feed({lifecycle: life({'qwen38-sglang.service': eng('stopped'), 'qwen38-flash.service': eng('ready', {target: 'flash-uncensored'})})});
        report({label: laneLabel('qwen38-flash.service'), spine: txt('serving-name'), sel: LCARDS.get('qwen38-flash.service').target});
        """)
        self.assertEqual(r["label"], "Qwen3.8 Flash-Next abliterated NVFP4 · dealignai")
        self.assertIn("Qwen3.8 Flash-Next abliterated NVFP4 · dealignai", r["spine"])
        self.assertEqual(r["sel"], "flash-uncensored")


class ALaneThatIsNotHereSaysWhatInstallsIt(unittest.TestCase):
    """The 27B card of a flash-only box said "./install.sh", which re-runs the lane the box
    serves and never brings the 27B one, and a missing lane's card offered targets whose
    choice changed nothing (a box installed from nothing, 2026-09-30). Since v1.20 a plain
    install installs every lane, so a missing one was left out or did not fit, and
    --with-<lane> installs it beside the lane that serves."""

    def test_the_command_brings_the_lane_back_beside_the_served_one(self):
        r = run(self, r"""
        const units = {units: Object.assign({}, UNITS.units, {
          'qwen38-sglang.service': {active: 'inactive', enabled: ''},
          'qwen38-flash.service': {active: 'active', enabled: 'enabled'}})};
        feed(Object.assign({}, units, {lifecycle: life({'qwen38-flash.service': eng('ready', {target: 'flash'})})}));
        const c27 = LCARDS.get('qwen38-sglang.service');
        report({c27: c27.right.textContent, picker: c27.pickBox.hidden,
                cimg: LCARDS.get('qwen38-image.service').right.textContent,
                served: LCARDS.get('qwen38-flash.service').right.textContent,
                servedPicker: LCARDS.get('qwen38-flash.service').pickBox.hidden});
        """)
        self.assertIn("./install.sh --with-27b", r["c27"])
        self.assertTrue(r["picker"], "no checkpoint to pick on a lane that is not here")
        self.assertIn("./install.sh --with-image", r["cimg"])
        self.assertNotIn("./install.sh", r["served"], "an installed lane shows no install command")
        self.assertFalse(r["servedPicker"])


class DurationsNeverReadSixtySeconds(unittest.TestCase):
    """U20: minutes were floored and seconds rounded, so 539.6 s read "8 min 60"."""

    def test_rounding_carries(self):
        r = run(self, "report([fmtDur(539.6), fmtDur(3599.7), fmtDur(89.6), fmtDur(61), fmtMin(759.6), fmtMin(45)]);")
        self.assertEqual(r, ["9 min 00", "1 h 00", "1 min 30", "61 s", "13 min", "45 s"])


class AStopIsNotABoot(unittest.TestCase):
    """U21: the Engines badge read "booting" while an engine stopped."""

    def test_the_badge_says_stopping(self):
        r = run(self, r"""
        feed({lifecycle: life({'qwen38-sglang.service': eng('stopping')})});
        const stopping = txt('bdg-lanes');
        feed({lifecycle: life({'qwen38-sglang.service': eng('loading-weights')})});
        report([stopping, txt('bdg-lanes')]);
        """)
        self.assertEqual(r, ["stopping", "booting"])


class SwitchPhrasesNameTheLane(unittest.TestCase):
    """U22: the job strip and the history read "switch to uncensored" for both the 27B and
    the flash uncensored targets."""

    def test_every_target_reads_differently(self):
        r = run(self, r"""
        const ts = ['stock', 'uncensored', 'fp8', 'uncensored-fp8', 'flash', 'flash-uncensored', 'flash-nvda', 'image', 'video', 'image-turbo', 'arete', 'daisyrose'];
        report(ts.map(t => actionPhrase('switch', {target: t})));
        """)
        self.assertEqual(len(set(r)), len(r), r)
        self.assertIn("27B", r[1])
        self.assertIn("Flash-Next abliterated", r[5])
        self.assertIn("MiniMax-H3", r[8])
        self.assertIn("Turbo", r[9])
        self.assertIn("Arete 27B NVFP4 · atakans", r[10])
        self.assertIn("DaisyRose 27B NVFP4 · RadixArk", r[11])


class GibibytesAreSaidAsSuch(unittest.TestCase):
    """U23: bytes divided by 1024 cubed were printed "GB", and the image lane's peak, MiB
    over 1024, too."""

    def test_the_units(self):
        r = run(self, r"""
        imgShow({data: [{b64_json: 'AAAA'}], peak_memory_mb: 35635.2, inference_time_s: 38.2}, 'png');
        report({b: fmtGiB(GIB), peak: txt('img-meta')});
        """)
        self.assertEqual(r["b"], "1.0 GiB")
        self.assertIn("peak memory 34.8 GiB", r["peak"])


class OneBootEstimate(unittest.TestCase):
    """U24: a flash boot was "about 13 min" in the boot bar and "the full 12 to 15 min" in
    the warning a stop mid-boot gives. The warning reads the same estimate."""

    def test_the_stop_warning_uses_the_lanes_own_estimate(self):
        r = run(self, r"""
        feed({config: CONFIG, units: UNITS,
              lifecycle: life({'qwen38-flash.service': eng('loading-weights', {target: 'flash', boots: [700, 760, 800], elapsed: 60})})});
        LCARDS.get('qwen38-flash.service').stop.click();
        report({warn: txt('sh-warns'), ready: readyIn('qwen38-flash.service')});
        """)
        self.assertEqual(r["ready"], "about 12 min 40")
        self.assertIn("about 12 min 40", r["warn"])
        self.assertNotIn("12 to 15", r["warn"])


class TheTextEnginePanelKnowsADiffusionLaneIsNotOne(unittest.TestCase):
    """U25: with only the image lane serving, the text engine's panel said "no text engine"
    under a chip that read READY; the video lane is the same case."""

    def test_the_panel_says_which_lane_serves(self):
        for unit, target, word in (("qwen38-image.service", "image", "image"), ("qwen38-video.service", "video", "video")):
            with self.subTest(unit=unit):
                r = run(self, r"""
                feed({lifecycle: life({'qwen38-sglang.service': eng('stopped'), '%s': eng('ready', {target: '%s'})}),
                      engine_fast: {load: null, healthy: false}});
                report({down: txt('eng-down'), hidden: $('eng-facts').hidden, cap: txt('tr-cap')});
                """ % (unit, target))
                self.assertTrue(r["hidden"])
                self.assertIn(word + " lane is serving", r["down"])
                self.assertIn(word + " lane serves", r["cap"])
                self.assertIn("no text engine", r["cap"])


class StatesWearTheirColourEverywhere(unittest.TestCase):
    """U26: a warning colour was styled inside one component only; every state has its rule
    wherever it is drawn: capsules, tags, lamps, banners, text."""

    def test_the_rules_exist(self):
        sels = {s.strip() for sel, media, _ in css_rules() for s in sel.split(",") if not media}
        for s in (".cap.warn", ".cap.err", ".tag.warn", ".tag.err", ".lamp.warn", ".lamp.err", ".banner.err", ".warn-t", ".err-t"):
            with self.subTest(s=s):
                self.assertIn(s, sels)


class AnIndeterminateBarDoesNotReadFullWithoutMotion(unittest.TestCase):
    """U27: with reduced motion every animation stops, so an indeterminate bar was a still,
    full bar: what a finished one looks like. Without motion it pulses its opacity."""

    def test_the_bars_pulse(self):
        found = {}
        for sel, media, decl in css_rules():
            if any("prefers-reduced-motion" in m for m in media):
                for s in sel.split(","):
                    found[s.strip()] = decl
        for s in (".meter.indet > i", ".ring.indet .fill"):
            with self.subTest(s=s):
                self.assertIn(s, found)
                self.assertRegex(found[s], r"animation:\s*indetpulse[^;]*!important")
        css = (pagejs.STATIC / "css" / "cockpit.css").read_text().replace(" ", "")
        frames = re.search(r"@keyframesindetpulse\{(.*?)\}\}", css, re.S)
        self.assertTrue(frames, "the pulse has keyframes")
        self.assertEqual(set(re.findall(r"\{([a-z-]+):", frames.group(1) + "}")), {"opacity"}, "opacity only, no motion")


class TheRailsButtonsHaveNames(unittest.TestCase):
    """U29: collapsed, the rail's labels are display:none, which takes them out of the
    buttons' accessible names: twelve unnamed buttons."""

    def test_every_nav_button_is_labelled(self):
        navs = re.findall(r'<button class="nav" ([^>]*)>.*?<span class="lab">([^<]+)</span>', PAGE)
        self.assertEqual(len(navs), 14)   # the Experts view's, and the Transcribe and OCR views' since v1.62.0
        for attrs, lab in navs:
            with self.subTest(lab=lab):
                self.assertIn(f'aria-label="{lab}"', attrs)


class RestartKeepsItsTooltip(unittest.TestCase):
    """U30: the busy pass gave every action button its blocked reason or nothing, and the
    Agent view's Restart lost its tooltip at the first refresh."""

    def test_the_tooltip_survives(self):
        r = run(self, "const before = $('ag-restart').title; applyBusy(); feed({config: CONFIG}); report([before, $('ag-restart').title]);")
        self.assertTrue(r[0])
        self.assertEqual(r[1], r[0])


class TheRecipesPanelSaysWhatItCovers(unittest.TestCase):
    """The Recipes panel said "No lane matches a recipe." on a box whose lane has none, reading as
    a defect of the box where it is the panel's perimeter: the built-in recipes cover the 27B and
    flash lanes only (recipes.py builtin(); review of v1.53.0, 2026-11-19)."""

    def test_the_panel_text_names_the_two_lanes(self):
        self.assertIn("The built-in recipes are the 27B and flash lanes'", PAGE)

    def test_the_empty_line_says_the_perimeter_not_a_defect(self):
        r = run(self, r"""
        __fetch = async url => url.startsWith('/api/recipes') ? __response(200, {builtin: [], custom: [], custom_dir: ''}) : new Promise(() => {});
        feed({config: CONFIG, units: UNITS, lifecycle: life({})});
        loadRecipes(); await __settle(); await __settle(); await __settle();
        report(txt('rcp-line'));
        """)
        self.assertIn("No installed lane has a recipe", r)
        self.assertIn("27B and flash", r)



class TheDefaultModelsLimitsAreShown(unittest.TestCase):
    """The opencode panel showed only the 27B's and flash's limits, so after a Load of Kolibri,
    LFM2.5 or LFM3 the two rows named lanes that do not serve (review of v1.53.0, 2026-11-19,
    finding 5): the default model's limits now get their own first row."""

    OC = r"""
    const oc = {enabled: true, real: {present: true, default: %s, limits: %s},
                launcher: {present: true, ours: true, cap: 200000}, follows: true, why: '', fit: null};
    feed({config: CONFIG, units: UNITS, opencode: oc});
    report({hidden: $('oc-limdef').hidden, key: txt('oc-limdef-k'), lim: txt('oc-limdef'),
            lim27: txt('oc-lim27'), limflash: txt('oc-limflash')});
    """

    def test_a_kolibri_default_gets_its_own_row(self):
        r = run(self, self.OC % ("'kolibri/kolibri-1'",
                "{'kolibri/kolibri-1': {context: 262144, output: 8192}, 'qwen38/qwen3.8-27b': {context: 1000000, output: 32000}}"))
        self.assertFalse(r["hidden"], r)
        self.assertEqual(r["key"], "Limits, kolibri-1")
        self.assertEqual(r["lim"], "262,144 context, 8,192 out")
        self.assertEqual(r["lim27"], "1,000,000 context, 32,000 out")

    def test_the_27b_default_keeps_the_two_rows_alone(self):
        r = run(self, self.OC % ("'qwen38/qwen3.8-27b'",
                "{'qwen38/qwen3.8-27b': {context: 1000000, output: 32000}}"))
        self.assertTrue(r["hidden"], r)
        self.assertEqual(r["lim27"], "1,000,000 context, 32,000 out")

    def test_no_default_no_row(self):
        r = run(self, self.OC % ("null", "{}"))
        self.assertTrue(r["hidden"], r)



class AnUnreadableOpencodeConfigSaysSo(unittest.TestCase):
    """U31: a config that does not parse read like an empty one: "none" for the default
    model, "not declared" for the limits."""

    def test_the_error_is_shown(self):
        r = run(self, r"""
        feed({opencode: {enabled: true, real: {present: true, default: null, limits: {}, error: 'Expecting value: line 3 column 5 (char 20)'},
                         launcher: {present: true, ours: true, cap: 200000}, follows: false, why: 'differs', fit: null}});
        report({state: txt('oc-state'), def: txt('oc-default'), lim: txt('oc-lim27')});
        """)
        self.assertIn("Expecting value", r["state"])
        self.assertNotIn("none", r["def"])
        self.assertNotIn("not declared", r["lim"])


class EveryOfferedSizeCanBeAskedFor(unittest.TestCase):
    """U32: 2400x1792 is 4.30 megapixels, over the 4.23 of the largest call measured, so the
    list offered a size the page itself always refused."""

    def test_each_size_passes(self):
        r = run(self, r"""
        $('img-prompt').value = 'a cat';
        const bad = [];
        for (const [v] of IMG_SIZES){ if (v === 'custom') continue; $('img-size').value = v; imgSync(); if (imgProblem()) bad.push(v); }
        report(bad);
        """)
        self.assertEqual(r, [])


class TheDecideCommandSurvivesAnApostrophe(unittest.TestCase):
    """U34: the state went into the curl line inside single quotes as it was typed, so
    "I'm losing sales" ended the shell string halfway."""

    def test_the_pasted_command_sends_the_payload(self):
        r = run(self, r"""
        $('s1-state').value = "I'm losing sales, it's urgent"; s1Curl();
        report({cmd: txt('s1-curl'), payload: s1Payload()});
        """)
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run(["bash", "-c", "curl(){ printf '%s\\n' \"$@\"; }\ncat(){ echo KEY; }\n" + r["cmd"]],
                               cwd=d, capture_output=True, text=True, timeout=20)
        self.assertEqual(p.returncode, 0, p.stderr)
        body = p.stdout[p.stdout.index("{"):]
        self.assertEqual(json.loads(body), r["payload"])


class TheDecideCommandKeepsTheKeyOffItsCommandLine(unittest.TestCase):
    """The pasted command spelled the key into curl's arguments, `-H "Authorization: Bearer
    $(cat ...)"`, where any local process reads it in /proc (found 2026-10-10). printf, a
    shell builtin, hands it to curl's standard input now (-H @-)."""

    def test_the_key_is_in_a_header_file_and_in_no_argument(self):
        r = run(self, r"""
        $('s1-state').value = 'a state'; s1Curl();
        report({cmd: txt('s1-curl')});
        """)
        fake = ("curl(){ for a in \"$@\"; do printf 'ARG %s\\n' \"$a\"; case \"$a\" in @*) "
                "printf 'FILE %s\\n' \"$(command cat \"${a#@}\")\";; esac; done; }\n"
                "cat(){ echo SECRET-KEY-VALUE; }\n")
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run(["bash", "-c", fake + r["cmd"]], cwd=d, capture_output=True, text=True, timeout=20)
        self.assertEqual(p.returncode, 0, p.stderr)
        args = [line[4:] for line in p.stdout.splitlines() if line.startswith("ARG ")]
        files = [line[5:] for line in p.stdout.splitlines() if line.startswith("FILE ")]
        self.assertTrue(args, p.stdout)
        self.assertFalse([a for a in args if "SECRET-KEY-VALUE" in a], args)
        self.assertIn("Authorization: Bearer SECRET-KEY-VALUE", files)


class DecideQuestionIdsStayUnique(unittest.TestCase):
    """U35: a new question took its type and the list's length plus one as its id, so after
    a removal two questions could share one, and the payload, keyed by id, kept one."""

    def test_a_new_question_takes_a_free_id(self):
        r = run(self, r"""
        s1Questions = [];
        const add = t => document.querySelector(`[data-addq="${t}"]`).click();
        add('noul'); add('noul'); s1Questions.splice(0, 1); add('noul');
        report({ids: s1Questions.map(q => q.id), sent: Object.keys(s1Payload().questions).length});
        """)
        self.assertEqual(len(r["ids"]), 2, r)
        self.assertEqual(len(set(r["ids"])), 2, r)
        self.assertEqual(r["sent"], 2)

    def test_two_typed_alike_are_refused_before_sending(self):
        r = run(self, r"""
        __fetch = async () => __response(200, {token: 't'});
        s1Questions = [{id: 'q', type: 'noul', instructions: 'a'}, {id: 'q', type: 'noul', instructions: 'b'}];
        $('s1-state').value = 'x';
        await s1Run();
        report({asked: __fetches.filter(f => f.url === '/api/systemone').length, toast: toastText()});
        """)
        self.assertEqual(r["asked"], 0)
        self.assertIn('"q"', r["toast"])


class ABusyLaneLeavesTheLastImageInPlace(unittest.TestCase):
    """U36: the frame of a new request replaced the last image at once, and a 409 (someone
    else generating) left the empty frame there."""

    def test_the_previous_image_comes_back(self):
        r = run(self, r"""
        __fetch = async url => url === '/api/csrf' ? __response(200, {token: 't'})
          : url === '/api/image/generate' ? __response(409, {error: 'this lane serves one image at a time'})
          : url === '/api/image' ? __response(200, {available: true, installed: true, progress: {}}) : new Promise(() => {});
        feed({lifecycle: life({'qwen38-sglang.service': eng('stopped'), 'qwen38-image.service': eng('ready', {target: 'image'})})});
        imgShow({data: [{b64_json: 'AAAA'}], inference_time_s: 38.2}, 'png');
        $('img-prompt').value = 'a cat'; imgSync();
        await imgRun();
        report({imgs: document.querySelectorAll('#img-screen img').length, meta: txt('img-meta')});
        """)
        self.assertEqual(r["imgs"], 1)
        self.assertIn("engine time", r["meta"])


class TenReferencesAtMost(unittest.TestCase):
    """U37: "Use a sample" checked the count before its twenty-second generation and added
    the sample after it, so references added meanwhile made eleven."""

    def test_the_sample_rechecks(self):
        r = run(self, r"""
        let answer;
        __fetch = url => url === '/api/csrf' ? Promise.resolve(__response(200, {token: 't'}))
          : url === '/api/image/generate' ? new Promise(ok => { answer = ok; }) : new Promise(() => {});
        feed({lifecycle: life({'qwen38-sglang.service': eng('stopped'), 'qwen38-image.service': eng('ready', {target: 'image'})})});
        IS.mode = 'edit'; IS.refs = Array.from({length: 9}, (_, i) => ({name: 'r' + i, dataUrl: 'data:image/png;base64,AA', w: 1, h: 1}));
        $('img-refsample').click(); await __settle();
        IS.refs.push({name: 'late', dataUrl: 'data:image/png;base64,AA', w: 1, h: 1});
        answer(__response(200, {image: {data: [{b64_json: 'BBBB'}]}})); await __settle(); await __settle();
        report(IS.refs.length);
        """)
        self.assertLessEqual(r, 10)


class ThePhonesSessionCardIsNotRewrittenForNothing(unittest.TestCase):
    """U38: the card's markup was written again every 500 ms, and a tap on iOS that
    straddles a rewrite is lost."""

    MARKUP = ('<html><head><meta name="theme-color" content="#fff"></head>'
              '<body><div id="root"><div>opencode</div></div></body></html>')

    def test_one_write_for_one_list(self):
        r = pagejs.run(self, HELPERS + r"""
        await __advance(1000);
        const card = document.getElementById('spark-sessions');
        let writes = 0; const set = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(card), 'innerHTML').set;
        Object.defineProperty(card, 'innerHTML', {set(v){ writes++; set.call(card, v); }, get(){ return card._html; }});
        await __advance(3000);
        report({card: !!card, writes});
        """, setup="__fetch = async () => __response(200, [{id: 's1', title: 'a session', directory: '/w', time: {updated: 1}}]);",
            scripts=("agent-mobile.js",), markup=self.MARKUP, opts={"media": {"(pointer: coarse)": True}})
        self.assertTrue(r["card"])
        self.assertEqual(r["writes"], 0)


class TheEditEstimateCountsItsReferences(unittest.TestCase):
    """U39: an edit cost six seconds more than a generation whatever it carried: ten
    references at 20 steps were announced at 26 s and measured at 69.6. Since v1.24.0 the
    estimate is the v0.5.21 runtime's, for both checkpoints (measured 2026-10-10: the base's
    edit 41.9 s and generation 34.3 s at 40 steps, the Turbo's 10.3 and 7.5 at its 8; ten
    references were measured on the runtime before, which was about 5 % slower)."""

    def test_the_measured_edits_and_generations(self):
        r = run(self, r"""
        report([imgEstimate({w: 1024, h: 1024, steps: 40, n: 1, editing: true, refs: 1}),
                imgEstimate({w: 1024, h: 1024, steps: 20, n: 1, editing: true, refs: 10}),
                imgEstimate({w: 1024, h: 1024, steps: 40, n: 1, editing: false}),
                imgEstimate({w: 1024, h: 1024, steps: 8, n: 1, editing: true, refs: 1}),
                imgEstimate({w: 1024, h: 1024, steps: 8, n: 1, editing: false}),
                imgEstimate({w: 2048, h: 2048, steps: 40, n: 1, editing: false}),
                imgEstimate({w: 512, h: 512, steps: 8, n: 1, editing: false})]);
        """)
        for got, measured in zip(r, (41.9, 69.6, 34.3, 10.3, 7.5, 182.8, 1.82)):
            self.assertAlmostEqual(got, measured, delta=measured * 0.1)


class SettingsLinksTheNotesAndSaysAStarHelps(unittest.TestCase):
    """v1.46.0 (Hasan, 2026-11-09): the Repo panel of Settings links the release notes and says, once and only
    there, that a star helps other owners find the project. Two links in the page, which the user opens or not: the
    page itself asks GitHub nothing. The notes of the version that runs are linked only once the latest release
    GitHub gave the cockpit's check is that version or a later one (a release is published after its code), and
    every release until then."""

    NOTES, REPO = "https://github.com/hasso5703/alzeo/releases", "https://github.com/hasso5703/alzeo"
    GENERIC = ["The release notes", NOTES, "_blank", "noopener"]

    def row(self, version="'1.46.0'", update="{installed: 'v1.46.0', latest: 'v1.46.0'}"):
        return run(self, r"""
        feed({config: Object.assign({}, CONFIG, {version: %s}), update: %s});
        const at = a => ['href', 'target', 'rel'].map(k => a.getAttribute(k));
        report({text: txt('rp-new'), notes: [txt('rp-notes')].concat(at($('rp-notes'))), star: at($('rp-star')),
                starText: txt('rp-star'), links: $('rp-new').querySelectorAll('a').length});
        """ % (version, update))

    def test_the_notes_of_the_version_that_runs_once_it_is_out(self):
        for version in ("'1.46.0'", "'v1.46.0'"):
            for latest in ("v1.46.0", "v1.46.1", "v1.47.0", "v1.100.0", "v2.0.0"):
                with self.subTest(version=version, latest=latest):
                    r = self.row(version, "{installed: 'v1.45.4', latest: '%s', behind: true}" % latest)
                    self.assertEqual(r["notes"], ["The notes of v1.46.0", self.NOTES + "/tag/v1.46.0", "_blank", "noopener"])
                    self.assertEqual(r["star"], [self.REPO, "_blank", "noopener"])
                    self.assertEqual(r["text"], "The notes of v1.46.0. If Alzeo serves you well, "
                                                "a star on GitHub helps other owners find it.")
                    self.assertEqual(r["starText"], "a star on GitHub")
                    self.assertEqual(r["links"], 2)

    def test_every_release_until_this_one_is_known_to_be_out(self):
        """The reference box is updated before the release is tagged, a box can be offline, and the check can be
        off: a link to a tag GitHub does not have yet would open on a 404. The check's `behind` does not tell: it
        compares the latest release with the last install this box recorded, and a cockpit restarted in the
        middle of an update already runs the new version (both found in review, 2026-11-10)."""
        for update in ("{installed: 'v1.46.0', latest: 'v1.45.4'}", "{installed: 'v1.45.3', latest: 'v1.45.4', behind: true}",
                       "{installed: 'v1.45.3', latest: 'v1.9.9', behind: true}", "{installed: 'v1.46.0', latest: null}",
                       "{installed: 'v1.46.0', latest: 'nightly'}", "{installed: 'v1.46.0', checked: false}", "{}", "undefined"):
            with self.subTest(update=update):
                r = self.row(update=update)
                self.assertEqual(r["notes"], self.GENERIC)
                self.assertEqual(r["star"], [self.REPO, "_blank", "noopener"])

    def test_a_version_it_cannot_read_links_every_release(self):
        for version in ("''", "'dev'", "undefined", "'1.46.0<script>'", "'1.46'"):
            with self.subTest(version=version):
                self.assertEqual(self.row(version, "{latest: 'v1.47.0', behind: true}")["notes"], self.GENERIC)

    def test_the_links_stay_the_same_nodes_from_one_frame_to_the_next(self):
        """The stream brings the whole state about once a second: links rebuilt each time lost the keyboard's focus
        and a click that straddled a frame (found in review, 2026-11-10)."""
        r = run(self, r"""
        const state = {config: Object.assign({}, CONFIG, {version: '1.46.0'}), update: {latest: 'v1.46.0'}};
        feed(state);
        const notes = $('rp-notes'), star = $('rp-star'), kids = $('rp-new').childNodes.length;
        let writes = 0; const set = notes.setAttribute.bind(notes); notes.setAttribute = (...a) => { writes++; set(...a); };
        feed(state); feed(state);
        report({same: notes === $('rp-notes') && star === $('rp-star'), inside: notes.parentNode === $('rp-new'),
                kids: $('rp-new').childNodes.length === kids, writes, links: $('rp-new').querySelectorAll('a').length});
        """)
        self.assertEqual(r, {"same": True, "inside": True, "kids": True, "writes": 0, "links": 2})


class TheCockpitsOwnPanelSaysItsModeAndItsShare(unittest.TestCase):
    """The rework of the row above dropped the two lines that fill these rows, which then read "…" for good, and
    no test read them (found in review, 2026-11-10)."""

    def test_the_two_rows_are_filled(self):
        for dry, mode in (("true", "dry run: logged and audited, nothing executed"),
                          ("false", "live: actions execute after your confirmation")):
            with self.subTest(dry=dry):
                r = run(self, r"""
                feed({config: Object.assign({}, CONFIG, {dry_run: %s, usable_frac: 0.92})});
                report([txt('ck-mode'), txt('ck-usable')]);
                """ % dry)
                self.assertEqual(r, [mode, "92 % of the KV pool for one prompt"])


class TheUpdateCommandsNameThisCheckout(unittest.TestCase):
    """U40: the update banner and the Agent view's install hint said cd ~/dgx-spark-qwen38
    whatever the checkout; the cockpit knows its own. And an update is the one command, run
    from it: Settings gave cd <repo> && ./install.sh, which fetches nothing, so it installed
    again the release the box already ran, and the banner a git pull that skips get.sh's
    guards (found in review, 2026-10-14)."""

    UPDATE = "cd /opt/qwen && curl -fsSL https://raw.githubusercontent.com/hasso5703/alzeo/main/get.sh | bash"

    def test_both_commands(self):
        r = run(self, r"""
        feed({config: Object.assign({}, CONFIG, {repo_dir: '/opt/qwen', terminal_only: {update_stack: 'cd /opt/qwen && ./install.sh', update: '%s'}}),
              update: {installed: 'v1.18.6', latest: 'v1.18.7', behind: true},
              agent: {enabled: false, opencode_found: null, pinned: '1.18.32'}});
        report({banner: txt('banners'), agent: txt('ag-cmd'), settings: txt('st-update'), line: txt('rp-upd')});
        """ % self.UPDATE)
        self.assertIn(self.UPDATE, r["banner"])
        self.assertNotIn("git pull", r["banner"])
        self.assertNotIn("~/dgx-spark-qwen38", r["banner"])
        # the Agent view's hint is the installer again, which is what it asks for
        self.assertEqual(r["agent"], "cd /opt/qwen && ./install.sh")
        self.assertEqual(r["settings"], self.UPDATE)
        self.assertIn("v1.18.7 is out", r["line"])
        self.assertNotIn("git pull", r["line"])

    def test_the_update_command_is_copied_whole(self):
        r = run(self, r"""
        feed({config: Object.assign({}, CONFIG, {repo_dir: '/opt/qwen', terminal_only: {update_stack: 'cd /opt/qwen && ./install.sh', update: '%s'}})});
        let copied = null; navigator.clipboard.writeText = async t => { copied = t; };
        $('st-copy').click(); await __settle();
        report(copied);
        """ % self.UPDATE)
        self.assertEqual(r, self.UPDATE)

    def test_the_copy_icon_turns_into_a_green_check_and_back(self):
        r = run(self, r"""
        feed({config: Object.assign({}, CONFIG, {repo_dir: '/opt/qwen', terminal_only: {update_stack: 'cd /opt/qwen && ./install.sh', update: '%s'}})});
        let copied = null; navigator.clipboard.writeText = async t => { copied = t; };
        const b = $('st-copy');
        const before = {label: b.getAttribute('aria-label'), copy: !!b.querySelector('.g-copy'), check: !!b.querySelector('.g-check'),
                        copied: b.classList.contains('copied'), svg: !!b.querySelector('svg')};
        b.click(); await __settle();
        const during = {label: b.getAttribute('aria-label'), copied: b.classList.contains('copied')};
        await __advance(1700); await __settle();
        const after = {label: b.getAttribute('aria-label'), copied: b.classList.contains('copied')};
        report({before, during, after, copied});
        """ % self.UPDATE)
        self.assertEqual(r["before"], {"label": "Copy the update command", "copy": True, "check": True,
                                       "copied": False, "svg": True})
        self.assertEqual(r["during"], {"label": "Copied", "copied": True})
        self.assertEqual(r["after"], {"label": "Copy the update command", "copied": False})
        self.assertEqual(r["copied"], self.UPDATE)

    def test_a_server_that_sends_none_gets_the_same_from_the_page(self):
        # a page newer than the process that serves it builds the commands itself: the same
        # long form as the server's, get.sh from GitHub itself (v1.41.0)
        r = run(self, r"""
        feed({config: Object.assign({}, CONFIG, {repo_dir: '/opt/qwen', terminal_only: undefined})});
        report({update: updateCmd(F.config), settings: txt('st-update'), rec: recommendedCmd(F.config)});
        """)
        self.assertEqual(r["update"], self.UPDATE)
        self.assertEqual(r["settings"], self.UPDATE)
        self.assertEqual(r["rec"], self.UPDATE + " -s -- --recommended")


class TheReleaseLineSaysWhichWay(unittest.TestCase):
    """Library's release line compared the two tags as strings: a box ahead of the newest
    release, as one that develops this repo is, was told an update was out (found in review,
    2026-10-14). It reads which way from the route, which compares numbers."""

    def test_ahead_behind_and_level(self):
        r = run(self, r"""
        const line = async rel => {
          __fetch = async url => url.startsWith('/api/upstream') ? __response(200, {models: [], release: rel}) : new Promise(() => {});
          await checkUpstream(); return txt('up-line'); };
        report([await line({local: 'v1.31.0', latest: 'v1.30.0', behind: false, ahead: true}),
                await line({local: 'v1.30.0', latest: 'v1.31.0', behind: true, ahead: false}),
                await line({local: 'v1.31.0', latest: 'v1.31.0', behind: false, ahead: false})]);
        """)
        self.assertNotIn("an update is out", r[0])
        self.assertIn("newer than the latest release", r[0])
        self.assertIn("an update is out", r[1])
        self.assertIn("up to date", r[2])


class TheModelsViewDeletesOnlyWhatItMay(unittest.TestCase):
    """Library's checkpoints say, for each stray revision, what deleting it frees or why it is
    kept; one button deletes the ones the scan offers, after a sheet that names each of them,
    and sends no name and no path (the models view, 2026-10-14)."""

    GIB = 2 ** 30
    REG = {"images": [], "other_models": [], "caches": ["/c"],
           "models": [{"repo_id": "RadixArk/Qwen3.8-27B-DSpark", "cache": "/c", "disk_bytes": 3 * GIB,
                       "revisions": [{"rev": "a" * 40, "bytes": 2 * GIB, "status": "pinned", "pin": "DRAFT_REV"},
                                     {"rev": "b" * 40, "bytes": GIB, "status": "stray", "pin": None,
                                      "delete": {"bytes": GIB}},
                                     {"rev": "c" * 40, "bytes": GIB, "status": "stray", "pin": None,
                                      "delete": {"refused": "refs/main names it, and a load by name reads it"}}]}]}

    def scan(self, reg, then=""):
        return run(self, r"""
        __fetch = async (url, init) => url.startsWith('/api/registry') ? __response(200, %s)
          : url === '/api/csrf' ? __response(200, {token: 't'})
          : url === '/api/action' ? __response(202, {job: 'j1', argv: null, warnings: [], dry_run: false})
          : new Promise(() => {});
        await scanRegistry();
        const rows = [...$('reg-models').tBodies[0].rows].map(tr => tr.textContent);
        const btn = {shown: !$('reg-del').hidden, text: txt('reg-del')};
        %s
        """ % (json.dumps(reg), then or "report({rows, btn});"))

    def test_the_offered_strays_go_after_a_sheet_that_names_them(self):
        r = self.scan(self.REG, r"""
        $('reg-del').click(); await __settle();
        const sheet = {title: txt('sh-title'), lede: txt('sh-lede'), open: !$('scrim').hidden};
        $('sh-go').click(); await __settle();
        const post = __fetches.find(f => f.url === '/api/action');
        report({rows, btn, sheet, sent: post ? JSON.parse(post.init.body) : null});""")
        self.assertIn("frees 1.0 GiB", r["rows"][1])
        self.assertIn("kept: refs/main names it", r["rows"][2])
        self.assertEqual(r["btn"], {"shown": True, "text": "Delete 1 stray revision, frees 1.0 GiB"})
        self.assertTrue(r["sheet"]["open"])
        self.assertIn("Qwen3.8-27B-DSpark bbbbbbbbbb (1.0 GiB)", r["sheet"]["lede"])
        self.assertNotIn("cccccccccc", r["sheet"]["lede"])
        self.assertEqual(r["sent"], {"name": "delete_strays", "params": {}, "csrf": "t"})

    def test_no_deletable_stray_no_button(self):
        reg = json.loads(json.dumps(self.REG))
        reg["models"][0]["revisions"] = reg["models"][0]["revisions"][::2]     # the pinned one and the kept one
        r = self.scan(reg)
        self.assertFalse(r["btn"]["shown"])


class TheModelsViewDownloadsWhatALaneCanLoad(unittest.TestCase):
    """Library says, for each target a Load can switch to, whether its checkpoint is on disk,
    begun or not downloaded, and offers Download where its lane is installed: the switch with
    --fetch, which changes nothing else (2026-10-14)."""

    REG = {"images": [], "other_models": [], "caches": ["/c"], "models": [],
           "targets": [{"target": "stock", "repo": "RadixArk/Qwen3.8-27B-NVFP4", "rev": "a" * 40, "state": "complete", "installed": True},
                       {"target": "kolibri-nvfp4", "repo": "Quantinine/Kolibri-1-NVFP4A16-FP8", "rev": "b" * 40, "state": "absent", "installed": True},
                       {"target": "kolibri", "repo": "Aleph-Alpha/Kolibri-1", "rev": "c" * 40, "state": "incomplete", "installed": True},
                       {"target": "image", "repo": "Qwen/Qwen-Image-2.1", "rev": "d" * 40, "state": "absent", "installed": False}]}

    def test_download_where_a_lane_is_installed_and_its_checkpoint_is_not_whole(self):
        r = run(self, r"""
        __fetch = async (url, init) => url.startsWith('/api/registry') ? __response(200, %s)
          : url === '/api/csrf' ? __response(200, {token: 't'})
          : url === '/api/action' ? __response(202, {job: 'j1', argv: null, warnings: [], dry_run: false})
          : new Promise(() => {});
        await scanRegistry();
        const rows = [...$('reg-targets').tBodies[0].rows].map(tr => tr.textContent);
        const btns = [...$('reg-targets').querySelectorAll('button')];
        btns[0].click(); await __settle();
        const sheet = {title: txt('sh-title'), lede: txt('sh-lede'), cmd: txt('sh-cmd'), open: !$('scrim').hidden};
        $('sh-go').click(); await __settle();
        const post = __fetches.find(f => f.url === '/api/action');
        report({rows, labels: btns.map(b => b.textContent), sheet, sent: post ? JSON.parse(post.init.body) : null});
        """ % json.dumps(self.REG))
        self.assertEqual(len(r["rows"]), 4)
        self.assertIn("on disk", r["rows"][0])
        self.assertIn("its lane is not installed", r["rows"][3])
        self.assertEqual(r["labels"], ["Download", "Finish the download"])
        self.assertTrue(r["sheet"]["open"])
        self.assertIn("nothing else", r["sheet"]["lede"])
        self.assertEqual(r["sheet"]["cmd"], "bash switch-model.sh kolibri-nvfp4 --fetch")
        self.assertEqual(r["sent"], {"name": "fetch", "params": {"target": "kolibri-nvfp4"}, "csrf": "t"})

    def test_a_lane_not_prepared_offers_its_first_load_and_no_download(self):
        # the download runs in the lane's own image or venv, which only its first Load builds:
        # Download there failed on a lane installed on demand (2026-10-15)
        r = run(self, r"""
        feed({lanes_ready: {kolibri: false, image: true, video: true, flash: true}});
        __fetch = async (url, init) => url.startsWith('/api/registry') ? __response(200, %s) : new Promise(() => {});
        await scanRegistry();
        report({rows: [...$('reg-targets').tBodies[0].rows].map(tr => tr.textContent),
                btns: [...$('reg-targets').querySelectorAll('button')].length});
        """ % json.dumps(self.REG))
        self.assertEqual(r["btns"], 0)
        self.assertIn("its first Load downloads it", r["rows"][1])
        self.assertIn("its first Load downloads it", r["rows"][2])
        self.assertIn("its lane is not installed", r["rows"][3])


class ExampleNamesCountRight(unittest.TestCase):
    """U41: the "Twenty options" example had eight."""

    def test_counts(self):
        r = run(self, "report(Object.entries(S1_EXAMPLES).map(([n, e]) => [n, e.questions.map(q => (q.criteria || q.levels || []).length)]));")
        words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "ten": 10, "twenty": 20}
        for name, counts in r:
            m = re.match(r"(\w+) options$", name)
            if m:
                with self.subTest(name=name):
                    self.assertIn(words[m.group(1).lower()], counts)


class TheExampleShowsWhichIsLoaded(unittest.TestCase):
    """U42: the first example stayed highlighted whichever was loaded."""

    def test_the_highlight_moves(self):
        r = run(self, r"""
        const out = {};
        for (const box of ['img-examples', 's1-examples', 'vid-examples']){
          const bs = [...document.querySelectorAll('#' + box + ' button')];
          bs[2].click();
          out[box] = bs.map(b => b.getAttribute('aria-pressed'));
        }
        report(out);
        """)
        for box, pressed in r.items():
            with self.subTest(box=box):
                self.assertEqual(pressed[2], "true")
                self.assertEqual(pressed.count("true"), 1)


class TheModeControlsSayWhichIsChosen(unittest.TestCase):
    """The Video tab's "Text only" and "First + last frames" were two grey buttons: which one
    was on could not be seen (Hasan's screenshot, 2026-09-29). Each mode is a radio in a
    group, and exactly one is checked."""

    def test_one_checked_radio_per_group(self):
        r = run(self, r"""
        const out = {};
        for (const g of ['vid-mode', 'vid-size', 'img-mode']){
          const bs = [...document.querySelectorAll('#' + g + ' button')];
          bs[1].click();
          out[g] = {role: $(g).getAttribute('role'), checked: bs.map(b => b.getAttribute('aria-checked')), roles: bs.map(b => b.getAttribute('role'))};
        }
        report(out);
        """)
        for g, v in r.items():
            with self.subTest(g=g):
                self.assertEqual(v["role"], "radiogroup")
                self.assertEqual(v["checked"], ["false", "true"])
                self.assertEqual(set(v["roles"]), {"radio"})
        rules = {s.strip() for sel, media, _ in css_rules() for s in sel.split(",")}
        self.assertIn('.seg button[aria-checked="true"]', rules, "the chosen one looks chosen")


class LiveRegionsSayWhatChanged(unittest.TestCase):
    """The lane pill and the job strip were live regions whose text changed every second (a
    boot's elapsed time, a job's clock): a screen reader read them again every second. One
    quiet region says a sentence when the lane or the job changes state, and nothing on a
    tick."""

    def test_the_moving_containers_are_not_live(self):
        for anchor in ('id="serving"', 'id="dock"', 'id="minipool"'):
            with self.subTest(anchor=anchor):
                tag = PAGE[PAGE.rindex("<", 0, PAGE.index(anchor)):PAGE.index(">", PAGE.index(anchor))]
                self.assertNotIn("aria-live", tag)

    def test_the_lane_says_its_state_once(self):
        r = run(self, r"""
        const said = [];
        const tick = (state, elapsed) => { feed({lifecycle: life({'qwen38-flash.service': eng(state, {target: 'flash', elapsed})})}); said.push(txt('sayer')); };
        tick('loading-weights', 10); tick('loading-weights', 11); tick('loading-weights', 12); tick('ready', 13); tick('ready', 14);
        report({said, live: $('sayer').getAttribute('aria-live')});
        """)
        self.assertEqual(r["live"], "polite")
        self.assertEqual(len(set(r["said"])), 2, r["said"])
        self.assertIn("ready", r["said"][-1])

    def test_the_job_says_its_start_and_its_end(self):
        r = run(self, r"""
        const job = (status, elapsed, last) => ({id: 'j', action: 'smoke', params: {}, status, started: Date.now() / 1000 - elapsed,
                                                 elapsed, lines: [last]});
        const said = [];
        [1, 2, 3].forEach(s => { feed({job: {current: job('running', s, 'line ' + s), recent: []}}); said.push(txt('sayer')); });
        feed({job: {current: null, recent: [Object.assign(job('done', 4, 'end'), {ended: Date.now() / 1000, rc: 0})]}}); said.push(txt('sayer'));
        report({said});
        """)
        self.assertEqual(len(set(r["said"])), 2, r["said"])


class AVideoLaneIsNotNamedAfterItsOwnModel(unittest.TestCase):
    """QA of the live page (2026-09-28): the Engines row read "qwen38-video · MiniMax-H3 H3".
    The video unit is named after the model it serves, and the target short said it again."""

    def test_the_label_says_the_model_once(self):
        r = run(self, r"""
        feed({lifecycle: life({'qwen38-video.service': eng('ready', {target: 'video'}), 'qwen38-image.service': eng('ready', {target: 'image'})})});
        report([laneLabel('qwen38-video.service'), laneLabel('qwen38-image.service')]);
        """)
        # their official names (decision 1180): the model once, then who publishes it
        self.assertEqual(r, ["MiniMax-H3 · MiniMax", "Qwen-Image 2.1 · Qwen"])


class LoadingALaneIsOneJourney(unittest.TestCase):
    """Loading a lane took three buttons in an order the page explained in a list (switch,
    stop the serving lane, start this one), and the list stayed on screen after its steps
    were done (seen live, 2026-09-29). Load is one sheet that names each step and its exact
    command, and runs them one job after the other."""

    def test_the_steps_are_the_ones_still_to_do(self):
        r = run(self, r"""
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-flash.service': eng('ready', {target: 'flash'}), 'qwen38-video.service': eng('stopped', {target: 'video'})})});
        askJourney('video');
        const steps = [...$('sh-journey').children].map(li => li.textContent);
        closeSheet();
        const video = JSON.parse(JSON.stringify(UNITS)); video.units['qwen38-video.service'].enabled = 'enabled'; video.units['qwen38-sglang.service'].enabled = 'disabled';
        feed({units: video, lifecycle: life({'qwen38-video.service': eng('stopped', {target: 'video'})})});
        askJourney('video');
        const after = [...$('sh-journey').children].map(li => li.textContent);
        report({steps, after});
        """)
        self.assertEqual(len(r["steps"]), 3, r["steps"])
        self.assertIn("switch-model.sh video", r["steps"][0])
        self.assertIn("systemctl stop qwen38-flash.service", r["steps"][1])
        self.assertIn("systemctl start qwen38-video.service", r["steps"][2])
        self.assertEqual(len(r["after"]), 1, "switched and nothing serving: one step left")
        self.assertIn("start qwen38-video.service", r["after"][0])

    def test_it_runs_each_step_after_the_last_one_finished(self):
        r = run(self, r"""
        const jobs = []; let n = 0;
        __fetch = async (url, init) => {
          if (url === '/api/csrf') return __response(200, {token: 't'});
          if (url === '/api/action'){ const b = JSON.parse(init.body); jobs.push(b); return __response(202, {job: 'j' + (++n)}); }
          return new Promise(() => {});
        };
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-flash.service': eng('ready', {target: 'flash'}), 'qwen38-video.service': eng('stopped', {target: 'video'})})});
        askJourney('video'); $('sh-go').click(); await __settle();
        const afterFirst = jobs.length;
        feed({job: {current: null, recent: [{id: 'j1', action: 'switch', params: {target: 'video'}, status: 'done', rc: 0, started: 1, ended: 2, elapsed: 1}]}});
        await __advance(600); await __settle();
        const afterSecond = jobs.length;
        feed({job: {current: null, recent: [{id: 'j2', action: 'unit', params: {verb: 'stop', unit: 'qwen38-flash.service'}, status: 'done', rc: 0, started: 3, ended: 4, elapsed: 1}]},
              lifecycle: life({'qwen38-flash.service': eng('stopped', {target: 'flash'}), 'qwen38-video.service': eng('stopped', {target: 'video'})})});
        await __advance(1200); await __settle();
        report({afterFirst, afterSecond, names: jobs.map(j => j.name + ':' + (j.params.verb || j.params.target))});
        """)
        self.assertEqual(r["afterFirst"], 1, "the second step waits for the first job to finish")
        self.assertEqual(r["afterSecond"], 2)
        self.assertEqual(r["names"], ["switch:video", "unit:stop", "unit:start"])


class AClientIsToldWhereToSendItsRequests(unittest.TestCase):
    """Hasan (2026-10-18): the address to give a client, plain and in sight, for whoever reads nothing else. The Now
    view says it with the model that serves and where the key is, ready to copy, and never shows the key."""

    BODY = r"""
    location.hostname = %s;
    feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')}),
          engine_info: {served_target: 'stock', info: {served_model_name: 'qwen3.8-27b'}},
          api: {known: true, port: 30001, bind: %s, tls: %s, client_keys: false, key_file: '/home/u/.config/qwen38/api-key',
                addresses: [{iface: 'tailscale0', addr: '100.101.102.103'}, {iface: 'enP7s7', addr: '192.168.1.20'}]}});
    report({facts: txt('api-facts'), aside: txt('api-aside'),
            copies: [...document.querySelectorAll('#api-facts .copy-icon')].map(b => b.getAttribute('aria-label')),
            links: [...$('api-copy').children].map(b => b.textContent)});
    """

    def test_the_address_the_page_was_reached_by_the_model_and_where_the_key_is(self):
        r = run(self, self.BODY % ("'100.101.102.103'", "'0.0.0.0'", "false"))
        self.assertIn("OpenAI APIhttp://100.101.102.103:30001/v1", r["facts"])
        self.assertIn("Anthropic APIhttp://100.101.102.103:30001", r["facts"])
        self.assertIn("Modelqwen3.8-27b", r["facts"])
        self.assertIn("/home/u/.config/qwen38/api-key on the box", r["facts"])
        self.assertNotIn("Other machines", r["facts"])
        self.assertEqual(r["copies"], ["Copy the OpenAI API address", "Copy the Anthropic API address",
                                       "Copy the Claude Code launcher", "Copy a test call"])
        self.assertEqual(r["links"], ["Every client, step by step"])

    def test_a_proxy_on_the_box_alone_says_so_and_tls_is_https(self):
        r = run(self, self.BODY % ("'100.101.102.103'", "'127.0.0.1'", "false"))
        self.assertIn("OpenAI APIhttp://127.0.0.1:30001/v1", r["facts"])
        self.assertIn("Other machines", r["facts"])
        self.assertEqual(r["aside"], "from this box only")
        self.assertIn("(PROXY_BIND=127.0.0.1)", r["facts"])
        r = run(self, self.BODY % ("'box.example.ts.net'", "'0.0.0.0'", "true"))
        self.assertIn("OpenAI APIhttps://box.example.ts.net:30001/v1", r["facts"])

    def test_the_reviews_cases(self):
        # review of v1.45.1: client keys refuse the cockpit's login; an IPv6 page; the model of the lane before a switch;
        # a port not read; a file not read; the panel rebuilt at every tick of the lanes lost a selection
        r = run(self, r"""
        let copied = null; copyText = t => { copied = t; };
        location.hostname = '[fd7a:115c::1]';
        const api = (o) => Object.assign({known: true, port: 30001, bind: '0.0.0.0', tls: false, client_keys: false,
                                          key_file: '/home/u/.config/qwen38/api-key', addresses: []}, o);
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')}),
              engine_info: {served_target: 'stock', info: {served_model_name: 'qwen3.8-27b'}}, api: api({client_keys: true})});
        const v6 = txt('api-facts');
        document.querySelector('#api-facts .copy-icon[aria-label="Copy a test call"]').click();
        const test = copied;
        const dd = $('api-facts').querySelector('dd');
        feed({lifecycle: life({'qwen38-sglang.service': eng('ready', {elapsed: 602})})});
        const same = $('api-facts').querySelector('dd') === dd;
        feed({lifecycle: life({'qwen38-sglang.service': eng('ready', {target: 'uncensored'})})});
        const switched = txt('api-facts');
        feed({api: api({known: false, env_unread: true})});
        report({v6, test, same, switched, aside: txt('api-aside'), unread: txt('api-facts')});
        """)
        self.assertIn("OpenAI APIhttp://[fd7a:115c::1]:30001/v1", r["v6"])
        self.assertIn("a client key of yours", r["v6"])
        self.assertIn("the cockpit's login included", r["v6"])
        self.assertIn("with your client key in $YOUR_CLIENT_KEY", r["v6"])
        self.assertNotIn("with the key read from its file", r["v6"])
        self.assertIn("-H @<(printf 'Authorization: Bearer %s\\n' \"$YOUR_CLIENT_KEY\")", r["test"])
        self.assertNotIn("api-key", r["test"])
        self.assertNotIn('-H "Authorization', r["test"], "the key in curl's arguments, read by any local user")
        self.assertTrue(r["same"], "rebuilt though nothing it says changed")
        self.assertIn("Modelreading the lane that serves", r["switched"])
        self.assertEqual(r["aside"], "its port not read: 30001 assumed")
        self.assertIn("Not readthe proxy's environment file", r["unread"])

    def test_a_page_opened_on_the_box_gives_its_other_addresses(self):
        # a proxy on every interface, the page on 127.0.0.1: it said the proxy listened on the box only, with
        # PROXY_BIND=0.0.0.0 to open it (captures of 2026-11-09)
        r = run(self, self.BODY % ("'127.0.0.1'", "'0.0.0.0'", "false"))
        self.assertNotIn("Other machines", r["facts"])
        self.assertNotEqual(r["aside"], "from this box only")
        self.assertIn("From another machinehttp://100.101.102.103:30001/v1 (tailscale0)\nhttp://192.168.1.20:30001/v1 (enP7s7)",
                      r["facts"])



class ALaneSaysTheWindowItsUnitRuns(unittest.TestCase):
    """Discussion #63 (2026-11-09): FLASH_LOCAL_CONTEXT=1m serves 1,048,576 tokens, and the lane's words, written for its
    native window, said "262K tokens of context" of it. The engine table reads each unit's window."""

    def test_the_fp4_local_lane_says_1m_when_its_unit_runs_it(self):
        r = run(self, r"""
        const row = (window) => ({engine: 'vLLM', version: 'b12x build 8244d1c', label: 'vLLM b12x build 8244d1c', pin: 'p',
                                  reports: 'x', pinned: true, window});
        const U = JSON.parse(JSON.stringify(UNITS)); U.units['qwen38-flash-local.service'] = {active: 'inactive', enabled: 'disabled'};
        feed({config: CONFIG, units: U, lifecycle: life({'qwen38-sglang.service': eng('ready')}),
              engine_table: {table: {'qwen38-flash-local.service': row(262144)}}});
        const native = BAYS.get('qwen38-flash-local.service').kind.textContent;
        feed({engine_table: {table: {'qwen38-flash-local.service': row(1048576)}}, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
        report({native, wide: BAYS.get('qwen38-flash-local.service').kind.textContent});
        """)
        self.assertEqual(r["native"], "Text and images, 262K tokens of context")
        self.assertEqual(r["wide"], "Text and images, 1M tokens of context")

    def test_the_unsloth_lane_says_262k_by_default_and_1m_in_its_1m_mode(self):
        # FLASH_UNSLOTH_CONTEXT=1m (decisions 1316 and 1318, 2026-11-12): one request at 1,048,576 tokens, where each of
        # the two requests of its default has 262,144
        r = run(self, r"""
        const row = (window) => ({engine: 'llama.cpp', version: 'b12316', label: 'llama.cpp b12316', pin: 'p',
                                  reports: 'x', pinned: true, window});
        const U = JSON.parse(JSON.stringify(UNITS)); U.units['qwen38-flash-unsloth.service'] = {active: 'inactive', enabled: 'disabled'};
        feed({config: CONFIG, units: U, lifecycle: life({'qwen38-sglang.service': eng('ready')}),
              engine_table: {table: {'qwen38-flash-unsloth.service': row(262144)}}});
        const native = BAYS.get('qwen38-flash-unsloth.service').kind.textContent;
        feed({engine_table: {table: {'qwen38-flash-unsloth.service': row(1048576)}}, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
        report({native, wide: BAYS.get('qwen38-flash-unsloth.service').kind.textContent});
        """)
        self.assertEqual(r["native"], "Text, 262K tokens of context")
        self.assertEqual(r["wide"], "Text, 1M tokens of context")

    def test_the_lane_that_serves_says_its_engines_window(self):
        # a unit staged again while its lane serves names a window its engine does not run yet: the page said "1M" of
        # an engine serving 262,144 (code review of v1.45.2). The lane that serves says its engine's, the unit the others
        r = run(self, r"""
        const row = (window) => ({engine: 'vLLM', version: 'b12x build 8244d1c', label: 'vLLM b12x build 8244d1c', pin: 'p',
                                  reports: 'x', pinned: true, window});
        const U = JSON.parse(JSON.stringify(UNITS)); U.units['qwen38-flash-local.service'] = {active: 'active', enabled: 'enabled'};
        const life2 = life({'qwen38-flash-local.service': eng('ready')});
        feed({config: CONFIG, units: U, lifecycle: life2, engine_table: {table: {'qwen38-flash-local.service': row(1048576)}}});
        feed({engine_info: {served_target: null, info: {context_length: 262144, version: '0.20.1'}}});
        feed({lifecycle: life2, engine_table: {table: {'qwen38-flash-local.service': row(1048576)}}});
        const restaged = BAYS.get('qwen38-flash-local.service').kind.textContent;
        feed({engine_info: {served_target: null, info: {context_length: 1048576, version: '0.20.1'}}});
        feed({lifecycle: life2, engine_table: {table: {'qwen38-flash-local.service': row(262144)}}});
        report({restaged, wide: BAYS.get('qwen38-flash-local.service').kind.textContent});
        """)
        self.assertEqual(r["restaged"], "Text and images, 262K tokens of context")
        self.assertEqual(r["wide"], "Text and images, 1M tokens of context")


class TheNowViewSaysThePortTheImageLaneListensOn(unittest.TestCase):
    """The Now view wrote 127.0.0.1:30020 of the image lane whatever port its unit gives it (IMAGE_PORT), where the
    video lane's line beside it says the port the cockpit reads in its unit (found 2026-11-10). It says the port the
    Image view was told, as the video's says the Video view's."""

    def test_the_port_the_cockpit_reads_in_the_unit(self):
        r = run(self, r"""
        __fetch = async url => url === '/api/image' ? __response(200, {installed: true, available: true, state: 'ready',
            port: 30120, host: '127.0.0.1', unit: 'qwen38-image.service', progress: {}}) : new Promise(() => {});
        const U = JSON.parse(JSON.stringify(UNITS));
        U.units['qwen38-sglang.service'] = {active: 'inactive', enabled: 'disabled'};
        U.units['qwen38-image.service'] = {active: 'active', enabled: 'enabled'};
        feed({config: CONFIG, units: U, lifecycle: life({'qwen38-sglang.service': eng('stopped'),
                                                         'qwen38-image.service': eng('ready', {target: 'image'})})});
        const before = txt('act-facts');
        await imgLane();
        renderActivity();
        report({before, after: txt('act-facts')});
        """)
        self.assertIn("127.0.0.1:30020, behind this cockpit", r["before"], "until the cockpit says it, the default")
        self.assertIn("127.0.0.1:30120, behind this cockpit", r["after"])

    def test_an_answer_for_the_other_lane_is_not_kept_and_is_asked_again(self):
        # mid-switch the route answers for the lane going: not this one's port, and the next render asks again (review of
        # v1.50: it never asked again, and said the default for good)
        r = run(self, r"""
        let calls = 0;
        __fetch = async url => { calls++; return __response(200, calls === 1 ? {port: 30120, unit: 'qwen38-image.service'}
                                                                       : {port: 30126, unit: 'qwen38-image-h3.service'}); };
        const settle = async () => { for (let i = 0; i < 20; i++) await null; };
        imgPortAsk('qwen38-image-h3.service'); await settle();
        const first = imgNowPort('qwen38-image-h3.service');
        imgPortAsk('qwen38-image-h3.service'); await settle();
        report({first, then: imgNowPort('qwen38-image-h3.service'), calls});
        """)
        self.assertEqual((r["first"], r["then"], r["calls"]), (30026, 30126, 2))

    def test_the_other_image_lane_says_its_own_default_then_its_own_port(self):
        # MiniMax-H3-Image (30026): neither Qwen-Image's default nor the port the cockpit read for that other lane
        r = run(self, r"""
        __fetch = async url => url === '/api/image' ? __response(200, {installed: true, available: true, state: 'ready',
            port: 30126, host: '127.0.0.1', unit: 'qwen38-image-h3.service', progress: {}}) : new Promise(() => {});
        Object.assign(IMG_NOW, {port: 30120, unit: 'qwen38-image.service'});
        const U = JSON.parse(JSON.stringify(UNITS));
        U.units['qwen38-sglang.service'] = {active: 'inactive', enabled: 'disabled'};
        U.units['qwen38-image-h3.service'] = {active: 'active', enabled: 'enabled'};
        feed({config: CONFIG, units: U, lifecycle: life({'qwen38-sglang.service': eng('stopped'),
                                                         'qwen38-image-h3.service': eng('ready', {target: 'image-h3'})})});
        const before = txt('act-facts');
        await imgLane();
        renderActivity();
        report({before, after: txt('act-facts')});
        """)
        self.assertIn("127.0.0.1:30026, behind this cockpit", r["before"], "its own default, not the other lane's port")
        self.assertIn("127.0.0.1:30126, behind this cockpit", r["after"])

class TheSettingsPanelNamesTheChannel(unittest.TestCase):
    """M3 of the review of feat/canal-stable (2026-11-20): the config payload has named
    the update channel since the branch's second commit, and its message promised the
    page would say which one this box is on. Nothing read it. The Repo panel, beside the
    version and the update, is where the operator looks before running one."""

    def test_both_channels_with_their_switch(self):
        for ch, said, switch in (("stable", "stable (the latest published release)",
                                  "Follow main instead: curl -fsSL https://get.alzeo.ai | bash -s -- --edge"),
                                 ("edge", "edge (main)",
                                  "Back to the published releases: curl -fsSL https://get.alzeo.ai | bash -s -- --stable")):
            with self.subTest(channel=ch):
                r = run(self, r"""
                feed({config: Object.assign({}, CONFIG, {channel: '%s'}),
                      repo: {tag: 'v1.54.0', branch: 'stable', head: 'abc def', dirty: false}});
                report({line: txt('rp-channel'), title: $('rp-channel') ? $('rp-channel').title : null});
                """ % ch)
                self.assertEqual(r["line"], said)
                self.assertEqual(r["title"], switch)

    def test_a_config_without_the_channel_says_stable(self):
        # a cockpit older than the channel, or a payload the page does not know: the default,
        # which is also what get.sh installs with no channel file
        r = run(self, r"""
        feed({config: CONFIG, repo: {tag: 'v1.54.0', branch: 'stable', head: 'abc def', dirty: false}});
        report(txt('rp-channel'));
        """)
        self.assertEqual(r, "stable (the latest published release)")


if __name__ == "__main__":
    unittest.main()
