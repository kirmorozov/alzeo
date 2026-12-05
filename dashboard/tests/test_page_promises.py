#!/usr/bin/env python3
"""What the page says it does, and does: the promises an audit of 2026-11-30 found not kept.

Each class is one of them, reproduced before it was fixed. The page's scripts run in node on a DOM
built from the page's own markup (pagejs.py); what needs the two halves reads the other from its
source.
"""
import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pagejs  # noqa: E402
from test_page_behaviour import run  # noqa: E402

REPO = pagejs.DASH.parent
HTML = (pagejs.STATIC / "index.html").read_text()


class ThePortsOfTheBox(unittest.TestCase):
    """PORT= and PROXY_PORT= are options of the installer: the page said :30000 and :30001 on every box, next to a
    "Connect a client" that named the real one."""

    def test_the_page_says_the_ports_the_cockpit_read(self):
        r = run(self, r"""
        feed({config: Object.assign({}, CONFIG, {ports: {engine: 31000, proxy: 31001}}), units: UNITS,
              lifecycle: life({'qwen38-sglang.service': eng('ready')}), feed: {rows: []}});
        const text = [$('view-lanes').textContent, $('view-traffic').textContent].join(' ');
        LCARDS.get('qwen38-sglang.service').stop.click();
        const stop = txt('sh-warns'); closeSheet();
        askAction('unit', {verb: 'stop', unit: PROXY_UNIT}, []);
        report({text, stop, proxy: txt('sh-lede'), empty: txt('feed-empty')});
        """)
        for said in (r["text"], r["stop"], r["proxy"], r["empty"]):
            self.assertIn(":31001", said)
        self.assertIn(":31000", r["text"])
        self.assertNotRegex(" ".join(r.values()), r"3000[01]")


class TheLoadSheetSaysItsDownload(unittest.TestCase):
    """A Load of a version this box does not have said "about 13 min in all" over 133 GB of download, its step "Verifies the
    checkpoint", and four lanes' notes named no size at all. The server knows what is here, as Library does, and the room
    on its disk: the sheet says both, before the first click."""

    SHEET = r"""
    const U = JSON.parse(JSON.stringify(UNITS));
    const plan = %s;
    __fetch = async url => String(url).startsWith('/api/load-plan') ? (window.__asked = String(url), plan ? __response(200, plan) : __response(500, {error: 'x'})) : new Promise(() => {});
    feed({config: CONFIG, units: U, machine: {mem: {}, disks: {docker: {free: 128e9, total: 1e12}}}, lanes_ready: {flash: true}, lanes_startable: {flash: true},
          lifecycle: life({'qwen38-sglang.service': eng('ready', {target: 'stock'}), 'qwen38-flash.service': eng('stopped', {target: 'flash'})})});
    askJourney('flash-nvda');
    const before = {status: txt('sh-status'), step: $('sh-journey').children[0].querySelector('.d').textContent};
    await __settle(); await __settle();
    report({before, asked: window.__asked, status: txt('sh-status'), step: $('sh-journey').children[0].querySelector('.d').textContent, warns: txt('sh-warns')});
    """

    def sheet(self, plan):
        return run(self, self.SHEET % plan)

    def test_before_the_server_answers_it_promises_no_time_in_all(self):
        r = self.sheet("null")
        self.assertNotIn("in all", r["before"]["status"])
        self.assertIn("what this box lacks of its checkpoint downloads first", r["before"]["status"])
        self.assertIn("downloads what this box lacks of it", r["before"]["step"])
        self.assertEqual(r["asked"], "/api/load-plan?target=flash-nvda")
        self.assertEqual((r["status"], r["step"]), (r["before"]["status"], r["before"]["step"]))      # no answer: these words stay

    def test_a_checkpoint_not_here_is_said_with_its_size_and_the_room(self):
        r = self.sheet("{target: 'flash-nvda', state: 'absent', mount: '/mnt/ssd', free: 200e9}")
        self.assertRegex(r["status"], r"^\d+ steps: about 133 GB to download first, then it answers in about .+\. Free now: 200\.0 GB on /mnt/ssd")
        self.assertIn("Downloads the checkpoint (about 133 GB)", r["step"])
        self.assertNotIn("Free some room", r["warns"])

    def test_one_begun_says_the_rest(self):
        r = self.sheet("{target: 'flash-nvda', state: 'incomplete', mount: '/mnt/ssd', free: 200e9}")
        self.assertIn("the rest of about 133 GB to download first", r["status"])
        self.assertIn("Downloads the rest of the checkpoint", r["step"])

    def test_one_here_is_said_here_and_timed(self):
        r = self.sheet("{target: 'flash-nvda', state: 'complete', mount: '/mnt/ssd', free: 2e9}")
        self.assertRegex(r["status"], r"^\d+ steps, about .+ in all$")
        self.assertIn("already on this box", r["step"])
        self.assertNotIn("Free some room", r["warns"])

    def test_a_disk_too_full_is_said_before_the_first_click(self):
        # the scripts refuse it, once the Load has begun: nothing said it before (visual audit, 2026-11-30)
        r = self.sheet("{target: 'flash-nvda', state: 'absent', mount: '/mnt/ssd', free: 2e9}")
        self.assertIn("Its checkpoint takes about 133 GB, and /mnt/ssd has 2.0 GB free", r["warns"])

    def test_every_version_names_what_its_first_switch_downloads(self):
        r = run(self, "report(Object.fromEntries(Object.values(LANE_TARGETS).flat().map(t => [t, targetGB(t)])));")
        self.assertEqual([t for t, gb in r.items() if not gb], [], "no size in the note")
        # the sizes the installers ask room for, where they name one in GB (the Flash-Next FP4-Local's is rounded up)
        for script, var, target in (("install-kolibri.sh", "KOLIBRI_FP8_GB", "kolibri"), ("install-kolibri.sh", "KOLIBRI_NVFP4_GB", "kolibri-nvfp4"),
                                    ("install-nemotron.sh", "NEMOTRON_BOLT_GB", "nemotron"), ("install-nemotron-super.sh", "NEMOTRON_SUPER_GB", "nemotron-super"),
                                    ("install-ornith-122b.sh", "ORNITH_122B_GB", "ornith-122b"), ("install-flash-unsloth.sh", "FLASH_UNSLOTH_GB", "flash-unsloth"),
                                    ("install-flash-unsloth.sh", "FLASH_UNSLOTH_IQ3_GB", "flash-unsloth-iq3"), ("install-transcribe.sh", "TRANSCRIBE_GB", "transcribe"),
                                    ("install-lfm25.sh", "LFM25_GB", "lfm25"), ("install-lfm3.sh", "LFM3_GB", "lfm3"), ("install-inkling.sh", "INKLING_GB", "inkling"),
                                    ("install-ocr.sh", "OCR_GB", "ocr")):
            m = re.search(rf'^{var}="(\d+)"', (REPO / script).read_text(), re.M)
            self.assertEqual(r[target], int(m.group(1)), target)


class DecideLoadsTheVersionItsLaneIsSetTo(unittest.TestCase):
    """The note's button loaded Qwen3.8 Flash-Next's default version on every box: one whose flash lane is on another version
    had its boot pointed elsewhere and 136 GB downloaded, under a button that named neither."""

    BODY = r"""
    const U = JSON.parse(JSON.stringify(UNITS)); %s
    __fetch = async url => url === '/api/systemone' ? __response(200, {available: false, reason: 'no text lane is serving'}) : new Promise(() => {});
    feed({config: CONFIG, units: U, lifecycle: life(%s)});
    showView('decide'); await __settle();
    report($('s1-note').querySelector('button').textContent);
    """

    def test_the_flash_lanes_own_version(self):
        r = run(self, self.BODY % ("", "{'qwen38-flash.service': eng('stopped', {target: 'flash-uncensored'}), 'qwen38-sglang.service': eng('stopped')}"))
        self.assertEqual(r, "Load Qwen3.8 Flash-Next abliterated NVFP4 · dealignai")

    def test_the_27b_on_a_box_without_the_flash_lane(self):
        r = run(self, self.BODY % ("U.units['qwen38-flash.service'] = {active: 'inactive', enabled: ''};", "{'qwen38-sglang.service': eng('stopped', {target: 'fp8'})}"))
        self.assertEqual(r, "Load Qwen3.8 27B FP8 · Qwen")


class LogsWithNothingServing(unittest.TestCase):
    """With nothing serving, Logs opened on the 27B's container, which is gone with its lane: docker's own error in red, on
    the first screen of whoever wanted to know why their lane was down."""

    BODY = r"""
    const U = JSON.parse(JSON.stringify(UNITS)); U.units['qwen38-sglang.service'] = {active: 'inactive', enabled: 'disabled'};
    const asked = [];
    __fetch = async url => { asked.push(String(url)); return String(url) === '/api/logs/qwen38-sglang' ? __response(200, {lines: ['Error response from daemon: No such container: qwen38-sglang']}) : __response(200, {lines: ['a line', 'error: another']}); };
    const L = life({'qwen38-sglang.service': eng('stopped'), 'qwen38-inkling.service': eng('stopped'), 'qwen38-flash.service': eng('stopped')},
                   {events: [{ts: 1, kind: 'state', msg: 'qwen38-flash ready \u2192 stopping'}, {ts: 2, kind: 'state', msg: 'qwen38-inkling stopping \u2192 stopped'}, {ts: 3, kind: 'job', msg: 'stop qwen38-flash: done'}]});
    """

    def test_it_opens_on_the_journal_of_the_lane_that_stopped_last(self):
        r = run(self, self.BODY + r"""
        feed({config: CONFIG, units: U, lifecycle: L});
        showView('logs'); await __settle();
        report({src: $('log-src').value, asked, view: txt('log-view')});
        """)
        self.assertEqual((r["src"], r["asked"]), ("qwen38-inkling.service", ["/api/logs/qwen38-inkling.service"]))
        self.assertIn("a line", r["view"])

    def test_a_container_gone_with_its_lane_is_said_in_words_and_not_in_red(self):
        r = run(self, self.BODY + r"""
        feed({config: CONFIG, units: U, lifecycle: L});
        showView('logs'); await __settle();
        $('log-src').value = 'qwen38-sglang'; await tailLog(); await __settle();
        const gone = {text: txt('log-view'), red: $('log-view').querySelectorAll('.l-err').length};
        $('log-src').value = 'qwen38-sglang.service'; await tailLog(); await __settle();
        report({gone, red: $('log-view').querySelectorAll('.l-err').length});
        """)
        self.assertEqual(r["gone"]["red"], 0)
        self.assertNotIn("Error response", r["gone"]["text"])
        self.assertIn("Qwen3.8 27B is not running, and its container went with it. Its last lines are in its journal", r["gone"]["text"])
        self.assertEqual(r["red"], 1)      # an error of the journal's own stays red

    def test_opened_before_the_first_state_it_picks_its_source_again(self):
        r = run(self, self.BODY + r"""
        showView('logs'); await __settle();
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-flash.service': eng('ready', {target: 'flash'}), 'qwen38-sglang.service': eng('stopped')})});
        await __settle();
        const at = $('log-src').value;
        feed({lifecycle: L}); await __settle();
        report({at, later: $('log-src').value, n: asked.length});
        """)
        self.assertEqual((r["at"], r["later"], r["n"]), ("qwen38-flash", "qwen38-flash", 2))


class TheLaneTheBoxStarts(unittest.TestCase):
    """Which lane starts with the box was a step of a Load, which stops the lane that serves, and no lane at all could not
    be chosen: the capsule said "no lane starts at boot; load one from Lanes" and the card "manual start", with no verb."""

    BODY = r"""
    feed({config: CONFIG, units: UNITS, lanes_ready: {flash: %s}, lanes_startable: {flash: %s},
          lifecycle: life({'qwen38-sglang.service': eng('ready', {target: 'stock'}), 'qwen38-flash.service': eng('stopped', {target: 'flash-nvda'})})});
    const F1 = LCARDS.get('qwen38-flash.service').atBoot, S1 = LCARDS.get('qwen38-sglang.service').atBoot;
    """

    def test_another_lane_is_made_the_boot_lane_by_the_switch_alone(self):
        r = run(self, self.BODY % ("true", "true") + r"""
        const label = F1.textContent; F1.click();
        report({label, cmd: txt('sh-cmd'), title: txt('sh-title'), steps: !$('sh-journey').hidden, warns: txt('sh-warns'), boot: txt('sh-lede')});
        """)
        self.assertEqual((r["label"], r["cmd"], r["steps"]), ("Start at boot", "bash switch-model.sh flash-nvda", False))
        self.assertIn("goes on serving until the next boot", r["warns"])
        self.assertIn("It never restarts anything", r["boot"])

    def test_the_boot_lane_can_be_no_lane(self):
        r = run(self, self.BODY % ("true", "true") + r"""
        const label = S1.textContent; S1.click();
        report({label, cmd: txt('sh-cmd'), title: txt('sh-title'), lede: txt('sh-lede'), verb: $('sh-go').textContent});
        """)
        self.assertEqual((r["label"], r["cmd"]), ("Do not start at boot", "sudo -n /usr/bin/systemctl disable qwen38-sglang.service"))
        self.assertEqual(r["title"], "No longer start Qwen3.8 27B with the box")
        self.assertIn("no lane serves until one is loaded", r["lede"])

    def test_a_lane_not_prepared_offers_its_load_and_not_this(self):
        for ready, startable in (("false", "true"), ("true", "false")):
            r = run(self, self.BODY % (ready, startable) + "report({f: F1.hidden, s: S1.hidden});")
            self.assertEqual(r, {"f": True, "s": False}, (ready, startable))

    def test_the_servers_command_is_one_its_sudoers_already_allow_for_every_lane(self):
        lines = (pagejs.DASH / "sudoers-cockpit.template").read_text().splitlines()
        units = re.search(r"^ENGINE_UNITS = \((.*?)\)", (pagejs.DASH / "lifecycle.py").read_text(), re.M | re.S).group(1)
        for unit in re.findall(r'"([^"]+)"', units):
            self.assertIn(f"__USER__ ALL=(root) NOPASSWD: /usr/bin/systemctl disable {unit}", lines)


class TheVideoView(unittest.TestCase):
    """The Video view offered a value its engine refuses, stretched a portrait photo without a word, and named sizes,
    lengths and a measure that were not the lane's."""

    # a picture with a size, a canvas that records what is drawn on it
    PICTURE = r"""
    const drawn = [];
    const make = document.createElement.bind(document);
    document.createElement = t => t !== 'canvas' ? make(t) : {width: 0, height: 0, getContext: () => ({drawImage: (...a) => drawn.push(a.slice(1))}),
                                                              toDataURL(){ return `data:image/png;base64,${this.width}x${this.height}`; }};
    window.Image = class { set src(v){ [this.width, this.height] = v.split(',')[1].split('x').map(Number); queueMicrotask(() => this.onload()); } };
    window.FileReader = class { readAsDataURL(f){ this.result = 'data:image/png;base64,' + f.size_; queueMicrotask(() => this.onload()); } };
    """

    def test_one_step_is_refused_here_and_on_the_server(self):
        # 1 point of schedule, 0 steps: the engine fails ("sigma schedules must be equal-length lists")
        r = run(self, r"""
        $('vid-prompt').value = 'x'; $('vid-steps').value = '1'; const one = vidProblem(); $('vid-steps').value = '2';
        report({one, two: vidProblem()});
        """)
        self.assertEqual((r["one"], r["two"]), ("Steps run from 2 to 100.", ""))
        self.assertIn('id="vid-steps" min="2"', HTML)
        self.assertIn("<span>2, a quick look</span>", HTML)
        self.assertIn("not 2 <= steps <= 100", (pagejs.DASH / "cockpit.py").read_text())

    def test_a_portrait_picture_is_cropped_to_the_videos_shape_and_said(self):
        r = run(self, self.PICTURE + r"""
        vidReadFile('first', {name: 'phone.jpg', size_: '720x1280'}); await __settle();
        const at480 = {drawn: drawn.slice(-1)[0], url: VS.frames.first.dataUrl, said: txt('vid-first-cut')};
        vidReadFile('last', {name: 'wide.png', size_: '1800x1000'}); await __settle();
        const wide = {drawn: drawn.slice(-1)[0], said: txt('vid-last-cut')};
        document.querySelector('#vid-size [data-size="1280x720"]').click();
        report({at480, wide, at720: VS.frames.first.dataUrl, gone: (VS.frames.first = null, vidDrawFrames(), txt('vid-first-cut'))});
        """)
        # 720 x 1280 in 864 x 480 (1.8): the middle 720 x 400 of it, whole width, nothing stretched
        self.assertEqual(r["at480"]["drawn"], [0, 440, 720, 400, 0, 0, 720, 400])
        self.assertEqual(r["at480"]["url"], "data:image/png;base64,720x400")
        self.assertIn("69 % of it is left out", r["at480"]["said"])
        self.assertEqual(r["wide"]["drawn"], [0, 0, 1800, 1000, 0, 0, 1280, 711])      # its own shape: whole, capped at 1280
        self.assertEqual(r["wide"]["said"], "")
        self.assertEqual(r["at720"], "data:image/png;base64,720x396")                  # cropped again for the other size
        self.assertEqual(r["gone"], "")
        self.assertIn("cropped to the video's, around its middle", HTML)

    def test_the_sizes_and_the_measures_are_the_lanes(self):
        self.assertIn("720p<small>1280 × 704</small>", HTML)            # what it renders (ffprobe of a real one)
        self.assertNotIn("being measured", HTML)
        self.assertIn("4 s makes 4.5", HTML)                            # 107 frames at 24 a second
        self.assertIn("2,830 s", (REPO / "docs" / "video-lane.md").read_text())
        self.assertNotIn("not yet timed", (REPO / "docs" / "video-lane.md").read_text())

    def test_reset_resets_the_mode_and_the_prompt_too(self):
        r = run(self, r"""
        document.querySelector('#vid-examples button').click();
        document.querySelector('#vid-mode [data-mode=fl2v]').click();
        $('vid-reset').click();
        report({mode: VS.mode, prompt: $('vid-prompt').value, pressed: document.querySelectorAll('#vid-examples button[aria-pressed="true"]').length, toast: toastText()});
        """)
        self.assertEqual((r["mode"], r["prompt"], r["pressed"]), ("t2v", "", 0))
        self.assertIn("from a prompt", r["toast"])

    def test_the_session_says_where_its_videos_stay(self):
        r = run(self, r"""
        __fetch = async url => url === '/api/video' ? __response(200, {port: 30022, installed: true, outputs: '/home/me/.local/share/qwen38-video/outputs'}) : new Promise(() => {});
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-video.service': eng('ready', {target: 'video'})})});
        await vidLane(); await __settle(); report(txt('vid-history-where'));
        """)
        self.assertIn("The files stay on the box, in /home/me/.local/share/qwen38-video/outputs", r)
        self.assertNotIn('<h2>This session</h2></header>\n            <div class="gallery" id="vid-history"></div>\n          </section>', HTML)


class TheImageView(unittest.TestCase):
    """Two settings that changed nothing of any picture, a result too big to edit, an estimate that forgot the CFG's second
    pass, and limits of the cockpit's given as the model's."""

    def test_the_two_settings_with_no_effect_are_gone(self):
        # background: read by the engine only when no output_format is given, and the page always gives one; flow_shift:
        # read by nothing for Qwen-Image 2.1, whose shift comes from the size
        for gone in ("img-bg", "img-shift", "Flow shift", ">Background<"):
            self.assertNotIn(gone, HTML)
        r = run(self, r"""
        imgLoadExample('Transparent cutout');
        const p = imgPayload(); IS.mode = 'edit';
        report({p: Object.keys(p), prompt: p.prompt, edit: Object.keys(imgPayload()), curl: (imgCurl(), txt('img-curl'))});
        """)
        for said in (r["p"], r["edit"], r["curl"]):
            self.assertNotIn("background", said if isinstance(said, list) else re.findall(r'"?background"?[=:]', said))
            self.assertNotIn("flow_shift", said)
        self.assertIn("The image has an alpha channel and the background is transparent", r["prompt"])    # the prompt does the work
        # what the view leaves in place: every other control of "More controls"
        for kept in ("img-seed", "img-fmt", "img-dev", "img-cfg", "img-neg"):
            self.assertIn(f'id="{kept}"', HTML)

    def test_a_result_to_edit_is_reduced_as_a_picked_file_is(self):
        # a stored PNG of 4096 x 4096 is 67 MB in base64, over the 40 MiB the cockpit reads: "Refused (413): body too large"
        r = run(self, TheVideoView.PICTURE + r"""
        window.Image = class { set src(v){ window.__src = v; [this.width, this.height] = [4096, 2048]; queueMicrotask(() => this.onload()); } };
        imgShow({data: [{b64_json: 'QUJD'}]}, 'webp');
        [...$('img-meta').querySelectorAll('button')].find(b => b.textContent === 'Edit this one').click();
        await __settle();
        report({refs: IS.refs, mode: IS.mode, src: window.__src, toast: toastText()});
        """)
        self.assertEqual(r["refs"], [{"name": "previous-output.png", "dataUrl": "data:image/png;base64,1280x640", "w": 1280, "h": 640}])
        self.assertEqual((r["mode"], r["src"]), ("edit", "data:image/webp;base64,QUJD"))      # read as what it is
        self.assertIn("Added as Picture 1", r["toast"])
        self.assertIn("is reduced to 1280 on its long side", HTML)                            # and the view says so
        self.assertIn(">webp (with loss)<", HTML)

    def test_the_estimate_counts_the_second_pass_of_a_cfg(self):
        r = run(self, r"""
        const at = (cfg, neg) => { $('img-cfg').value = cfg; $('img-neg').value = neg; return imgEstimate(); };
        report({off: at('', ''), alone: at('4', ''), on: at('4', 'blur')});
        """)
        self.assertEqual(r["off"], r["alone"])
        self.assertGreater(r["on"] / r["off"], 1.9)      # 88.9 s against 45.4, docs/image-lane.md

    def test_the_limits_are_said_as_whose_they_are(self):
        body = r"""
        feed({config: CONFIG, units: UNITS, lifecycle: life({%s: eng('ready', {target: %s})})});
        imgSync(); $('img-size').value = 'custom'; $('img-w').value = '1000'; $('img-h').value = '1000';
        IS.refs = Array.from({length: 10}, () => ({name: 'x', dataUrl: 'data:,', w: 1, h: 1}));
        imgAddFiles([{name: 'a.png'}]);
        report({problem: imgProblem(), toast: toastText()});
        """
        h3 = run(self, body % ("'qwen38-image-h3.service'", "'image-h3'"))
        qwen = run(self, body % ("'qwen38-image.service'", "'image'"))
        self.assertIn("which is what this cockpit sends", h3["problem"])          # H3's engine takes 1000 x 1000
        self.assertIn("the most this cockpit sends", h3["toast"])                 # and more than ten references
        self.assertIn("the engine refuses it", qwen["problem"])
        self.assertIn("the model’s maximum", qwen["toast"])

    def test_reset_releases_the_example(self):
        r = run(self, r"""
        imgLoadExample('Transparent cutout'); $('img-reset').click();
        report(document.querySelectorAll('#img-examples button[aria-pressed="true"]').length);
        """)
        self.assertEqual(r, 0)


class SettingsSaysItsLauncher(unittest.TestCase):
    """"Launcher: oc, output cap ?" and "the launcher lifts the output cap" on every box of OpenCode 2, the default since
    v1.56.0, whose launcher lifts none and says so."""

    def test_each_launcher_by_what_it_does(self):
        body = r"""
        feed({config: CONFIG, units: UNITS, opencode: {enabled: true, real: {present: true, default: 'qwen38/qwen3.8-27b', limits: {}}, launcher: %s, follows: true, why: '', fit: null}});
        report([txt('oc-launcher'), txt('oc-note')]);
        """
        two = run(self, body % "{present: true, ours: true, cap: null, major: 2}")
        self.assertEqual(two[0], "oc, OpenCode 2: an answer goes up to the model’s own output limit")
        self.assertIn("starts OpenCode 2 and approves every tool call no rule denies", two[1])
        one = run(self, body % "{present: true, ours: true, cap: 200000, major: 1}")
        self.assertEqual(one[0], "oc, output cap 200,000")
        self.assertIn("lifts the output cap", one[1])

    def test_the_cockpit_reads_which_one_it_is_off_the_installers_own_words(self):
        src = (pagejs.DASH / "cockpit.py").read_text()
        self.assertIn('2 if "starts OpenCode 2" in txt else 1', src)
        self.assertIn("# This one starts OpenCode 2", (REPO / "install.sh").read_text())


class TheSheetShowsACommandWhenThereIsOne(unittest.TestCase):
    """"Every action shows the exact command it will run": a job of the cockpit's own runs none, and the sheet showed
    "cockpit diag_bundle", which is not a command."""

    def test_the_fits_command_and_the_jobs_with_none(self):
        r = run(self, r"""
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
        const out = {};
        for (const a of ['fit_opencode', 'diag_bundle', 'smoke', 'flush_cache', 'abort_all', 'delete_strays']){
          askAction(a, {}, []); out[a] = [txt('sh-cmd-lbl'), txt('sh-cmd'), $('sh-cmd').hidden]; closeSheet(); }
        askAction('unit', {verb: 'stop', unit: U27}, []);
        report({out, unit: [txt('sh-cmd-lbl'), txt('sh-cmd'), $('sh-cmd').hidden], smoke: EXPLAIN.smoke()});
        """)
        self.assertEqual(r["out"].pop("fit_opencode"), ["The exact command", "python3 oc-fit-limits.py --restart-agent", False])
        for name, said in r["out"].items():
            self.assertEqual(said, ["A job of this cockpit, which runs no command of its own", "", True], name)
        self.assertEqual(r["unit"], ["The exact command", "sudo -n /usr/bin/systemctl stop qwen38-sglang.service", False])
        self.assertIn("up to 2,048 tokens", r["smoke"])          # what job_smoke asks (cockpit.py)
        self.assertIn("up to 2048 tokens", (pagejs.DASH / "cockpit.py").read_text())


class TheCapTheClockDoesNotFollow(unittest.TestCase):
    """A cap whose call was taken and has no effect read "set at 10:00" for good, over the clock read beside it."""

    BODY = r"""
    const now = Date.now() / 1000;
    const clock = o => ({gpu: {power_w: 40, temp_c: 60, procs: [], clock: Object.assign({nvidia_smi: true, mhz: 2990, kept: '2400', set: '2400', at: now - 300, origin: 'ui', tried: '2400', error: null}, o)}});
    feed(Object.assign({config: CONFIG, units: UNITS}, clock(%s))); report(txt('gc-state'));
    """

    def test_it_says_the_clock_that_stays_above_it(self):
        self.assertIn("but the clock read, 2,990 MHz, stays above it", run(self, self.BODY % "{}"))
        for ok in ("{mhz: 2392}", "{mhz: 2460}", "{mhz: 208}", "{at: now - 60}", "{mhz: null}", "{set: 'none', kept: 'none'}"):
            self.assertNotIn("stays above it", run(self, self.BODY % ok), ok)


class SmallWordsThatWereNotTrue(unittest.TestCase):
    def test_the_zombie_banner_names_verbs_the_lanes_view_has(self):
        r = run(self, r"""
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready', {zombie: true})})});
        report({banner: txt('banners'), verbs: [...document.querySelectorAll('#lanes-list button')].map(b => b.textContent).filter(t => /Restart/.test(t))});
        """)
        self.assertIn("Stop it and start it again from Lanes", r["banner"])
        self.assertNotIn("Restart it from Lanes", r["banner"])

    def test_a_copied_test_call_leaves_room_to_reason(self):
        now = (pagejs.STATIC / "js" / "now.js").read_text()
        self.assertIn('"max_tokens":2048', now)      # 8 were spent on the reasoning: an empty answer

    def test_decides_copied_call_goes_where_the_proxy_is(self):
        api = r"""
        feed({config: CONFIG, units: UNITS, api: {known: true, port: 31001, bind: '0.0.0.0', tls: %s, client_keys: %s, key_file: '/home/me/.config/qwen38/api-key', addresses: []}});
        report(txt('s1-curl'));
        """
        plain = run(self, api % ("false", "false"))
        self.assertIn('"$(cat /home/me/.config/qwen38/api-key)" | curl -s http://127.0.0.1:31001/v1/systemone', plain)
        tls = run(self, api % ("true", "true"))
        self.assertIn('"$YOUR_CLIENT_KEY" | curl -s https://127.0.0.1:31001/v1/systemone', tls)
        self.assertNotIn("api-key", tls)

    def test_a_copied_call_says_its_files_are_not_on_the_box(self):
        r = run(self, r"""
        const before = (trCurl(), txt('tcr-curl'));
        trAcceptAudio('recording-1.wav', 10, 'audio/wav', 'data:audio/wav;base64,AAAA', 1, true);
        IS.mode = 'edit'; IS.refs = [{name: 'previous-output.png', dataUrl: 'data:,', w: 1, h: 1}]; imgCurl();
        report({before, rec: txt('tcr-curl'), img: txt('img-curl')});
        """)
        self.assertNotIn("copy it to the box first", r["before"])
        self.assertIn("copy it to the box first", r["rec"])
        self.assertIn("save them on the box first", r["img"])

    def test_the_transcription_texts_agree_and_its_reset_resets_the_language(self):
        r = run(self, r"""
        $('tcr-lang').value = 'fr'; $('tcr-reset').click();
        TRS.audio = {name: 'a.wav', size: 80 * 1048576, type: 'audio/wav', dataUrl: 'x'}; 
        report({lang: $('tcr-lang').value, problem: trProblem()});
        """)
        self.assertEqual(r["lang"], "")
        self.assertIn("80.0 MiB and the cap is 64 MiB", r["problem"])
        self.assertIn("/ 2 ** 20:.0f} MiB", (pagejs.DASH / "cockpit.py").read_text())     # the server's, the same 64 MiB
        self.assertIn("2.7 of image", (pagejs.STATIC / "js" / "transcribe.js").read_text())

    def test_the_lanes_view_says_what_a_stopped_transcription_loses_and_no_container_is_none(self):
        r = run(self, r"""
        feed({config: CONFIG, units: UNITS, containers: {containers: {}}, lifecycle: life({'qwen38-transcribe.service': eng('ready', {target: 'transcribe'}), 'qwen38-sglang.service': eng('stopped')})});
        LCARDS.get('qwen38-transcribe.service').stop.click(); const stop = txt('sh-warns'); closeSheet();
        const step = laneJourneySteps('stock').find(s => s.params.verb === 'stop').desc;
        feed({containers: {containers: {}}, lifecycle: life({'qwen38-sglang.service': eng('stopped')})}); feed({containers: {containers: {}}});
        report({stop, step, none: txt('px-cont')});
        """)
        self.assertEqual((r["stop"], r["step"]), ("A transcription being made right now is lost.", "A transcription in flight is lost."))
        self.assertEqual(r["none"], "none")

    def test_the_pool_guard_says_the_mamba_slots_on_the_flash_lane_alone(self):
        body = r"""
        feed({config: CONFIG, units: UNITS, decode: {usage: {tokens: 0.2, mamba: 0.31}, lane: 'x'}, lifecycle: life({%s: eng('ready')}, {pool_guard: {enabled: true, threshold: 0.6, mamba_threshold: 0.5, fails: 0, flushes: 0}})});
        feed({lifecycle: life({%s: eng('ready')}, {pool_guard: {enabled: true, threshold: 0.6, mamba_threshold: 0.5, fails: 0, flushes: 0}})});
        report(txt('mm-guard'));
        """
        flash = run(self, body % (("'qwen38-flash.service'",) * 2))
        self.assertEqual(flash, "armed at 60 % held, or 50 % of the Mamba state slots (31 % now), never fired")
        self.assertEqual(run(self, body % (("'qwen38-sglang.service'",) * 2)), "armed at 60 % held, never fired")

    def test_the_cockpits_own_journal_is_a_source_and_the_docs_are_the_pages(self):
        self.assertIn('<option value="qwen38-dashboard.service" id="log-opt-cockpit">', HTML)
        r = run(self, "feed({config: CONFIG, units: UNITS}); report(document.getElementById('log-opt-cockpit').disabled);")
        self.assertFalse(r)
        self.assertIn("the last 40 events", (REPO / "README.md").read_text())
        self.assertIn("renderEvents($('log-events'), 40)", (pagejs.STATIC / "js" / "ops.js").read_text())
        for doc in ("image-h3-lane.md", "transcribe-lane.md", "cockpit.md", "video-lane.md"):
            self.assertNotIn("TODO(", (REPO / "docs" / doc).read_text(), doc)
        cockpit = (REPO / "docs" / "cockpit.md").read_text()
        self.assertNotIn("which is not a lane yet", cockpit)
        self.assertNotIn("- **the measured comparison against the hosted Jev**", cockpit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
