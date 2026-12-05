#!/usr/bin/env python3
"""The OCR view (ocr.js), run in node on the page's own markup (pagejs.py, fakedom.js): a document dropped is read page by page
from the lane's stream, what a model wrote is shown as text and the few tags a page needs, never as HTML of its own, a table goes
to a CSV a spreadsheet cannot run, and the pages people type are the lane's, counted from 0."""
import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pagejs  # noqa: E402

HELPERS = r"""
const wrap = o => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, {data: v, ts: Date.now() / 1000}]));
const feed = o => apply(wrap(o));
const CONFIG = {version: '1.1.2', dry_run: false, usable_frac: 0.92, periods: {}};
const eng = (state, extra) => Object.assign({state, target: 'ocr', elapsed: 60}, extra || {});
const serving = () => feed({config: CONFIG, units: {units: {'qwen38-sglang.service': {active: 'active', enabled: 'enabled'},
                                                            'qwen38-ocr.service': {active: 'active', enabled: 'disabled'},
                                                            'qwen38-keepalive.service': {active: 'active', enabled: 'enabled'}}},
                            lifecycle: {engines: {'qwen38-sglang.service': {state: 'ready', target: 'stock', elapsed: 600},
                                                  'qwen38-ocr.service': eng('ready')}, events: [], blocked: {}}});
// ASCII is enough for these answers: the decoder the page streams with
globalThis.TextDecoder = class { decode(v){ return v ? String.fromCharCode(...v) : ''; } };
const bytes = s => Array.from(s, c => c.charCodeAt(0));
// a stream of server-sent events, one chunk per piece (pieces may cut an event in two)
const stream = pieces => ({status: 200, ok: true, headers: {get: k => k.toLowerCase() === 'content-type' ? 'text/event-stream' : null},
  body: {getReader(){ let i = 0; return {read: async () => i < pieces.length ? {value: bytes(pieces[i++]), done: false} : {done: true}}; }}});
const ev = o => 'data: ' + JSON.stringify(o) + '\n\n';
FileReader = class { readAsDataURL(f){ this.result = 'data:application/octet-stream;base64,JVBERi0='; setTimeout(() => this.onload(), 0); } };
const nodes = (root, tag) => root.querySelectorAll(tag).length;
const txt = id => ($(id) ? $(id).textContent : null);
"""


def run(test, body, **kw):
    return pagejs.run(test, HELPERS + body, **kw)


class WhatAModelWroteIsText(unittest.TestCase):
    """A scanned page can carry any text, a model's answer too: none of it may become markup of the cockpit's origin."""

    def test_html_in_the_markdown_stays_text(self):
        r = run(self, r"""
        const box = el('div');
        box.append(...ocrMarkdown('Total <img src=x onerror="window.pwned=1"> due\n\n<script>window.pwned=2</script>\n\n' +
                                  '<a href="javascript:window.pwned=3">click</a> **bold**'));
        report({img: nodes(box, 'img'), script: nodes(box, 'script'), a: nodes(box, 'a'), b: nodes(box, 'b'), text: box.textContent,
                pwned: window.pwned || 0});
        """)
        self.assertEqual((r["img"], r["script"], r["a"], r["pwned"]), (0, 0, 0, 0), r)
        self.assertEqual(r["b"], 1)
        self.assertIn('<img src=x onerror="window.pwned=1">', r["text"])
        self.assertIn("<script>window.pwned=2</script>", r["text"])

    def test_an_html_table_keeps_its_cells_text_and_spans_alone(self):
        r = run(self, r"""
        const box = el('div');
        box.append(...ocrMarkdown('<table><tr><th colspan="2" onclick="x()">Q&amp;A</th></tr>' +
                                  '<tr><td rowspan=2><img src=x onerror="window.pwned=1">Lot&nbsp;1</td><td>12&#8364;</td></tr>' +
                                  '<tr><td style="color:red">7 &lt; 9</td></tr></table>'));
        const cells = [...box.querySelectorAll('td, th')].map(c => [c.localName, c.textContent, c.getAttribute('rowspan'),
                                                                   c.getAttribute('colspan'), c.attributes.map(a => a.name).sort().join(',')]);
        report({cells, img: nodes(box, 'img'), pwned: window.pwned || 0});
        """)
        self.assertEqual((r["img"], r["pwned"]), (0, 0))
        self.assertEqual(r["cells"], [["th", "Q&A", None, "2", "colspan"], ["td", "Lot 1", "2", None, "rowspan"],
                                      ["td", "12€", None, None, ""], ["td", "7 < 9", None, None, ""]])

    def test_a_span_past_fifty_is_dropped(self):
        r = run(self, r"""
        const t = ocrHtmlTable('<table><tr><td colspan="100000">a</td></tr></table>');
        report(t.querySelector('td').getAttribute('colspan'));
        """)
        self.assertIsNone(r)


class ATableAsCsv(unittest.TestCase):
    def test_spans_repeat_in_each_place_they_cover_and_formulas_stay_text(self):
        r = run(self, r"""
        const t = ocrHtmlTable('<table><tr><th colspan=2>Lot</th><th>Prix</th></tr><tr><td rowspan=2>A</td><td>=HYPERLINK("http://x")</td>' +
                               '<td>-12.5</td></tr><tr><td>@SUM(1)</td><td>-2+3+cmd|x</td></tr><tr><td>"q"</td><td>+33</td><td></td></tr></table>');
        report(ocrCsv(t));
        """)
        self.assertEqual(r, '"Lot","Lot","Prix"\r\n"A","\'=HYPERLINK(""http://x"")","-12.5"\r\n"A","\'@SUM(1)","\'-2+3+cmd|x"\r\n'
                            '"""q""","+33",""\r\n')

    def test_a_markdown_table_renders_its_head_and_rows(self):
        r = run(self, r"""
        const box = el('div');
        box.append(...ocrMarkdown('| A | B \\| C |\n|---|---|\n| 1 | **2** |\n\nafter'));
        report({th: [...box.querySelectorAll('th')].map(c => c.textContent), td: [...box.querySelectorAll('td')].map(c => c.textContent),
                p: [...box.querySelectorAll('p')].map(c => c.textContent)});
        """)
        self.assertEqual(r, {"th": ["A", "B | C"], "td": ["1", "2"], "p": ["after"]})


class ThePagesPeopleType(unittest.TestCase):
    def test_from_one_for_people_from_zero_for_the_lane(self):
        r = run(self, r"""
        const out = [];
        for (const s of ['', '1-3, 7', '2,2,3', '0', '3-1', 'a', '1-', '5 - 6']){ $('ocr-pages').value = s; out.push(ocrPages()); }
        report(out);
        """)
        self.assertEqual(r[0], {"ok": True, "pages": None})
        self.assertEqual(r[1], {"ok": True, "pages": [0, 1, 2, 6]})
        self.assertEqual(r[2], {"ok": True, "pages": [1, 2]})
        for bad in r[3:7]:
            self.assertFalse(bad["ok"], r)
        self.assertEqual(r[7], {"ok": True, "pages": [4, 5]})


class ADocumentReadPageByPage(unittest.TestCase):
    def test_its_pages_stream_in_and_its_blocks_are_placed_on_the_page(self):
        r = run(self, r"""
        const posted = [];
        __fetch = (url, init) => {
          if (url === '/api/csrf') return __response(200, {token: 't'});
          if (url === '/api/ocr' && init.method === 'POST'){
            posted.push(JSON.parse(init.body));
            const page = {index: 0, markdown: '# Facture\n\nTotal: 12', seconds: 1.5, dimensions: {width: 1000, height: 2000},
                          blocks: [{type: 'text', category: 'doc_title', content: 'Facture', top_left_x: 100, top_left_y: 200, bottom_right_x: 600, bottom_right_y: 300},
                                   {type: 'table', category: 'table', content: '<table><tr><td>a</td></tr></table>', top_left_x: 0, top_left_y: 1000, bottom_right_x: 1000, bottom_right_y: 1500}]};
            const all = ev({type: 'drawn', index: 0, of: 2, dimensions: page.dimensions, image: 'data:image/jpeg;base64,AA=='}) +
                        ev({type: 'page', page}) + ev({type: 'page', page: {index: 1, markdown: '', error: 'page 2 could not be drawn'}}) +
                        ev({type: 'done', model: 'ovisocr3'});
            return stream([all.slice(0, 37), all.slice(37, 400), all.slice(400)]);
          }
          if (url === '/api/ocr') return __response(200, {port: 30032, model: 'ovisocr3', modes: ['document', 'markdown', 'text', 'formula', 'fields']});
          return __response(404, {});
        };
        serving(); showView('ocr', false); await __advance(50);
        ocrAdd([{name: 'facture.pdf', size: 2048, type: 'application/pdf'}]);
        await __advance(50); await __advance(50);
        const d = OCR.docs[0];
        const boxes = [...document.querySelectorAll('#ocr-screen .ocr-box')].map(b => [b.className, b.style.left, b.style.top, b.style.width, b.style.height]);
        report({state: d.state, order: d.order, err: d.pages[1].error, posted: posted.map(p => [p.mode, p.name, p.document.slice(0, 29), p.csrf]),
                img: document.querySelector('#ocr-screen .ocr-fig img').src, boxes,
                h: document.querySelector('#ocr-read, #ocr-screen .ocr-read h3') ? document.querySelector('#ocr-screen .ocr-read h3').textContent : null,
                cells: [...document.querySelectorAll('#ocr-screen .ocr-read td')].map(c => c.textContent),
                page: txt('ocr-pageno'), list: document.querySelector('#ocr-docs .ocr-doc-open .muted').textContent, running: OCR.running});
        """)
        self.assertEqual(r["state"], "done", r)
        self.assertEqual(r["order"], [0, 1])
        self.assertEqual(r["err"], "page 2 could not be drawn")
        self.assertEqual(r["posted"], [["document", "facture.pdf", "data:application/pdf;base64,J", "t"]])
        self.assertEqual(r["img"], "data:image/jpeg;base64,AA==")
        self.assertEqual(r["boxes"], [["ocr-box text", "10%", "10%", "50%", "5%"], ["ocr-box table", "0%", "50%", "100%", "25%"]])
        self.assertEqual(r["h"], "Facture")
        self.assertEqual(r["cells"], ["a"])
        self.assertEqual(r["page"], "Page 1 of 2")
        self.assertTrue(r["list"].startswith("0.00 MB · 1 page"), r["list"])
        self.assertIsNone(r["running"])

    def test_a_document_removed_while_it_is_read_ends_its_request(self):
        r = run(self, r"""
        let signal = null;
        __fetch = (url, init) => {
          if (url === '/api/csrf') return __response(200, {token: 't'});
          if (url === '/api/ocr' && init.method === 'POST'){ signal = init.signal; return new Promise(() => {}); }
          return __response(200, {port: 30032, model: 'ovisocr3', modes: ['document']});
        };
        serving(); showView('ocr', false); await __advance(50);
        ocrAdd([{name: 'a.png', size: 10, type: 'image/png'}, {name: 'b.tif', size: 10, type: ''}]);
        await __advance(50);
        const before = [OCR.docs.map(d => d.state), !!signal && signal.aborted];
        ocrRemove(OCR.docs[0].id);
        await __advance(50);
        report({before, after: !!signal && signal.aborted, left: OCR.docs.map(d => [d.name, d.mime])});
        """)
        self.assertEqual(r["before"], [["reading", "waiting"], False])
        self.assertTrue(r["after"], "the request of a document removed went on")
        self.assertEqual(r["left"][0], ["b.tif", "image/tiff"])

    def test_a_file_of_another_kind_is_refused_and_says_what_to_do(self):
        r = run(self, r"""
        serving(); ocrAdd([{name: 'IMG_1.HEIC', size: 10, type: 'image/heic'}, {name: 'notes.docx', size: 10, type: ''}]);
        report({docs: OCR.docs.length, toasts: txt('toasts')});
        """)
        self.assertEqual(r["docs"], 0)
        self.assertIn("HEIC photo: save it as JPEG first", r["toasts"])

    def test_without_the_lane_nothing_is_sent_and_the_view_says_why(self):
        r = run(self, r"""
        const asked = [];
        __fetch = (url, init) => { asked.push(url); return __response(200, {port: 30032, modes: []}); };
        feed({config: CONFIG, units: {units: {'qwen38-sglang.service': {active: 'active', enabled: 'enabled'}}},
              lifecycle: {engines: {'qwen38-sglang.service': {state: 'ready', target: 'stock', elapsed: 600}}, events: [], blocked: {}}});
        showView('ocr', false); await __advance(50);
        ocrAdd([{name: 'a.pdf', size: 10, type: 'application/pdf'}]);
        await __advance(50);
        report({asked: asked.filter(u => u !== '/api/ocr' || false), state: OCR.docs[0].state, why: txt('ocr-why'), whyShown: !$('ocr-why').hidden,
                lane: txt('ocr-lane')});
        """)
        self.assertNotIn("/api/csrf", r["asked"])
        self.assertEqual(r["state"], "waiting")
        self.assertTrue(r["whyShown"])
        self.assertEqual(r["why"], "The OvisOCR3 lane is not installed on this box.")
        self.assertIn("The OvisOCR3 lane is not installed.", r["lane"])



class WhatAReadingEndsOn(unittest.TestCase):
    """The ends of a document's stream: whole, cut before its end, refused; and a document that waited for a page range fixed."""

    LANE = r"""
    const answer = [];
    __fetch = (url, init) => {
      if (url === '/api/csrf') return __response(200, {token: 't'});
      if (url === '/api/ocr' && init.method === 'POST'){ answer.push(JSON.parse(init.body)); return stream(PIECES); }
      return __response(200, {port: 30032, model: 'ovisocr3', modes: ['document']});
    };
    serving(); showView('ocr', false); await __advance(50);
    """
    PAGE = "ev({type: 'drawn', index: %d, of: 5, dimensions: {width: 10, height: 10}}) + ev({type: 'page', page: {index: %d, markdown: 'p%d'}})"

    def test_a_stream_cut_before_its_end_is_no_document_read(self):
        r = run(self, "const PIECES = [" + self.PAGE % (0, 0, 0) + "];" + self.LANE + r"""
        ocrAdd([{name: 'a.pdf', size: 10, type: 'application/pdf'}]);
        await __advance(50); await __advance(50);
        report({state: OCR.docs[0].state, toasts: txt('toasts')});
        """)
        self.assertEqual(r["state"], "failed", r)
        self.assertIn("lane stopped before the end of the document (1 page read)", r["toasts"])

    def test_a_document_refused_says_why(self):
        r = run(self, "const PIECES = [ev({type: 'error', error: {message: 'this PDF is locked by a password'}})];" + self.LANE + r"""
        ocrAdd([{name: 'a.pdf', size: 10, type: 'application/pdf'}]);
        await __advance(50); await __advance(50);
        report({state: OCR.docs[0].state, toasts: txt('toasts')});
        """)
        self.assertEqual(r["state"], "failed")
        self.assertIn("a.pdf: this PDF is locked by a password", r["toasts"])

    def test_the_count_is_of_the_pages_asked(self):
        r = run(self, "const PIECES = [" + self.PAGE % (0, 0, 0) + "];" + self.LANE.replace("return stream(PIECES);", "return new Promise(() => {});") + r"""
        $('ocr-pages').value = '1-2';
        ocrAdd([{name: 'a.pdf', size: 10, type: 'application/pdf'}]);
        await __advance(50);
        const d = OCR.docs[0];
        ocrEvent(d, {type: 'drawn', index: 0, of: 5, dimensions: {width: 10, height: 10}});
        ocrEvent(d, {type: 'page', page: {index: 0, markdown: 'p0'}});
        report({line: document.querySelector('#ocr-docs .ocr-doc-open .muted').textContent, pages: answer[0].pages});
        """)
        self.assertEqual(r["pages"], [0, 1])
        self.assertTrue(r["line"].endswith("page 1 of 2"), r["line"])

    def test_a_page_range_fixed_lets_the_waiting_document_go(self):
        r = run(self, "const PIECES = [];" + self.LANE.replace("return stream(PIECES);", "return new Promise(() => {});") + r"""
        const input = $('ocr-pages');
        input.value = '3-1';
        ocrAdd([{name: 'a.pdf', size: 10, type: 'application/pdf'}]);
        await __advance(50);
        const before = [OCR.docs[0].state, answer.length, txt('ocr-problem')];
        input.value = '1-3';
        (input._listeners.input || []).forEach(f => f({target: input}));
        await __advance(50);
        report({before, after: [OCR.docs[0].state, answer.length]});
        """)
        self.assertEqual(r["before"][:2], ["waiting", 0], r)
        self.assertIn("is not a range of pages from 1", r["before"][2])
        self.assertEqual(r["after"], ["reading", 1], r)



class InItsTurnWhenTheBoxCannotHoldBoth(unittest.TestCase):
    """Decisions 1662 and 1669: the OCR lane beside the lane that serves when the box holds both, else in its turn (that lane stops
    first), a fixed-share lane that leaves the box too little stops the OCR lane first, and the OCR view offers to load the boot
    lane again, nothing restarting by itself."""

    def journey(self, target, avail, engines, boot=None, view=False, turn=None):
        return run(self, r"""
        const a = %s;
        if (a.turn) localStorage.setItem('cockpit.ocr.turn', a.turn);
        const units = {'qwen38-keepalive.service': {active: 'active', enabled: 'enabled'}}, engs = {};
        const T = {'qwen38-sglang.service': 'stock', 'qwen38-flash.service': 'flash', 'qwen38-nemotron-super.service': 'nemotron-super',
                   'qwen38-lfm25.service': 'lfm25', 'qwen38-ocr.service': 'ocr'};
        for (const [u, s] of Object.entries(a.engines)){
          units[u] = {active: s === 'ready' ? 'active' : 'inactive', enabled: a.boot === u ? 'enabled' : 'disabled'};
          engs[u] = {state: s, target: T[u], elapsed: 600};
        }
        __fetch = () => __response(200, {port: 30032, model: 'ovisocr3', modes: ['document']});
        feed({config: CONFIG, units: {units}, lifecycle: {engines: engs, events: [], blocked: {}},
              lanes_ready: {ocr: true, '27b': true, flash: true, 'nemotron-super': true, lfm25: true},
              machine: {mem: {MemTotal: 121.6 * GIB, MemAvailable: a.avail * GIB, Cached: 2 * GIB, SwapTotal: 0, SwapFree: 0}, disks: {}, net: {}}});
        if (a.view){
          showView('ocr', false); await __advance(50);
          const back = $('ocr-back'), said = txt('ocr-lane');
          if (back) back.click();
          report({said, back: !!back, steps: [...$('sh-journey').children].map(li => li.textContent)});
        } else {
          askJourney(a.target);
          report({steps: [...$('sh-journey').children].map(li => li.textContent),
                  warns: $('sh-warns').hidden ? [] : [...$('sh-warns').children].map(p => p.textContent)});
        }
        """ % json.dumps({"target": target, "avail": avail, "engines": engines, "boot": boot, "view": view, "turn": turn}))

    @staticmethod
    def at(steps, words):
        """The index of the step whose title begins with these words (each step reads its number first), or -1."""
        return next((i for i, s in enumerate(steps) if s.lstrip("0123456789").startswith(words)), -1)

    def test_beside_the_lane_that_serves_when_the_box_holds_both(self):
        r = self.journey("ocr", 40, {"qwen38-sglang.service": "ready", "qwen38-ocr.service": "stopped"})
        self.assertGreaterEqual(self.at(r["steps"], "Start OvisOCR3"), 0, r)
        self.assertEqual(self.at(r["steps"], "Enable OvisOCR3 at boot"), 0, r)
        self.assertEqual(self.at(r["steps"], "Stop Qwen3.8 27B"), -1, r)

    def test_in_its_turn_when_the_box_has_too_little_now(self):
        r = self.journey("ocr", 10, {"qwen38-sglang.service": "ready", "qwen38-ocr.service": "stopped"})
        stop, start = self.at(r["steps"], "Stop Qwen3.8 27B"), self.at(r["steps"], "Start OvisOCR3")
        self.assertTrue(0 <= stop < start, r)
        self.assertIn("The box has 10.0 GiB of memory available, and OvisOCR3 starts with", r["steps"][stop])
        # in its turn it is not enabled at boot: the box boots its boot lane alone
        self.assertEqual(self.at(r["steps"], "Enable OvisOCR3"), -1, r)
        self.assertIn("In its turn it is not enabled at boot: the box boots its boot lane alone, as before.", r["steps"][start])
        self.assertEqual(r["warns"], [], "the start is no longer one that would be refused")

    def test_in_its_turn_beside_a_lane_that_leaves_the_box_too_little(self):
        r = self.journey("ocr", 40, {"qwen38-flash.service": "ready", "qwen38-ocr.service": "stopped"})
        stop, start = self.at(r["steps"], "Stop Qwen3.8 Flash-Next"), self.at(r["steps"], "Start OvisOCR3")
        self.assertTrue(0 <= stop < start, r)
        self.assertIn("Qwen3.8 Flash-Next leaves the box as little as 6.9 GiB", r["steps"][stop])

    def test_in_its_turn_beside_the_qwen4_lane(self):
        # its share of 0.72 left the box 13.5 GiB under 24 agents, less than the 16 this lane starts with (2026-12-04): a box
        # that has 40 GiB available right after its start still has its Load stop it first
        r = self.journey("ocr", 40, {"qwen38-qwen4-35b.service": "ready", "qwen38-ocr.service": "stopped"})
        stop, start = self.at(r["steps"], "Stop Qwen4 35B-A3B"), self.at(r["steps"], "Start OvisOCR3")
        self.assertTrue(0 <= stop < start, r)
        self.assertIn("Qwen4 35B-A3B leaves the box as little as 13.5 GiB", r["steps"][stop])

    def test_beside_a_boot_lane_stopped_that_leaves_the_box_too_little_it_says_they_never_run_together(self):
        r = self.journey("ocr", 60, {"qwen38-nemotron-super.service": "stopped", "qwen38-ocr.service": "stopped"},
                         boot="qwen38-nemotron-super.service")
        self.assertEqual(self.at(r["steps"], "Stop "), -1, r)
        self.assertEqual(len(r["warns"]), 1, r)
        self.assertIn("Nemotron 3.5 Super VL, the boot lane, leaves the box as little as 9.1 GiB, and this lane holds 13: the two never "
                      "run together. This lane does not start beside it at boot, and its Load stops this lane first.", r["warns"][0])

    def test_a_fixed_share_lane_that_leaves_too_little_stops_it_first(self):
        r = self.journey("nemotron-super", 60, {"qwen38-ocr.service": "ready", "qwen38-nemotron-super.service": "stopped"})
        stop, start = self.at(r["steps"], "Stop OvisOCR3"), self.at(r["steps"], "Start Nemotron 3.5 Super VL")
        self.assertTrue(0 <= stop < start, r)

    def test_the_view_offers_to_load_the_boot_lane_again_and_nothing_restarts_by_itself(self):
        r = self.journey(None, 40, {"qwen38-sglang.service": "stopped", "qwen38-ocr.service": "ready"}, boot="qwen38-sglang.service", view=True)
        self.assertTrue(r["back"], r)
        self.assertIn("No text lane serves: Qwen3.8 27B, the boot lane, is stopped. Load it again once done.", r["said"])
        self.assertGreaterEqual(self.at(r["steps"], "Start Qwen3.8 27B"), 0, r)
        # a text lane that serves: no such offer
        r = self.journey(None, 40, {"qwen38-sglang.service": "ready", "qwen38-ocr.service": "ready"}, boot="qwen38-sglang.service", view=True)
        self.assertFalse(r["back"], r)

    def test_the_lane_stopped_for_want_of_room_is_loaded_again_after_the_ocr_lane_stops(self):
        """Its Load stopped the 27B for want of room: this browser remembers it, its button says so, and the 27B's Load stops the
        OCR lane first; once the 27B serves again, that is forgotten."""
        down = {"qwen38-sglang.service": "stopped", "qwen38-ocr.service": "ready"}
        r = self.journey(None, 10, down, boot="qwen38-sglang.service", view=True, turn="qwen38-sglang.service")
        self.assertIn("No text lane serves: Qwen3.8 27B stopped to leave OvisOCR3 room. Load it again once done: OvisOCR3 stops first.", r["said"])
        stop, start = self.at(r["steps"], "Stop OvisOCR3"), self.at(r["steps"], "Start Qwen3.8 27B")
        self.assertTrue(0 <= stop < start, r)
        self.assertIn("It started in its turn, once Qwen3.8 27B had stopped: the box had too little memory for both. "
                      "A document it is reading is cut.", r["steps"][stop])
        # the lane it stopped, not the boot lane: that one is offered
        r = self.journey(None, 10, dict(down, **{"qwen38-lfm25.service": "stopped"}), boot="qwen38-sglang.service", view=True,
                         turn="qwen38-lfm25.service")
        self.assertIn("No text lane serves: Liquid AI LFM2.5 24B-A2B stopped to leave OvisOCR3 room.", r["said"])
        self.assertGreaterEqual(self.at(r["steps"], "Start Liquid AI LFM2.5 24B-A2B"), 0, r)
        # the same Load from the Lanes view, in this browser
        r = self.journey("stock", 10, down, boot="qwen38-sglang.service", turn="qwen38-sglang.service")
        self.assertTrue(0 <= self.at(r["steps"], "Stop OvisOCR3") < self.at(r["steps"], "Start Qwen3.8 27B"), r)
        # no memory of it (another browser): the Load warns that the OCR lane keeps its memory, and stops nothing
        r = self.journey("stock", 10, down, boot="qwen38-sglang.service")
        self.assertEqual(self.at(r["steps"], "Stop OvisOCR3"), -1, r)
        self.assertTrue(any("OvisOCR3 runs beside every lane and keeps its memory" in w for w in r["warns"]), r)
        # the 27B serves again: forgotten
        r = run(self, r"""
        localStorage.setItem('cockpit.ocr.turn', 'qwen38-sglang.service');
        feed({config: CONFIG, units: {units: {'qwen38-sglang.service': {active: 'active', enabled: 'enabled'},
                                              'qwen38-ocr.service': {active: 'active', enabled: 'enabled'}}},
              lifecycle: {engines: {'qwen38-sglang.service': {state: 'booting', target: 'stock', elapsed: 5},
                                    'qwen38-ocr.service': eng('ready')}, events: [], blocked: {}}});
        report({turn: ocrTurn(), kept: localStorage.getItem('cockpit.ocr.turn')});
        """)
        self.assertEqual((r["turn"], r["kept"]), (None, None), r)

    def test_its_load_remembers_the_lane_it_stopped_for_want_of_room_once_it_started(self):
        """The Load run to its end: enable, stop the 27B, start the OCR lane; the memory is written once the OCR lane started, and
        a Load that stopped nothing, or a lane that leaves the box too little (its own Load handles that), leaves none."""
        def load(avail, serving, target):
            return run(self, r"""
            const a = %s;
            let jobs = 0;
            __fetch = async (url, init) => url === '/api/csrf' ? __response(200, {token: 't'})
              : url === '/api/action' ? __response(202, {job: 'j' + (++jobs)})
              : url === '/api/ocr' ? __response(200, {port: 30032, model: 'ovisocr3', modes: ['document']})
              : new Promise(() => {});
            const box = (lane, ocr) => feed({config: CONFIG,
              units: {units: {[a.serving]: {active: lane === 'ready' ? 'active' : 'inactive', enabled: 'enabled'},
                              'qwen38-ocr.service': {active: ocr === 'ready' ? 'active' : 'inactive', enabled: 'disabled'},
                              'qwen38-keepalive.service': {active: 'active', enabled: 'enabled'}}},
              lanes_ready: {ocr: true}, lifecycle: {engines: {[a.serving]: {state: lane, target: a.target, elapsed: 600},
                                                              'qwen38-ocr.service': eng(ocr)}, events: [], blocked: {}},
              machine: {mem: {MemTotal: 121.6 * GIB, MemAvailable: a.avail * GIB, Cached: 2 * GIB, SwapTotal: 0, SwapFree: 0}, disks: {}, net: {}}});
            box('ready', 'stopped');
            askJourney('ocr');
            const steps = [...$('sh-journey').children].map(li => li.textContent);
            $('sh-go').click(); await __settle(); await __advance(1000);
            const done = n => feed({job: {current: null, recent: Array.from({length: n}, (_, i) => ({id: 'j' + (i + 1), action: 'unit', status: 'done', rc: 0, elapsed: 1}))}});
            const stopAt = steps.findIndex(x => x.replace(/^[0-9]+/, '').startsWith('Stop '));
            for (let n = 1; n <= steps.length; n++){
              done(n); await __advance(2000); await __settle();
              if (n === stopAt + 1) box('stopped', 'stopped');
              await __advance(2000); await __settle();
            }
            report({steps: steps.length, status: txt('sh-status'), turn: localStorage.getItem('cockpit.ocr.turn')});
            """ % json.dumps({"avail": avail, "serving": serving, "target": target}))
        r = load(10, "qwen38-sglang.service", "stock")
        self.assertEqual(r["steps"], 2, r)
        self.assertEqual(r["turn"], "qwen38-sglang.service", r)
        self.assertTrue(r["status"].startswith("Done."), r)
        for avail, serving, target, steps in ((40, "qwen38-sglang.service", "stock", 2),
                                              (40, "qwen38-nemotron-super.service", "nemotron-super", 2)):
            r = load(avail, serving, target)
            self.assertEqual((r["steps"], r["turn"]), (steps, None), r)
            self.assertTrue(r["status"].startswith("Done."), r)


class TheCurlCommand(unittest.TestCase):
    def test_it_names_the_model_the_lane_serves_when_the_lane_does_not_answer(self):
        """The command shown runs on the box through the proxy, and the front refuses any model but the one it
        serves (ocr-server.py: 'model' is not ..., a 404). When the lane does not answer, /api/ocr says no model,
        and the fallback was "ocr", which the front refuses: the name is the lane's own."""
        r = run(self, r"""
        OCR.model = ''; OCR.docs = []; OCR.current = null; OCR.mode = 'document';
        ocrCurl();
        report({curl: txt('ocr-curl')});
        """)
        self.assertIn('"model": "ovisocr3"', r["curl"], r)
        self.assertNotIn('"model": "ocr"', r["curl"], r)


if __name__ == "__main__":
    unittest.main()
