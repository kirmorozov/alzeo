"use strict";
/* OCR: the OvisOCR3 lane (LANE_NAME[OCR_UNIT]) reads documents, PDFs and pictures (scans, photos), as text, tables and formulas, on this box. The browser posts
   each document as a base64 data URL to /api/ocr (cockpit.py, ocr_view.py), which relays it to the lane's /v1/ocr with "stream":
   true: each page comes back drawn (its picture) then read (its Markdown and its blocks, placed on the page), as server-sent events.
   Nothing is kept on the box but what "Save for the agent" writes, a Markdown file in ~/ocr. What a model wrote is shown as text and
   as the few tags a page of text needs (headings, lists, tables), built here node by node: never HTML taken from an answer. */

const OCR_MAX = 64 * 1024 * 1024;               // one document, as the lane takes it (ocr-server.py MAX_DOC)
const OCR_MODEL = 'ovisocr3';                   // the name the lane serves the model by (install-ocr.sh OCR_SERVED, ocr_models.py Ovis.name); /api/ocr says it while the lane answers
const OCR_TYPES = {pdf: 'application/pdf', png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', tif: 'image/tiff', tiff: 'image/tiff'};
const OCR_MODE_LABEL = {document: 'Document', markdown: 'Markdown', text: 'Text only', formula: 'Formulas', fields: 'Fields'};
const OCR_MODE_HELP = {document: 'Text, tables and formulas, each block placed on the page.', markdown: 'The page as one Markdown text.',
  text: 'The words alone, in reading order.', formula: 'The formulas of the page, in LaTeX.', fields: 'The values of the fields you name, as JSON.'};
const OCR = {docs: [], current: null, page: null, view: 'text', mode: 'document', modes: ['document'], model: '', running: null,
             available: false, port: 30032, turn: 0, again: null};
let ocrSeq = 0;

const ocrDoc = id => OCR.docs.find(d => d.id === id);
const ocrCur = () => ocrDoc(OCR.current);
const ocrMime = f => OCR_TYPES[(f.name || '').split('.').pop().toLowerCase()] || (Object.values(OCR_TYPES).includes(f.type) ? f.type : '');
const ocrMB = n => (n / 1e6).toFixed(n < 1e7 ? 2 : 1) + ' MB';

// ── the lane: what to do when it does not serve ─────────────────────────────
function ocrLaneWhy(){
  const e = engines()[OCR_UNIT];
  if (!F.life) return 'Checking the lane…';
  if (!e) return `The ${LANE_NAME[OCR_UNIT]} lane is not installed on this box.`;
  if (TRANSITIONAL.has(e.state)) return `The ${LANE_NAME[OCR_UNIT]} lane is starting: reading turns on by itself when it answers.`;
  return `The ${LANE_NAME[OCR_UNIT]} lane is not running. Load it first.`;
}
function ocrRenderLane(){
  const box = $('ocr-lane'), e = engines()[OCR_UNIT];
  const ready = !!e && (e.state === 'ready' || e.state === 'degraded');
  OCR.available = ready;
  let sig, build;
  if (!F.life){ sig = 'wait'; build = () => {}; }
  else if (!e){ sig = laneFits(OCR_UNIT) ? 'absent' : 'absent:64'; build = () => {
    const b = el('div', 'banner info'); b.append(el('span', 'lamp'));
    const d = el('div'); d.append(el('b', null, `The ${LANE_NAME[OCR_UNIT]} lane is not installed. `),
      el('span', null, sig === 'absent' ? 'On the box: ./install.sh --with-ocr.' : `It ${NEEDS_128}, and this box is a 64 GB one.`));
    b.append(d); box.append(b); }; }
  else if (ready){
    // no text lane serves (its Load stopped the one that served, decision 1662): this view offers to load again the lane its Load
    // stopped for want of room (ocrTurn), or else the boot lane, whose Load stops the OCR lane first when the two do not fit
    // (decision 1669); nothing restarts by itself
    const turn = !servingEngine() ? ocrTurn() : null, b = !servingEngine() ? bootUnit() : null;
    const back = turn || (b && (!engines()[b] || UNIT_DOWN.has(engines()[b].state)) ? b : null);
    sig = 'ready' + (back ? ':' + back + (turn ? ':turn' : '') : '');
    build = () => {
      if (!back) return;
      const card = el('div', 'banner info'); card.style.alignItems = 'center'; card.append(el('span', 'lamp'));
      const d = el('div'); d.style.cssText = 'display:flex; flex-wrap:wrap; align-items:center; gap:var(--s-3)';
      const t = el('span', null, turn
        ? `No text lane serves: ${LANE_NAME[back]} stopped to leave ${LANE_NAME[OCR_UNIT]} room. Load it again once done: ${LANE_NAME[OCR_UNIT]} stops first.`
        : `No text lane serves: ${LANE_NAME[back]}, the boot lane, is stopped. Load it again once done.`);
      t.style.flex = '1'; t.style.minWidth = '240px';
      const btn = el('button', 'btn', `Load ${LANE_NAME[back]}`); btn.type = 'button'; btn.id = 'ocr-back';
      btn.addEventListener('click', () => askJourney(laneTarget(back) || LANE_TARGETS[back][0]));
      d.append(t, btn); card.append(d); box.append(card);
    };
  }
  else if (TRANSITIONAL.has(e.state)){ sig = 'boot'; build = () => {
    const card = el('div', 'progress-card'); card.style.marginBottom = 'var(--s-5)';
    const top = el('div', 'top'); top.append(el('b', null, `Loading ${LANE_NAME[OCR_UNIT]}`), el('span', 'eta', ''));
    const m = el('div', 'meter'); m.append(el('i')); card.append(top, m, el('span', 'help', '')); box.append(card); }; }
  else { sig = 'down:' + e.state; build = () => {
    const card = el('div', 'banner info'); card.style.alignItems = 'center';
    card.append(el('span', 'lamp' + (e.state === 'failed' ? ' err' : '')));
    const d = el('div'); d.style.cssText = 'display:flex; flex-wrap:wrap; align-items:center; gap:var(--s-3)';
    const t = el('span', null, e.state === 'failed' ? `The ${LANE_NAME[OCR_UNIT]} lane failed${e.detail ? ': ' + e.detail : ''}. Its journal is in Logs.`
      : `The ${LANE_NAME[OCR_UNIT]} lane is stopped. It runs beside the lane that serves, which keeps serving.`);
    t.style.flex = '1'; t.style.minWidth = '240px';
    const b = el('button', 'btn primary', `Load ${LANE_NAME[OCR_UNIT]}`); b.type = 'button';
    b.addEventListener('click', () => askJourney('ocr'));
    d.append(t, b); card.append(d); box.append(card); }; }
  if (box.dataset.sig !== sig){ box.dataset.sig = sig; clear(box); build(); }
  if (sig === 'boot'){
    const card = box.firstChild;
    card.querySelector('.meter').className = 'meter ' + startKind(e);
    card.querySelector('.meter i').style.width = (startPct(OCR_UNIT, e) ?? 6).toFixed(1) + '%';
    setText(card.querySelector('.eta'), startLeft(OCR_UNIT, e));
    setText(card.querySelector('.help'), `${STATE_LABEL[e.state]}${e.detail && e.detail !== 'ready' ? ', ' + e.detail : ''}, ${fmtDur(e.elapsed)} elapsed`);
  }
  const working = !!OCR.running;
  cap('ocr-cap', !e ? 'not installed' : ready ? (working ? 'reading' : 'ready') : STATE_LABEL[e.state] || e.state,
      !e ? '' : ready ? (working ? 'warn' : 'ok') : stateKind(e.state), ready && working ? 'live' : e ? stateLive(e.state) : false);
  badge('ocr', working ? '●' : '', 'live');
}
async function ocrLane(){
  clearTimeout(OCR.again);
  try{
    const r = await fetch('/api/ocr'); if (r.status === 401) return;
    const d = await r.json();
    OCR.port = d.port || 30032;
    if (Array.isArray(d.modes) && d.modes.length){ OCR.modes = d.modes; if (!OCR.modes.includes(OCR.mode)) OCR.mode = OCR.modes[0]; }
    OCR.model = d.model || '';
  }catch{ /* the lane card says what it can */ }
  ocrRenderLane(); ocrModes(); ocrSync();
}

// ── what to read ───────────────────────────────────────────────────────────
function ocrModes(){
  const box = $('ocr-modes'), sig = OCR.modes.join(',') + '|' + OCR.mode;
  if (box.dataset.sig !== sig){
    box.dataset.sig = sig; clear(box);
    OCR.modes.forEach(m => {
      const b = el('button', null, OCR_MODE_LABEL[m] || m); b.type = 'button';
      b.setAttribute('aria-pressed', String(m === OCR.mode));
      b.addEventListener('click', () => { OCR.mode = m; ocrModes(); ocrSync(); ocrNext(); });
      box.append(b);
    });
  }
  setText('ocr-mode-help', OCR_MODE_HELP[OCR.mode] || '');
  show('ocr-fields-row', OCR.mode === 'fields');
}
// "1-3, 7" for people, page numbers from 0 for the lane
function ocrPages(){
  const s = ($('ocr-pages').value || '').trim();
  if (!s) return {ok: true, pages: null};
  if (!/^\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*$/.test(s)) return {ok: false, why: 'Pages: numbers and ranges, such as 1-3, 7.'};
  const out = [];
  for (const part of s.split(',')){
    const [a, b] = part.split('-').map(x => parseInt(x, 10));
    const hi = b == null || isNaN(b) ? a : b;
    if (a < 1 || hi < a) return {ok: false, why: `Pages: ${part.trim()} is not a range of pages from 1.`};
    for (let p = a; p <= hi && out.length < 1000; p++) out.push(p - 1);
  }
  return {ok: true, pages: [...new Set(out)]};
}
function ocrFields(){
  return ($('ocr-fields').value || '').split(',').map(x => x.trim()).filter(Boolean).slice(0, 100);
}
function ocrProblem(){
  const p = ocrPages(); if (!p.ok) return p.why;
  if (OCR.mode === 'fields' && !ocrFields().length) return 'Fields: name the values to read, such as invoice number, date, total.';
  return '';
}

// ── the documents ─────────────────────────────────────────────────────────
function ocrAdd(files){
  if (!files || !files.length) return;
  for (const f of files){
    const mime = ocrMime(f);
    if (!mime){ toast(`${f.name}: the lane reads PDF, PNG, JPEG, WebP and TIFF. A HEIC photo: save it as JPEG first; an Office file: as PDF.`, 'warn', 9000); continue; }
    if (f.size > OCR_MAX){ toast(`${f.name} is ${ocrMB(f.size)}, over ${OCR_MAX / 2 ** 20} MiB: split it first.`, 'warn', 8000); continue; }
    const doc = {id: ++ocrSeq, name: f.name || 'document', size: f.size, mime, file: f, state: 'waiting', pages: {}, order: [], of: null,
                 errors: [], took: null};
    OCR.docs.push(doc);
    if (OCR.current == null) OCR.current = doc.id;
  }
  ocrList(); ocrStage(); ocrSync(); ocrNext();
}
function ocrRemove(id){
  const d = ocrDoc(id); if (!d) return;
  if (OCR.running && OCR.running.id === id) OCR.running.abort.abort();
  OCR.docs = OCR.docs.filter(x => x.id !== id);
  if (OCR.current === id){ OCR.current = OCR.docs.length ? OCR.docs[0].id : null; OCR.page = null; }
  ocrList(); ocrStage(); ocrSync();
}
function ocrList(){
  const ul = $('ocr-docs'); clear(ul);
  show('ocr-docs-wrap', OCR.docs.length > 0);
  OCR.docs.forEach(d => {
    const li = el('li', 'ocr-doc' + (d.id === OCR.current ? ' on' : ''));
    const b = el('button', 'ocr-doc-open'); b.type = 'button';
    const read = Object.values(d.pages).filter(p => p.page).length;
    const total = d.of == null ? null : d.want ? Math.min(d.want, d.of) : d.of;
    b.append(el('b', null, d.name), el('span', 'muted', `${ocrMB(d.size)} · ${{waiting: 'waiting', reading: total ? `page ${read} of ${total}` : 'opening…',
      done: `${read} page${read === 1 ? '' : 's'}${d.took != null ? ', ' + fmtDur(d.took) : ''}`, failed: 'not read', stopped: 'stopped'}[d.state]}`));
    b.addEventListener('click', () => { OCR.current = d.id; OCR.page = null; ocrList(); ocrStage(); });
    const x = el('button', 'icon-btn ocr-doc-x', '×'); x.type = 'button'; x.title = `Remove ${d.name}`; x.setAttribute('aria-label', `Remove ${d.name}`);
    x.addEventListener('click', () => ocrRemove(d.id));
    li.append(b, x); ul.append(li);
  });
}

// ── reading: one document at a time, its pages streamed ─────────────────────
function ocrNext(){
  if (OCR.running || !OCR.available || laneWorkWaits() || ocrProblem()) return ocrSync();
  const d = OCR.docs.find(x => x.state === 'waiting'); if (d) ocrRead(d);
}
function ocrRead(d){
  const abort = new AbortController(), t0 = Date.now();
  OCR.running = {id: d.id, abort};
  d.state = 'reading'; d.pages = {}; d.order = []; d.errors = []; d.of = null; d.mode = OCR.mode; d.finished = false; d.fatal = null;
  d.want = (ocrPages().pages || []).length || null;
  ocrList(); ocrSync(); ocrRenderLane();
  const fr = new FileReader();
  fr.onerror = () => ocrDone(d, 'failed', `${d.name} could not be read by this browser.`);
  fr.onload = async () => {
    try{
      const tok = await csrf();
      const p = ocrPages();
      const body = {csrf: tok, document: String(fr.result).replace(/^data:[^;,]*/, 'data:' + d.mime), name: d.name, mode: d.mode,
                    pages: p.pages, fields: d.mode === 'fields' ? ocrFields() : undefined};
      const r = await fetch('/api/ocr', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body), signal: abort.signal});
      if (r.status === 401){ login(); throw new Error('signed out'); }
      if (r.status === 429){
        // two documents are being read through the cockpit already (other pages): this one asks again in a little while
        if (OCR.running && OCR.running.id === d.id) OCR.running = null;
        d.state = 'waiting'; ocrList(); ocrSync(); ocrRenderLane();
        clearTimeout(OCR.again); OCR.again = setTimeout(ocrNext, 5000);
        return;
      }
      if (!r.ok || !(r.headers.get('Content-Type') || '').startsWith('text/event-stream')){
        let why = 'HTTP ' + r.status; try { why = (await r.json()).error || why; } catch { /* no JSON */ }
        return ocrDone(d, 'failed', why);
      }
      const reader = r.body.getReader(), dec = new TextDecoder();
      let buf = '';
      for (;;){
        const {value, done} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {stream: true});
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0){
          const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
          const line = chunk.split('\n').find(x => x.startsWith('data: '));
          if (line){ try { ocrEvent(d, JSON.parse(line.slice(6))); } catch(e){ warnOnce('ocr event', e.message); } }
        }
      }
      const secs = (Date.now() - t0) / 1000, read = Object.values(d.pages).filter(x => x.page).length;
      if (d.fatal) return ocrDone(d, 'failed', d.fatal, secs);
      // a stream that ended with no "done" was cut: the lane stopped, or the connection did, before the document's end
      if (!d.finished) return ocrDone(d, 'failed', `the ${LANE_NAME[OCR_UNIT]} lane stopped before the end of the document`
        + (read ? ` (${read} page${read === 1 ? '' : 's'} read)` : ''), secs);
      ocrDone(d, read ? 'done' : 'failed', read ? null : (Object.values(d.pages).map(x => x.error).find(Boolean) || 'no page could be read'), secs);
    }catch(e){
      ocrDone(d, abort.signal.aborted ? 'stopped' : 'failed', abort.signal.aborted ? null : `The cockpit could not reach the ${LANE_NAME[OCR_UNIT]} lane: ` + e.message);
    }
  };
  fr.readAsDataURL(d.file);
}
function ocrEvent(d, e){
  if (e.type === 'drawn'){
    d.of = e.of; if (!d.order.includes(e.index)) d.order.push(e.index);
    d.pages[e.index] = {...(d.pages[e.index] || {}), image: e.image, dims: e.dimensions};
    if (d.id === OCR.current && OCR.page == null) OCR.page = e.index;
  } else if (e.type === 'page'){
    const pg = e.page || {}, i = pg.index;
    if (!d.order.includes(i)) d.order.push(i);
    d.pages[i] = {...(d.pages[i] || {}), page: pg.error ? null : pg, error: pg.error || null};
    if (d.id === OCR.current && OCR.page == null) OCR.page = i;
  } else if (e.type === 'error'){
    d.fatal = (e.error || {}).message || 'the lane refused it';
  } else if (e.type === 'done'){
    d.finished = true;
    (e.errors || []).forEach(x => { if (x.index == null) d.errors.push(x.error); });
  }
  d.order.sort((a, b) => a - b);
  ocrList();
  if (d.id === OCR.current) ocrStage();
}
function ocrDone(d, state, why, seconds){
  if (OCR.running && OCR.running.id === d.id) OCR.running = null;
  d.state = state; d.took = seconds ?? null;
  if (why){ d.errors.push(why); toast(`${d.name}: ${why}`, 'err', 9000); }
  else if (state === 'done') toast(`${d.name}: ${Object.values(d.pages).filter(p => p.page).length} page(s) read${seconds != null ? ' in ' + fmtDur(seconds) : ''}.`, 'ok', 3000);
  ocrList(); ocrStage(); ocrSync(); ocrRenderLane();
  setTimeout(ocrNext, 0);
}
function ocrStop(){
  if (OCR.running) OCR.running.abort.abort();
  OCR.docs.filter(d => d.state === 'waiting').forEach(d => { d.state = 'stopped'; });
  ocrList(); ocrSync();
}

// ── the stage: a page, and what was read on it ──────────────────────────────
function ocrStage(){
  const d = ocrCur(), sc = $('ocr-screen');
  show('ocr-nav', !!d && d.order.length > 0);
  show('ocr-actions', !!d && Object.values(d.pages).some(p => p.page));
  if (!d){ setText('ocr-title', 'Pages'); clear(sc); sc.append(ocrEmpty()); return; }
  setText('ocr-title', d.name);
  if (OCR.page == null || !(OCR.page in d.pages)) OCR.page = d.order.length ? d.order[0] : null;
  const k = d.order.indexOf(OCR.page);
  setText('ocr-pageno', d.order.length ? `Page ${OCR.page + 1}${d.of ? ' of ' + d.of : ''}` : '');
  $('ocr-prev').disabled = k <= 0; $('ocr-next').disabled = k < 0 || k >= d.order.length - 1;
  clear(sc);
  if (OCR.page == null){
    const box = el('div', 'empty');
    box.append(el('b', null, d.state === 'waiting' ? 'Waiting for its turn' : d.state === 'reading' ? 'Opening the document…'
      : d.state === 'failed' ? 'Not read' : 'Nothing read'), el('span', null, d.errors.join(' ') || OCR_MODE_HELP[OCR.mode]));
    sc.append(box); return;
  }
  const p = d.pages[OCR.page], split = el('div', 'ocr-split');
  // the page as it was read, with its blocks on it
  const left = el('div', 'ocr-page');
  if (p.image){
    const fig = el('div', 'ocr-fig'), img = el('img'); img.src = p.image; img.alt = `Page ${OCR.page + 1} of ${d.name}`;
    fig.append(img);
    const blocks = (p.page && p.page.blocks) || [], dims = (p.page && p.page.dimensions) || p.dims;
    if (dims && dims.width && dims.height) blocks.forEach((b, i) => {
      const r = el('div', 'ocr-box ' + b.type); r.dataset.i = i;
      r.style.left = (100 * b.top_left_x / dims.width) + '%'; r.style.top = (100 * b.top_left_y / dims.height) + '%';
      r.style.width = Math.max(0.4, 100 * (b.bottom_right_x - b.top_left_x) / dims.width) + '%';
      r.style.height = Math.max(0.4, 100 * (b.bottom_right_y - b.top_left_y) / dims.height) + '%';
      r.title = b.category || b.type;
      r.addEventListener('mouseenter', () => ocrHi(i, true)); r.addEventListener('mouseleave', () => ocrHi(i, false));
      fig.append(r);
    });
    left.append(fig);
  } else left.append(el('div', 'empty', 'Drawing the page…'));
  // what was read on it
  const right = el('div', 'ocr-read');
  if (p.error) right.append(el('p', 'err', p.error));
  else if (!p.page) right.append(el('div', 'empty', 'Reading this page…'));
  else {
    const pg = p.page;
    if (pg.truncated) right.append(el('p', 'why-off', 'The model stopped at its length on this page: what follows may be missing.'));
    if (OCR.view === 'markdown'){ const pre = el('pre', 'cmd ocr-src'); pre.textContent = pg.markdown || ''; right.append(pre); }
    else if (OCR.view === 'json'){ const pre = el('pre', 'cmd ocr-src'); pre.textContent = JSON.stringify(pg.fields !== undefined ? pg.fields : pg, null, 2); right.append(pre); }
    else if (pg.fields !== undefined) right.append(ocrFieldsTable(pg.fields));
    else if (pg.blocks && pg.blocks.length) pg.blocks.forEach((b, i) => { const n = ocrBlock(b, i); if (n) right.append(n); });
    else right.append(...ocrMarkdown(pg.markdown || ''));
    setText('ocr-time', pg.seconds != null ? `${pg.seconds.toFixed(1)} s` : '');
  }
  split.append(left, right); sc.append(split);
}
function ocrEmpty(){
  const box = el('div', 'empty');
  box.append(el('b', null, 'What is read appears here'), el('span', null, 'Drop PDFs, scans or photos on the left. Each page is drawn, then read, page by page.'));
  return box;
}
function ocrHi(i, on){
  document.querySelectorAll(`#ocr-screen [data-i="${i}"]`).forEach(n => n.classList.toggle('hi', on));
}
function ocrBlock(b, i){
  const n = el('div', 'ocr-block ' + b.type); n.dataset.i = i;
  n.addEventListener('mouseenter', () => ocrHi(i, true)); n.addEventListener('mouseleave', () => ocrHi(i, false));
  if (b.type === 'image'){ n.append(el('span', 'muted', b.category === 'chart' ? '[a chart]' : b.category === 'seal' ? '[a seal]' : '[a picture]')); return n; }
  if (b.type === 'equation'){ const m = el('pre', 'ocr-math'); m.textContent = (b.content || '').replace(/^\$\$\s*|\s*\$\$$/g, ''); n.append(m); return n; }
  if (b.type === 'header' || b.type === 'footer') n.classList.add('muted');
  n.append(...ocrMarkdown(b.content || '', b.category === 'doc_title' ? 1 : b.category === 'paragraph_title' ? 2 : 0));
  return n;
}
function ocrFieldsTable(fields){
  if (!fields || typeof fields !== 'object'){ const p = el('p', 'why-off', 'The model gave no JSON for these fields.'); return p; }
  const t = el('table', 'tbl dense'), tb = el('tbody');
  Object.entries(fields).forEach(([k, v]) => {
    const tr = el('tr'); tr.append(el('th', null, k), el('td', null, Array.isArray(v) ? v.join(' · ') : typeof v === 'object' && v ? JSON.stringify(v) : String(v ?? '')));
    tb.append(tr);
  });
  t.append(tb); return t;
}

// ── Markdown as text: headings, lists, quotes, code, tables, formulas; nothing else, and no HTML of the answer's own ──
function ocrInline(text){
  const f = [];
  // **bold**, *italic*, `code`, $formula$, a picture's placeholder; everything else is text
  const re = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\$[^$\n]+\$|!\[[^\]]*\]\([^)]*\)|<br\s*\/?>)/g;
  let at = 0, m;
  while ((m = re.exec(text))){
    if (m.index > at) f.push(document.createTextNode(text.slice(at, m.index)));
    const s = m[0];
    if (s.startsWith('**')) f.push(el('b', null, s.slice(2, -2)));
    else if (s.startsWith('`')) f.push(el('code', null, s.slice(1, -1)));
    else if (s.startsWith('$')) f.push(el('span', 'ocr-math-i', s.slice(1, -1)));
    else if (s.startsWith('!')) f.push(el('span', 'muted', '[a picture]'));
    else if (s.startsWith('<br')) f.push(el('br'));
    else f.push(el('i', null, s.slice(1, -1)));
    at = m.index + s.length;
  }
  if (at < text.length) f.push(document.createTextNode(text.slice(at)));
  return f;
}
// the few character references a model writes in a table's cells; any other stays as it was written
const OCR_ENTITIES = {amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', times: '\u00d7', minus: '\u2212', deg: '\u00b0',
                      plusmn: '\u00b1', euro: '\u20ac', middot: '\u00b7', hellip: '\u2026'};
const ocrText = s => s.replace(/<[^>]*>/g, ' ').replace(/&(#x[0-9a-f]{1,6}|#\d{1,7}|[a-z]{2,8});/gi, (all, e) => {
  if (e[0] !== '#') return OCR_ENTITIES[e.toLowerCase()] ?? all;
  const n = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
  return n > 0 && n <= 0x10ffff && !(n >= 0xd800 && n <= 0xdfff) ? String.fromCodePoint(n) : all;
}).replace(/\s+/g, ' ').trim();
function ocrHtmlTable(html){
  // an HTML table of a model's answer, rebuilt from its cells' text and spans alone: it never reaches the browser's parser
  const rows = String(html).split(/<tr\b[^>]*>/i).slice(1);
  if (!rows.length) return null;
  const t = el('table', 'tbl dense ocr-table');
  rows.forEach(r => {
    const row = el('tr');
    const cells = r.split(/<\/tr\s*>/i)[0].split(/(?=<t[hd]\b)/i).filter(c => /^<t[hd]\b/i.test(c));
    cells.forEach(c => {
      const open = /^<(t[hd])\b([^>]*)>/i.exec(c);
      const cell = el(open[1].toLowerCase(), null, ocrText(c.slice(open[0].length).replace(/<\/t[hd]\s*>[\s\S]*$/i, '')));
      for (const a of ['rowspan', 'colspan']){
        const m = new RegExp(`\\b${a}\\s*=\\s*["']?(\\d+)`, 'i').exec(open[2]);
        const v = m ? parseInt(m[1], 10) : 1;
        if (v > 1 && v <= 50) cell.setAttribute(a, String(v));
      }
      row.append(cell);
    });
    if (row.childNodes.length) t.append(row);
  });
  return t.childNodes.length ? t : null;
}
function ocrTableBox(t){
  const box = el('div', 'ocr-tablebox'), wrap = el('div', 'scroll-x');
  wrap.append(t);
  const b = el('button', 'btn sm', 'Download .csv'); b.type = 'button';
  b.addEventListener('click', () => ocrSave(ocrCsv(t), (ocrCur() ? ocrCur().name.replace(/\.[^.]+$/, '') : 'table') + `-p${(OCR.page ?? 0) + 1}.csv`, 'text/csv'));
  box.append(wrap, b); return box;
}
// a cell a spreadsheet would run as a formula (=, @, a tab, or + and - before anything but a number): a quote first keeps it text
const ocrCell = x => { const s = String(x ?? ''); return /^[=@\t\r]|^[+-](?!\d[\d\s.,]*$)/.test(s) ? "'" + s : s; };
function ocrCsv(t){
  // the grid as people read it: a cell that spans is repeated in each place it covers
  const grid = [], span = (c, a) => Math.min(50, Math.max(1, parseInt(c.getAttribute(a) || '1', 10) || 1));
  t.querySelectorAll('tr').forEach((tr, i) => {
    grid[i] = grid[i] || []; let j = 0;
    [...tr.children].filter(c => c.localName === 'td' || c.localName === 'th').forEach(c => {
      while (grid[i][j] !== undefined) j++;
      const rs = span(c, 'rowspan'), cs = span(c, 'colspan');
      for (let a = 0; a < rs; a++) for (let b = 0; b < cs; b++){ (grid[i + a] = grid[i + a] || [])[j + b] = c.textContent; }
      j += cs;
    });
  });
  return grid.map(r => Array.from(r, x => `"${ocrCell(x).replace(/"/g, '""')}"`).join(',')).join('\r\n') + '\r\n';
}
function ocrMarkdown(md, heading = 0){
  const f = [], lines = String(md).replace(/\r/g, '').split('\n');
  let i = 0;
  const para = [];
  const flush = () => { if (para.length){ const p = el(heading ? 'h' + (heading + 2) : 'p'); p.append(...ocrInline(para.join(' '))); f.push(p); para.length = 0; heading = 0; } };
  while (i < lines.length){
    const ln = lines[i], s = ln.trim();
    if (!s){ flush(); i++; continue; }
    if (/^<table/i.test(s)){
      flush(); let html = ln; while (!/<\/table>/i.test(html) && i + 1 < lines.length) html += '\n' + lines[++i];
      const t = ocrHtmlTable(html); f.push(t ? ocrTableBox(t) : el('p', null, ocrText(html))); i++; continue;
    }
    if (s.startsWith('```')){
      flush(); const pre = el('pre', 'cmd'); const buf = []; i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) buf.push(lines[i++]);
      pre.textContent = buf.join('\n'); f.push(pre); i++; continue;
    }
    if (s.startsWith('$$')){
      flush(); const buf = [s.replace(/^\$\$/, '')]; let closed = /.\$\$$/.test(s) && s.length > 4;
      while (!closed && i + 1 < lines.length){ const n = lines[++i]; buf.push(n); closed = n.trim().endsWith('$$'); }
      const m = el('pre', 'ocr-math'); m.textContent = buf.join('\n').replace(/\$\$\s*$/, '').trim(); f.push(m); i++; continue;
    }
    const h = /^(#{1,6})\s+(.*)$/.exec(s);
    if (h){ flush(); const n = el('h' + Math.min(6, h[1].length + 2)); n.append(...ocrInline(h[2])); f.push(n); i++; continue; }
    if (s.startsWith('|') && i + 1 < lines.length && /^\|?\s*:?-{2,}/.test(lines[i + 1].trim())){
      flush(); const t = el('table', 'tbl dense ocr-table');
      const cells = r => r.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(x => x.replace(/\\\|/g, '|').trim());
      const head = el('tr'); cells(s).forEach(c => { const th = el('th'); th.append(...ocrInline(c)); head.append(th); }); t.append(head);
      i += 2;
      while (i < lines.length && lines[i].trim().startsWith('|')){ const tr = el('tr'); cells(lines[i]).forEach(c => { const td = el('td'); td.append(...ocrInline(c)); tr.append(td); }); t.append(tr); i++; }
      f.push(ocrTableBox(t)); continue;
    }
    if (/^([-*+]|\d+[.)])\s+/.test(s)){
      flush(); const ordered = /^\d/.test(s), list = el(ordered ? 'ol' : 'ul');
      while (i < lines.length && /^\s*([-*+]|\d+[.)])\s+/.test(lines[i])){ const li = el('li'); li.append(...ocrInline(lines[i].trim().replace(/^([-*+]|\d+[.)])\s+/, ''))); list.append(li); i++; }
      f.push(list); continue;
    }
    if (s.startsWith('>')){ flush(); const q = el('blockquote'); q.append(...ocrInline(s.replace(/^>\s?/, ''))); f.push(q); i++; continue; }
    para.push(s); i++;
  }
  flush();
  return f;
}

// ── what leaves: copies, files, the agent ──────────────────────────────────
function ocrAll(d, sep = true){
  return d.order.filter(i => d.pages[i] && d.pages[i].page).map(i => (sep && d.order.length > 1 ? `<!-- page ${i + 1} -->\n\n` : '') + (d.pages[i].page.markdown || '')).join('\n\n');
}
function ocrSave(text, name, type){
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {type: type + ';charset=utf-8'}));
  a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
async function ocrForAgent(){
  const d = ocrCur(); if (!d) return;
  const {ok, out, status} = await postJSON('/api/ocr/save', {name: d.name, markdown: `# ${d.name}\n\n` + ocrAll(d)});
  if (!ok) return toast(`Not saved (${status}): ${out.error || ''}`, 'err', 8000);
  const where = out.home && out.path.startsWith(out.home + '/') ? '~' + out.path.slice(out.home.length) : out.path;
  toast(`Saved on the box as ${where}: in the Agent, ask it to read that file.`, 'ok', 9000);
}

// ── the composer's state, and the same call from a terminal ───────────────
function ocrSync(){
  ocrModes();
  const p = ocrProblem();
  show('ocr-problem', !!p); setText('ocr-problem', p);
  const waiting = OCR.docs.filter(d => d.state === 'waiting').length;
  const why = laneWorkWaits() || (!OCR.available ? ocrLaneWhy() : p) || '';
  show('ocr-why', !!why && why !== p && OCR.docs.length > 0); setText('ocr-why', why);
  $('ocr-stop').disabled = !OCR.running && !waiting;
  $('ocr-again').disabled = !!OCR.running || !OCR.docs.some(d => d.state !== 'reading');
  setText('ocr-drop-label', OCR.docs.length ? 'Drop more documents, or pick them' : 'Drop PDFs, scans or photos, or pick them: PDF, PNG, JPEG, WebP, TIFF');
  ocrCurl();
}
function ocrCurl(){
  const d = ocrCur(), name = d ? d.name : 'document.pdf', mime = d ? d.mime : 'application/pdf';
  const kind = mime.startsWith('image/') ? 'image_url' : 'document_url';
  setText('ocr-curl', [
    '# run this ON the box: the proxy checks the box key, which is read here and never printed',
    `python3 -c 'import base64, json, sys; print(json.dumps({"model": "${OCR.model || OCR_MODEL}", "mode": "${OCR.mode}", "document": {"type": "${kind}", "${kind}": "data:${mime};base64," + base64.b64encode(open(sys.argv[1], "rb").read()).decode()}}))' ${shq(name)} \\`,
    `  | curl -sS http://127.0.0.1:30001/v1/ocr -H @<(printf 'Authorization: Bearer %s\\n' "$(head -1 ~/.config/qwen38/api-key)") \\`,
    `      -H 'Content-Type: application/json' --data-binary @- | python3 -c 'import json, sys; [print(p["markdown"]) for p in json.load(sys.stdin)["pages"]]'`,
  ].join('\n'));
}

function wireOcr(){
  $('ocr-file').addEventListener('change', e => { ocrAdd([...e.target.files]); e.target.value = ''; });
  $('ocr-camera').addEventListener('change', e => { ocrAdd([...e.target.files]); e.target.value = ''; });
  const dz = $('ocr-drop');
  ['dragenter', 'dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('over'); }));
  dz.addEventListener('drop', e => ocrAdd(e.dataTransfer ? [...e.dataTransfer.files] : []));
  document.addEventListener('paste', e => {
    if (activeView !== 'ocr' || !e.clipboardData) return;
    const files = [...e.clipboardData.files].filter(f => ocrMime(f));
    if (files.length){ e.preventDefault(); ocrAdd(files.map((f, i) => f.name ? f : new File([f], `pasted-${Date.now()}-${i}.png`, {type: f.type}))); }
  });
  $('ocr-pages').addEventListener('input', () => { ocrSync(); ocrNext(); });
  $('ocr-fields').addEventListener('input', () => { ocrSync(); ocrNext(); });
  $('ocr-stop').addEventListener('click', ocrStop);
  $('ocr-again').addEventListener('click', () => { OCR.docs.forEach(d => { if (d.state !== 'reading') d.state = 'waiting'; }); ocrList(); ocrNext(); });
  $('ocr-clear').addEventListener('click', () => { ocrStop(); OCR.docs = []; OCR.current = null; OCR.page = null; ocrList(); ocrStage(); ocrSync(); });
  $('ocr-prev').addEventListener('click', () => { const d = ocrCur(); const k = d.order.indexOf(OCR.page); if (k > 0){ OCR.page = d.order[k - 1]; ocrStage(); } });
  $('ocr-next').addEventListener('click', () => { const d = ocrCur(); const k = d.order.indexOf(OCR.page); if (k >= 0 && k < d.order.length - 1){ OCR.page = d.order[k + 1]; ocrStage(); } });
  document.querySelectorAll('#ocr-views button').forEach(b => b.addEventListener('click', () => {
    OCR.view = b.dataset.v; document.querySelectorAll('#ocr-views button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    ocrStage();
  }));
  wireCopyButton($('ocr-copy'), () => { const d = ocrCur(); const p = d && d.pages[OCR.page]; return p && p.page ? p.page.markdown : ''; }, 'Copy this page');
  wireCopyButton($('ocr-copy-all'), () => ocrCur() ? ocrAll(ocrCur()) : '', 'Copy every page');
  $('ocr-dl-md').addEventListener('click', () => { const d = ocrCur(); if (d) ocrSave(ocrAll(d) + '\n', d.name.replace(/\.[^.]+$/, '') + '.md', 'text/markdown'); });
  $('ocr-dl-json').addEventListener('click', () => { const d = ocrCur(); if (!d) return;
    ocrSave(JSON.stringify({document: d.name, model: OCR.model, mode: d.mode, pages: d.order.map(i => d.pages[i].page || {index: i, error: d.pages[i].error})}, null, 2) + '\n',
            d.name.replace(/\.[^.]+$/, '') + '.json', 'application/json'); });
  $('ocr-agent').addEventListener('click', ocrForAgent);
  wireCopyButton($('ocr-curl-copy'), () => $('ocr-curl').textContent, 'Copy the command');
  ocrList(); ocrStage(); ocrSync();
}
onShow('ocr', ocrLane);
onLoadChange(() => { ocrSync(); ocrNext(); });
afterApply(() => { const was = OCR.available; ocrRenderLane(); ocrSync(); if (!was && OCR.available){ ocrLane(); ocrNext(); } });
