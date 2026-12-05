"use strict";
/* Now: the one screen that answers "what is the box doing?".

   The hero is the unified pool, drawn at the machine's own scale and split live by what
   holds it. The rack under it shows the lanes as bays, one seated. Then what the
   seated lane is doing, what happened lately, and the vitals of the machine. */

const TOTAL_FALLBACK = 121.6 * GIB;
const mibOf = s => { const m = String(s || '').match(/([\d.]+)\s*MiB/); return m ? parseFloat(m[1]) * 1024 * 1024 : 0; };

// The pool, split so the parts add up to the whole:
//   lane   the serving engine's GPU allocations (not reclaimable)
//   other  everything else in use (the OS, the desktop, the cockpit, tools)
//   cache  page cache: reclaimable, and where a diffusion lane's mapped weights live
//   free   memory nobody holds
function poolParts(){
  const m = (F.machine || {}).mem || {};
  const total = m.MemTotal || TOTAL_FALLBACK;
  const avail = m.MemAvailable != null ? m.MemAvailable : null;
  if (avail == null) return null;
  const gpuBytes = ((F.gpu || {}).procs || []).reduce((a, p) => a + mibOf(p.mem), 0);
  const inUse = Math.max(0, total - avail);
  const lane = Math.min(gpuBytes, inUse);
  const cache = Math.min(m.Cached || 0, avail);
  const free = Math.max(0, avail - cache);
  const other = Math.max(0, inUse - lane);
  return {total, avail, inUse, lane, cache, free, other, swap: (m.SwapTotal || 0) - (m.SwapFree || 0)};
}
const FLOOR = () => ((F.memFloor || {}).gib || 3) * GIB;

function renderPool(){
  const p = poolParts(); if (!p) return;
  // the box it is, once the cockpit has read it: a 64 GB DGX Spark shows its own scale and name
  setText('h-pool', boxName() ? `Unified memory of this ${boxName()}, shared by CPU and GPU` : 'Unified memory, shared by CPU and GPU');
  const s = servingEngine();
  const laneName = s ? laneLabel(s[0]) : null;
  setText('pool-used', (p.inUse / GIB).toFixed(1));
  setText('pool-of', `of ${(p.total / GIB).toFixed(1)} GiB in use`);
  setText('pool-free', (p.avail / GIB).toFixed(1));
  const room = p.avail - FLOOR();
  setText('pool-free-k', room > 0 ? `GiB available, ${(room / GIB).toFixed(1)} above the ${(FLOOR() / GIB).toFixed(0)} GiB floor` : 'GiB available: under the floor');
  $('pool-freebox').className = 'pool-free' + (p.avail < 4 * GIB ? ' crit' : p.avail < 9 * GIB ? ' low' : '');
  // the sentence under the number says what holds the pool, in words
  let sub = '';
  if (s && (s[1].state === 'ready' || s[1].state === 'degraded')){
    sub = s[0] === VIDEO_UNIT ? `${laneName} maps its weights from the drive and streams them at every step: they sit in the page cache, and its working memory grows with the length and size of the video.`
      : isImageLane(s[0]) ? `${laneName} holds its encoder, DiT and VAE; each image adds its working memory while it is made.`
      : `${laneName} holds its weights and its KV pool: ${fmtGiB(p.lane)} on the GPU side of the pool.`;
  } else if (s && TRANSITIONAL.has(s[1].state)) sub = `${laneName} is loading: the pool fills as it boots.`;
  else if (s && s[1].state === 'stopping') sub = `${laneName} is stopping: its memory comes back in a moment.`;
  else sub = 'No lane holds the pool. Load one from the rack below.';
  setText('pool-sub', sub);
  // the reservoir: segments in proportion, labels only where they fit
  const parts = [['seg-lane', p.lane, laneName ? `${LANE_NAME[s[0]]} ${fmtGiB(p.lane, 0)}` : ''],
                 ['seg-other', p.other, `system ${fmtGiB(p.other, 0)}`], ['seg-cache', p.cache, `cache ${fmtGiB(p.cache, 0)}`],
                 ['seg-free', p.free, `free ${fmtGiB(p.free, 0)}`]];
  parts.forEach(([id, v, lab]) => {
    const e = $(id); const pct = 100 * v / p.total;
    e.style.flexBasis = pct.toFixed(2) + '%'; e.style.flexGrow = '0'; e.style.flexShrink = '0';
    const span = e.firstChild; setText(span, pct > 9 ? lab : '');
    e.title = lab;
  });
  $('seg-lane').classList.toggle('filling', !!(s && TRANSITIONAL.has(s[1].state)));
  // the lane's share of the pool in the lane's own hue
  $('seg-lane').style.setProperty('--hue', s ? `var(--lane-${LANE_META[s[0]].lane})` : 'var(--brand-lane)');
  $('floor').style.width = (100 * FLOOR() / p.total).toFixed(2) + '%';
  $('ticks').style.setProperty('--tick', (100 * 16 * GIB / p.total).toFixed(3) + '%');
  const scale = $('pool-scale');
  if (!scale.dataset.total || scale.dataset.total !== String(Math.round(p.total))){
    scale.dataset.total = String(Math.round(p.total)); clear(scale);
    [0, 32, 64, 96].forEach(g => scale.append(el('span', null, g ? g + ' GiB' : '0')));
    scale.append(el('span', null, (p.total / GIB).toFixed(1) + ' GiB'));
  }
  $('reservoir').setAttribute('aria-label', `Unified memory: ${fmtGiB(p.inUse)} in use of ${fmtGiB(p.total)}, ${fmtGiB(p.avail)} available`);
  const lg = $('pool-legend'); clear(lg);
  const item = (color, label, v) => { const sp = el('span'); const i = el('i'); i.style.background = color; sp.append(i, label + ' '); sp.append(el('b', null, v)); lg.append(sp); };
  item(s ? `var(--lane-${LANE_META[s[0]].lane})` : 'var(--brand-lane)', laneName ? `${laneName}, GPU allocations` : 'GPU allocations', fmtGiB(p.lane));
  item('var(--slate)', 'System and apps', fmtGiB(p.other));
  item('var(--steel)', 'Page cache', fmtGiB(p.cache));
  item('color-mix(in srgb, var(--ok) 45%, transparent)', 'Free', fmtGiB(p.free));
  if (p.swap > 0.05 * GIB) item('var(--warn)', 'Swap in use', fmtGiB(p.swap));
  // the head's other gauge, the GPU's
  const gu = F.gpu || {}, gt = gu.temp_c;
  setText('minigpu-v', F.gpu ? `${gu.use_pct != null ? gu.use_pct + ' %' : 'n/a'}${gt != null ? `, ${gt.toFixed(0)} °C` : ''}` : '…');
  $('mg-use').style.width = (gu.use_pct || 0) + '%';
  // the spine's gauge
  setText('minipool-v', `${(p.avail / GIB).toFixed(1)} GiB available`);
  $('mp-used').style.width = (100 * p.inUse / p.total).toFixed(1) + '%';
  $('mp-used').style.background = s ? `var(--lane-${LANE_META[s[0]].lane})` : 'var(--brand-lane)';
  $('mp-cache').style.width = (100 * p.cache / p.total).toFixed(1) + '%';
  $('mp-free').style.width = (100 * p.free / p.total).toFixed(1) + '%';
}

// ── the rack: a bay per lane ──────────────────────────────────────────────────
const BAYS = new Map();
function bay(unit){
  let b = BAYS.get(unit); if (b) return b;
  const root = el('button', 'bay'); root.type = 'button'; root.setAttribute('role', 'listitem');
  const top = el('div', 'top'); const state = el('span', 'cap'); const kind = el('p', 'kind', laneKind(unit));
  top.append(makerMark(unit), state);
  const h = el('h3', null, LANE_META[unit].title);
  const desc = el('p', 'desc', LANE_META[unit].desc);
  const boot = el('div', 'bootbar'); boot.hidden = true;
  const line = el('div', 'facts-line');
  const foot = el('div', 'foot'); const act = el('span', 'act'); const note = el('span', 'faint'); note.style.fontSize = '12px';
  foot.append(note, act);
  root.append(top, h, kind, desc, boot, line, foot); root.title = LANE_META[unit].desc;
  // the newest lane says so in a pill at its top right, beside its name (NEW_LANES)
  if (NEW_LANES.has(unit)) root.append(newPill());
  b = {root, state, h, kind, desc, boot, line, act, note, sig: ''};
  root.addEventListener('click', () => {
    const e = engines()[unit];
    if (!installed(unit)) return toast(`${LANE_NAME[unit]} is not installed on this box. ${installHint(unit)}`, 'warn', 8000);
    if (seated(unit)) return showView(e.state === 'ready' || e.state === 'degraded' ? LANE_META[unit].view : 'lanes');
    askJourney(laneTarget(unit) || LANE_TARGETS[unit][0]);
  });
  BAYS.set(unit, b); $('rack').append(root);
  return b;
}
function renderRack(){
  LANE_UNITS.forEach(unit => {
    const b = bay(unit), e = engines()[unit], has = installed(unit);
    const here = seated(unit);
    const st = e ? e.state : 'absent';
    b.root.className = 'bay' + (here && (st === 'ready' || st === 'degraded') ? ' seated' : '') + (TRANSITIONAL.has(st) || st === 'stopping' ? ' booting' : '')
      + (st === 'failed' || st === 'wedged' || st === 'orphan' ? ' broken' : '') + (!has ? ' absent' : '') + (NEW_LANES.has(unit) ? ' fresh' : '');
    cap(b.state, !has ? 'not installed' : stateLabel(e), !has ? '' : startKind(e) || stateKind(st), !has ? false : stateLive(st));
    const t = laneTarget(unit);
    // its version's official name once the lane says which it loads, the lane's own title before (decision 1180):
    // the title and a short version after it read "Nemotron 3.5 Bolt Bolt", and named the 27B's default by its id
    const full = (t && TARGET_NAME[t]) || LANE_META[unit].title, [fam, rest] = nameParts(full, unit);
    if (b.h.textContent !== full){ clear(b.h); b.h.append(fam); if (rest) b.h.append(' ', el('span', 'ver', rest)); }
    setText(b.kind, laneKind(unit));
    // the boot bar, when it boots
    if (e && TRANSITIONAL.has(st)){
      b.boot.hidden = false; clear(b.boot);
      const m = el('div', 'meter ' + startKind(e)); const i = el('i'); i.style.width = (startPct(unit, e) ?? 8).toFixed(1) + '%'; m.append(i); b.boot.append(m);
      b.boot.append(el('span', 'faint', e.held ? `waiting for GPU memory: ${e.held}` : `${STATE_LABEL[st]}${e.detail && e.detail !== 'ready' ? ', ' + e.detail : ''}`
        + (e.elapsed ? `, ${fmtDur(e.elapsed)} elapsed, ${startLeft(unit, e)}` : '')));
    } else if (e && st === 'stopping'){
      b.boot.hidden = false; clear(b.boot);
      const m = el('div', 'meter indet'); m.append(el('i')); b.boot.append(m);
    } else b.boot.hidden = true;
    // facts: the engine it runs (decision 1178), then what this lane costs, measured on this box
    clear(b.line);
    const fact = (k, v) => { const sp = el('span'); sp.append(k + ' '); sp.append(el('b', null, v)); b.line.append(sp); };
    if (engineLabel(unit)) fact('engine', engineLabel(unit));
    if (e) fact('boot', fmtMin(bootSeconds(unit)));
    const pool = e ? lanePool(unit, e) : null;
    if (pool) fact('KV pool', fmtK(pool));
    if (here && e && e.elapsed && (st === 'ready' || st === 'degraded')) fact('up', fmtDur(e.elapsed));
    if (unit === VIDEO_UNIT) fact('4 s clip', '10 to 13 min');
    if (unit === IMAGE_UNIT) fact('1024 image', laneTarget(IMAGE_UNIT) === 'image-turbo' ? 'about 7.5 s' : 'about 34 s');
    if (unit === IMAGE_H3_UNIT) fact('2048 image', 'about 16 s');
    const en = (F.units[unit] || {}).enabled;
    // installed on demand: a lane whose runtime is not built yet says its first Load builds it
    const unbuilt = has && SIDE_LANE[unit] && (F.lanesReady || {})[SIDE_LANE[unit]] === false;
    setText(b.note, !has ? (laneFits(unit) ? LANE_INSTALL[unit] : NEEDS_128) : unbuilt ? 'built at its first Load' : en === 'enabled' ? 'starts at boot' : en === '?' ? '' : 'manual start');
    // the view's name as the button says it: "Open the agent", "Open transcription"
    const viewOpen = v => ({agent: 'the agent', transcribe: 'transcription'})[v] || v;
    setText(b.act, !has ? 'Not installed' : here ? (st === 'ready' || st === 'degraded' ? (LANE_META[unit].view === 'lanes' ? 'Details' : `Open ${viewOpen(LANE_META[unit].view)}`) : 'Details') : 'Load this lane');
    b.root.setAttribute('aria-label', `${LANE_META[unit].title}${NEW_LANES.has(unit) ? ', new' : ''}: ${!has ? 'not installed' : stateLabel(e)}. ${b.act.textContent}.`);
  });
  soonBay();
}
// A lane to come (2026-10-25): Qwen named a Qwen4 27B at Apsara (22/09) with no date and has not
// published its weights. Its card opened the rack (Hasan, 2026-11-06); since the Qwen4 35B-A3B lane came it follows
// that lane, which opens the rack (Hasan, 2026-12-04), says no more than that, and loads nothing; the release that serves it replaces this card with its lane.
const SOON = {title: 'Qwen4 27B', kind: 'Text, not released yet',
              desc: "Qwen's next 27B. It arrives here as a lane, measured on this box, the day Qwen publishes its weights.",
              note: 'announced by Qwen, no date yet', toast: 'Qwen4 27B is not released yet. It comes in an update.'};
let SOON_BAY = null;
function soonBay(){
  if (!SOON_BAY){
    const root = el('button', 'bay soon'); root.type = 'button'; root.setAttribute('role', 'listitem');
    const top = el('div', 'top'); const state = el('span', 'cap');
    top.append(makerMark(U27), state); cap(state, 'coming soon', '', false);
    const foot = el('div', 'foot'); const note = el('span', 'faint', SOON.note); note.style.fontSize = '12px';
    // an action of the same make, unseen and unread, gives the foot its neighbours' height: without it the
    // card's rule sat 13.5 px under theirs (measured on the branch cockpit, 2026-10-25)
    const room = el('span', 'act', 'Load this lane'); room.style.visibility = 'hidden'; room.setAttribute('aria-hidden', 'true');
    foot.append(note, room);
    root.append(top, el('h3', null, SOON.title), el('p', 'kind', SOON.kind), el('p', 'desc', SOON.desc), foot);
    root.setAttribute('aria-label', `${SOON.title}: coming soon, not released yet.`);
    root.addEventListener('click', () => toast(SOON.toast, '', 6000));
    SOON_BAY = root;
  }
  const first = BAYS.get(LANE_UNITS[0]), rack = $('rack');
  if (first && first.root.nextSibling !== SOON_BAY) rack.insertBefore(SOON_BAY, first.root.nextSibling);
}

// ── the spine's serving capsule, and its line of light ────────────────────────
// the line at the foot of the head: the lane's hue while it serves, filling as it loads, amber as it stops, red when broken
function beam(kind, pct, lane){
  const b = $('beam'); if (!b) return;
  b.className = 'beam ' + kind; b.firstChild.style.width = pct.toFixed(1) + '%';
  b.style.setProperty('--hue', lane ? `var(--lane-${lane})` : 'transparent');
}
function renderServing(){
  const s = servingEngine();
  if (!s){
    $('serving-lamp').className = 'lamp';
    $('serving-mark').hidden = true;
    if ($('serving-name').textContent !== 'Nothing is serving'){ clear($('serving-name')); $('serving-name').append(el('span', 'fam', 'Nothing is serving')); }
    $('serving-name').className = ''; $('serving').title = ''; beam('', 0);
    setText('lanebtn', 'Load a lane'); $('lanebtn').classList.add('primary');
    if (document.title !== 'Alzeo cockpit') document.title = 'Alzeo cockpit';
    const u = bootUnit();
    setText('serving-sub', !F.units || !Object.keys(F.units).length ? '' : u ? `${LANE_NAME[u]} starts at boot; load a lane from Lanes`
      : bootKnown() ? 'no lane starts at boot; load one from Lanes' : 'load a lane from Lanes');
    sayOnce('lane', 'nothing serving');
    return;
  }
  const [unit, e] = s, st = e.state;
  $('serving-lamp').className = 'lamp ' + (startKind(e) || stateKind(st) || '') + (stateLive(st) === 'live' ? ' live' : '');
  // the maker's mark of what serves
  const mark = $('serving-mark'), src = `/static/img/logos/${LANE_META[unit].maker}.svg`;
  if (mark.firstChild.getAttribute('src') !== src) mark.firstChild.setAttribute('src', src);
  mark.hidden = false;
  const [fam, rest] = nameParts(laneLabel(unit), unit), nm = $('serving-name');
  if (nm.textContent !== `${fam}${rest ? ' ' + rest : ''}, ${stateLabel(e)}`){
    // three parts: a name too long for its place is cut, its state never is
    clear(nm); nm.append(el('span', 'fam', fam)); if (rest) nm.append(el('span', 'ver', ' ' + rest)); nm.append(el('span', 'sep', ', '), el('span', 'st', stateLabel(e)));
  }
  nm.className = startKind(e) || stateKind(st);
  setText('lanebtn', 'Change lane'); $('lanebtn').classList.remove('primary');
  // the browser's tab says it too: several boxes are several tabs
  const tab = `${fam}, ${stateLabel(e)} · Alzeo`; if (document.title !== tab) document.title = tab;
  beam(TRANSITIONAL.has(st) ? (startKind(e) === 'err' ? 'err' : 'load') : st === 'stopping' ? 'stop' : stateKind(st), TRANSITIONAL.has(st)
    ? startPct(unit, e) ?? 2 : 100, LANE_META[unit].lane);
  let sub = '';
  const l = F.load || {};
  if ((st === 'ready' || st === 'degraded') && unit === VIDEO_UNIT) sub = VID_NOW.label || 'idle, one video at a time';
  else if ((st === 'ready' || st === 'degraded') && isImageLane(unit)) sub = IMG_NOW.label || 'idle, one image at a time';
  // the transcribe lane serves no text: no load and no KV pool are read for it, only its own port
  // (its unit's Conflicts= keep it beside no text lane, so the text port is closed) (review of v1.53.0, 2026-11-19)
  else if ((st === 'ready' || st === 'degraded') && unit === TRANSCRIBE_UNIT) sub = 'speech to text, on its own port' + (e.elapsed ? `, up ${fmtDur(e.elapsed)}` : '');
  else if (st === 'ready' || st === 'degraded') sub = (loadWords(l) || 'idle') + (F.pool ? `, KV pool ${Math.round(100 * physTokens(l) / F.pool)} %` : '') + (e.elapsed ? `, up ${fmtDur(e.elapsed)}` : '');
  else if (TRANSITIONAL.has(st)) sub = [e.elapsed ? `${fmtDur(e.elapsed)} elapsed` : '', startLeft(unit, e)].filter(Boolean).join(', ');
  else if (st === 'stopping') sub = `${e.state_elapsed != null ? fmtDur(e.state_elapsed) : ''} elapsed`;
  // the engine first, what it does after: « SGLang 1.0.0 · idle, KV pool 3 %, up 2 h » (decision 1178)
  setText('serving-sub', [engineLabel(unit), sub].filter(Boolean).join(' · '));
  const whole = `${nm.textContent}\n${$('serving-sub').textContent}`; if ($('serving').title !== whole) $('serving').title = whole;
  sayOnce('lane', `${laneLabel(unit)}: ${stateLabel(e)}`);
}

// ── connect a client: the address, the model and the key, ready to copy ───────
// Hasan (2026-10-18): the address to give a client, plain and in sight, for whoever reads nothing else. The proxy
// listens where its unit says (api, read every 30 s); everywhere, it answers on the address this page was reached by.
const API = {d: null, model: '', target: null, said: ''};
on('api', d => { API.d = d; renderApi(); });
on('engine_info', d => { API.model = (d.info || {}).served_model_name || ''; API.target = d.served_target || null; renderApi(); });
on('lifecycle', () => renderApi());
const LOOPBACK = ['127.0.0.1', 'localhost', '::1'];
const apiUrl = (d, host) => `${d.tls ? 'https' : 'http'}://${host.includes(':') ? '[' + host + ']' : host}:${d.port}`;
function apiBase(d){
  // a proxy on every interface answers on the address this page was reached by; one bound to an address, on that one.
  // An IPv6 address comes in brackets from location.hostname: unwrapped, or "[[::1]]" (review of v1.45.1)
  const any = !d.bind || d.bind === '0.0.0.0' || d.bind === '::';
  const host = any ? location.hostname.replace(/^\[(.*)\]$/, '$1') : d.bind;
  return {host, base: apiUrl(d, host)};
}
function renderApi(){
  const d = API.d, box = $('api-facts'), row = $('api-copy');
  if (!d || !box) return;
  const {host, base} = apiBase(d);
  // the proxy's own interface decides who can reach it, not the address this page was opened by: a page opened on
  // the box (127.0.0.1) said a proxy on every interface listened on the box only (captures of 2026-11-09)
  const boxOnly = LOOPBACK.includes(d.bind);
  const others = !boxOnly && LOOPBACK.includes(host) ? (d.addresses || []).map(a => `${apiUrl(d, a.addr)}/v1 (${a.iface})`) : [];
  // the model of the lane that serves now: engine_info is read every 30 s, the lanes' states every 2, and just after a
  // switch it still named the lane before, which a copied test then asked for (review of v1.45.1)
  const s = servingEngine(), fresh = !!s && !!API.target && s[1].target === API.target;
  const model = textReady() && fresh && API.model ? API.model : '';
  const modelSaid = model || (!servingEngine() ? 'nothing serves now' : !textReady() ? 'no text lane serves now' : 'reading the lane that serves…');
  // with client keys, the proxy refuses every other key, the cockpit's login included (keepalive-proxy.py, its wall)
  const keySaid = d.client_keys ? "a client key of yours, from the proxy's keys file: it refuses any other, the cockpit's login included"
    : `the cockpit's login, in ${d.key_file} on the box`;
  // the header through a descriptor, never an argument of curl's, where any local user reads it in /proc (the rule of
  // tests/test_no_secret_in_argv.py, which caught this command at first)
  const keyHeader = `@<(printf 'Authorization: Bearer %s\\n' "${d.client_keys ? '$YOUR_CLIENT_KEY' : `$(cat ${d.key_file})`}")`;
  const m = model || 'MODEL';
  // 2,048 and not 8: a lane that reasons first spent the 8 on it and answered nothing (the smoke's reason too)
  // claude-local sets Claude Code up for the lane that serves (proxy, key, model, budgets: docs/clients.md); the test
  // reads the key from its file, on the box, and never shows it
  const testCmd = `curl -s ${base}/v1/chat/completions -H ${keyHeader} -H 'Content-Type: application/json' -d '{"model":"${m}","messages":[{"role":"user","content":"Say ok."}],"max_tokens":2048}'`;
  // the transcribe lane serves no text: once it answers (ready or degraded, like the capsule), its own
  // address is the one to give a client, and the proxy's rows say they do not reach it (review of v1.53.0, 2026-11-19)
  const tr = transcribeReady() && d.transcribe && d.transcribe.installed ? d.transcribe : null;
  // the transcribe test, copied from its field like the others: the key read from its file, never an argument
  const trCmd = tr ? `printf 'Authorization: Bearer %s\\n' "$(cat ${d.key_file})" | curl -s ${tr.base}/v1/audio/transcriptions -H @- -F file=@meeting.wav -F language=fr` : '';
  const rows = [
    ['OpenAI API', `${base}/v1`, 'wrap', `${base}/v1`, 'Copy the OpenAI API address'],
    ['Anthropic API', base, 'wrap', base, 'Copy the Anthropic API address'],
    ['Model', modelSaid],
    ['Key', keySaid, 'wrap'],
    ['Claude Code', 'claude-local', 'wrap', 'claude-local', 'Copy the Claude Code launcher'],
    // the test is offered only when a model is known: copied with "MODEL" in it, it would be refused by a
    // proxy with no text lane behind it (review of v1.53.0, 2026-11-19)
    model ? ['Test call', d.client_keys ? 'a curl call, with your client key in $YOUR_CLIENT_KEY' : 'a curl call, with the key read from its file on the box', 'wrap', testCmd, 'Copy a test call']
      : ['Test call', d.client_keys ? 'a curl call, with your client key in $YOUR_CLIENT_KEY' : 'a curl call, with the key read from its file on the box', 'wrap'],
    boxOnly ? ['Other machines', `the proxy listens on this box only (PROXY_BIND=${d.bind}): PROXY_BIND=0.0.0.0 ./install.sh opens it, the key still the gate`, 'wrap']
      : others.length ? ['From another machine', others.join('\n'), 'wrap lines'] : [null, null],
    // part of the proxy's settings in a file the cockpit cannot read: what it sets is not known here (review of v1.45.1)
    d.env_unread ? ['Not read', "the proxy's environment file: if it sets a certificate the address is https, and with client keys only those are taken", 'wrap'] : [null, null]];
  if (tr) rows.unshift(['Speech to text', tr.base, 'wrap', tr.base, 'Copy the transcribe address'],
                       ['Its routes', '/v1/audio/transcriptions, /v1/realtime (websocket)', 'wrap'],
                       [`Proxy ${proxyPort()}`, 'has no text engine behind it now and does not relay this lane: it answers 503', 'wrap'],
                       // a copied test reads the box's key from its file, never an argument of the command
                       ['Transcribe test', 'a curl call to the lane, with the key read from its file on the box', 'wrap', trCmd, 'Copy a transcribe test']);
  // the unit not read: the proxy's usual port, said as a guess (review of v1.45.1)
  const aside = !d.known ? `its port not read: ${d.port} assumed` : boxOnly ? 'from this box only' : 'OpenAI and Anthropic APIs';
  // built again only when what it says changed: rebuilt at every tick of the lanes (2 s), a selection or a focus on
  // it was lost within two seconds (review of v1.45.1)
  const said = JSON.stringify([rows, aside]);
  if (said === API.said) return;
  API.said = said;
  setText('api-aside', aside);
  clear(box);
  rows.forEach(([k, v, cls, copy, label]) => {
    if (v == null) return;
    box.append(el('dt', null, k));
    const dd = el('dd', cls || null);
    dd.append(document.createTextNode(v));
    if (copy) dd.append(copyIconButton(copy, label));
    box.append(dd);
  });
  clear(row);
  const a = el('a', 'btn sm ghost', 'Every client, step by step'); a.href = 'https://github.com/hasso5703/alzeo/blob/main/docs/clients.md';
  a.target = '_blank'; a.rel = 'noopener'; row.append(a);
}

// ── activity: what the seated lane is doing ───────────────────────────────────
function renderActivity(){
  const s = servingEngine(), fx = $('act-facts');
  const l = F.load || {};
  if (!s){
    setText('act-title', 'Activity'); setText('act-v', 'Idle'); setText('act-k', 'no lane is loaded');
    const u = bootUnit();
    facts(fx, u ? [['Boot lane', LANE_NAME[u]], ['Loads in', readyIn(u)]] : [['Boot lane', bootKnown() ? 'none' : 'unknown']]); return;
  }
  const [unit, e] = s;
  if (TRANSITIONAL.has(e.state)){
    const pct = startPct(unit, e), level = startLevel(e);
    setText('act-title', `Booting ${laneLabel(unit)}`); setText('act-v', level === 'still' ? 'Barely moving' : level === 'long' ? 'Longer than usual' : pct != null ? Math.round(pct) + ' %' : '…'); setText('act-k', STATE_LABEL[e.state] + (e.detail && e.detail !== 'ready' ? `, ${e.detail}` : ''));
    const stages = e.stages && e.stages.length ? e.stages : ALL_STAGES;
    facts(fx, [['Stages done', `${(e.stage_done || []).length} of ${stages.length}`], ['Elapsed', e.elapsed ? fmtDur(e.elapsed) : 'just started'],
               ['Usually', startLeft(unit, e) || null, 'wrap' + (level === 'normal' ? '' : startKind(e) === 'err' ? ' err-t' : ' warn-t')]]
      .concat(e.held ? [] : startFacts(e).map(([k, v]) => [k, v, 'wrap'])));
    return;
  }
  if (unit === VIDEO_UNIT){
    setText('act-title', 'Video');
    const r = VID_NOW.run || {};
    if (r.phase === 'denoise' && r.step != null){ setText('act-v', `${r.step} of ${r.steps}`); setText('act-k', `denoising steps, ${r.s_per_step ? r.s_per_step.toFixed(1) + ' s each' : ''}`); }
    else if (r.phase){ setText('act-v', r.phase === 'encode' ? 'Prompt' : 'Decoding'); setText('act-k', r.label); }
    else { setText('act-v', 'Idle'); setText('act-k', 'one video at a time on this lane'); }
    facts(fx, [['Left, about', r.left_s != null ? fmtDur(r.left_s + (r.phase === 'denoise' ? 25 : 0)) : null], ['Up', e.elapsed ? fmtDur(e.elapsed) : null],
               ['Listens on', `127.0.0.1:${VID_NOW.port || 30022}, behind this cockpit`]]);
    if (r.phase === 'denoise' && r.steps) push('act', 100 * r.step / r.steps, 120);
    drawSpark($('act-spark'), 'act', cssVar('--brand'), 100, {empty: 'no video yet in this window'});
    return;
  }
  if (isImageLane(unit)){
    setText('act-title', 'Images'); setText('act-v', IMG_NOW.label ? 'Busy' : 'Idle'); setText('act-k', IMG_NOW.label || 'one image at a time on this lane');
    facts(fx, [['Up', e.elapsed ? fmtDur(e.elapsed) : null],
               ['Listens on', `127.0.0.1:${imgNowPort(unit)}, behind this cockpit`]]);
    imgPortAsk(unit);
    return;
  }
  if (unit === TRANSCRIBE_UNIT){
    // no text engine on this lane: nothing of SGLang's load is read for it, so no request count and no
    // KV pool here, only where it answers (its port, from the api collector) and how long it is up
    const tr = (API.d && API.d.transcribe) || {};
    setText('act-title', 'Speech to text');
    setText('act-v', 'on its own port');
    setText('act-k', `the proxy on ${proxyPort()} is a text client and does not relay it`);
    facts(fx, [['Listens on', tr.base || 'http://127.0.0.1:30036', 'wrap'], ['Up', e.elapsed ? fmtDur(e.elapsed) : null]]);
    SERIES.act = []; drawSpark($('act-spark'), 'act', cssVar('--brand'), 4, {empty: 'not counted on this page'});
    return;
  }
  // a text lane
  const n = runningReqs(l), w = waitingReqs(l);
  setText('act-title', 'Requests'); setText('act-v', String(n)); setText('act-k', (n ? 'running' : 'nothing running') + (n || w ? `, ${w} waiting` : ''));
  push('act', n, 180); drawSpark($('act-spark'), 'act', cssVar('--brand'), Math.max(4, F.maxRun || 4), {empty: 'quiet so far'});
  const held = physTokens(l);
  // a long prompt the cache could not serve, with how far it has got, so a wait is not taken for a hang (issue #61;
  // said by the Now view's lede before, gone with it on 2026-11-08)
  facts(fx, [['Computing its prompt', n === 1 && F.prompt ? promptProgress(F.prompt) : null, 'wrap'],
             ['KV pool held', F.pool ? `${fmtN(held)} of ${fmtN(F.pool)} tokens` : 'waiting for the engine'],
             ['One prompt, at most', singleLimit() ? `about ${fmtK(singleLimit())} tokens` : null],
             ['Generation probe', F.canaryTxt || null], ['Up', e.elapsed ? fmtDur(e.elapsed) : null]]);
}
on('canary', d => {
  let txt;
  if (d.skipped && !textReady()) txt = imageServing() ? 'no text engine (the image lane serves)' : videoServing() ? 'no text engine (the video lane serves)' : transcribeServing() ? 'no text engine (the NVIDIA Nemotron Transcribe lane serves)' : 'no text engine';
  // the Kolibri lane is not probed: the last Qwen lane's result read as its own (review, 2026-10-14)
  else if (d.skipped && (servingEngine() || [])[0] === KOLIBRI_UNIT) txt = `not run: ${d.why || 'the Kolibri-1 lane is checked by its own /health'}`;
  else if (d.skipped && isVllmTable((servingEngine() || [])[0])) txt = `not run: ${d.why || b12xName((servingEngine() || [])[0]) + ' is checked by its own /health'}`;
  else if (d.skipped && isLlamacpp((servingEngine() || [])[0])) txt = `not run: ${d.why || llamacppName((servingEngine() || [])[0]) + ' is checked by its own /health'}`;
  else if (d.skipped && d.last_ok == null) txt = 'not yet run';
  else if (d.fails > 0) txt = `${d.fails} failure${d.fails > 1 ? 's' : ''} in a row: ${d.last_err || ''}`;
  else if (d.last_ok) txt = `ok, ${d.latency} s` + (d.skipped ? ` (skipped this round: ${d.why || 'busy'})` : '');
  else txt = 'idle';
  F.canaryTxt = txt; F.canary = d;
});

// ── the timeline: events, a row kept once drawn ───────────────────────────────
const EVT_KIND = {boot: 'clay', state: 'gold', job: 'cool', kernel: 'ember', guard: 'ember', belt: 'clay', error: 'clay'};
function evtDot(ev){
  if (/failed|wedged|crash|killed/.test(ev.msg)) return 'clay';
  if (/→ ready|ready$/.test(ev.msg)) return 'ok';
  return EVT_KIND[ev.kind] || '';
}
// Consecutive refusals of the GPU driver are one story, told once with their count and
// their span: listed one by one they bury every state change under them.
function foldEvents(evs){
  const out = [];
  evs.forEach(ev => {
    const m = ev.kind === 'kernel' && ev.msg.match(/refused (\d+) allocation/);
    const last = out[out.length - 1];
    if (m && last && last.fold){ last.n += Number(m[1]); last.first = ev.ts; last.count++; return; }
    out.push(m ? {ts: ev.ts, first: ev.ts, kind: 'kernel', fold: true, n: Number(m[1]), count: 1, msg: ev.msg} : ev);
  });
  return out.map(e => e.fold && e.count === 1 ? {ts: e.ts, kind: 'kernel', msg: `GPU driver refused ${e.n} allocation${e.n > 1 ? 's' : ''} at the edge of memory`} : e.fold && e.count > 1 ? {ts: e.ts, kind: 'kernel', msg: `GPU driver refused ${e.n} allocations at the edge of memory, ${clockTime(e.first)} to ${clockTime(e.ts)}`, key: 'fold' + e.first} : e);
}
function renderEvents(box, n){
  if (!box) return;
  const evs = foldEvents(((F.life || {}).events || []).slice().reverse()).slice(0, n);
  if (!evs.length){ if (!box.querySelector('.none')){ clear(box); box.append(el('li', 'none faint', 'No event yet in this cockpit session.')); } return; }
  box.querySelectorAll('.none').forEach(x => x.remove());
  const seen = {}; const keys = evs.map(ev => { const k = ev.key || `${ev.ts}|${ev.kind}|${ev.msg}`; seen[k] = (seen[k] || 0) + 1; return k + '#' + seen[k]; });
  const have = new Map([...box.children].map(r => [r.dataset.ev, r]));
  have.forEach((r, k) => { if (!keys.includes(k)) r.remove(); });
  evs.forEach((ev, i) => {
    let row = have.get(keys[i]);
    if (!row){
      row = el('li'); row.dataset.ev = keys[i];
      row.append(el('time'), el('span', 'dot ' + evtDot(ev)), el('span', 'm'));
    }
    const t = clockTime(ev.ts); if (row.firstChild.textContent !== t) row.firstChild.textContent = t;
    setText(row.lastChild, ev.msg.replace(/^qwen38-/, '').replace(' \u2192 ', ' to '));
    if (box.children[i] !== row) box.insertBefore(row, box.children[i] || null);
  });
}

// ── vitals ────────────────────────────────────────────────────────────────────
function vital(id, v, s, kind){ const e = $(id); if (!e) return; setText(e.children[1], v); setText(e.children[2], s || ''); e.className = 'vital' + (kind ? ' ' + kind : ''); }
// A fill icon reads from the bottom: the clip rectangles are 24 units tall, so a ratio
// becomes a height and a top edge. Null is no reading, and the glyph stays an empty outline.
function setGauge(id, ratio, kind){
  const e = $(id); if (!e) return;
  const pct = ratio == null || isNaN(ratio) ? null : Math.max(0, Math.min(1, ratio));
  e.dataset.kind = pct == null ? 'none' : (kind || 'ok');
  e.dataset.pct = pct == null ? 'none' : String(Math.round(pct * 100));
  const rect = e.querySelector('.gauge-fill-rect');
  if (rect){
    // Each icon owns the vertical span of its own fill path: the memory stick is thin, the
    // thermometer tall, and a 24-unit clip would make the stick read full at half use.
    const top = Number(e.dataset.fillTop || 0), bottom = Number(e.dataset.fillBottom || 24);
    const h = pct == null ? 0 : (bottom - top) * pct;
    rect.setAttribute('y', String(bottom - h)); rect.setAttribute('height', String(h));
  }
}
function setBars(id, ratio){
  const e = $(id); if (!e) return;
  const pct = ratio == null || isNaN(ratio) ? null : Math.max(0, Math.min(1, ratio));
  e.dataset.kind = pct == null ? 'none' : 'bars';
  e.dataset.pct = pct == null ? 'none' : String(Math.round(pct * 100));
  const lit = pct == null ? 0 : Math.ceil(pct * 5);
  [...e.querySelectorAll('i')].forEach((b, i) => b.classList.toggle('on', i < lit));
}
// '…' until the collector first answers; after that, a reading it could not take is 'n/a' (the
// Machine view's word), and the line under it says nothing that was not read: with
// nvidia-smi silent, the GPU vitals read '…' for good, the temperature "cool" and the
// processes "0" (found by the monkey check, 2026-10-02)
const unread = src => src ? 'n/a' : '…';
function renderVitals(){
  const m = F.machine || {}, g = F.gpu || {};
  const cpu = (m.cpu_pct || {}).cpu;
  vital('vt-cpu', cpu != null ? cpu.toFixed(0) + ' %' : unread(F.machine), (m.load || []).length ? `load ${m.load[0].toFixed(2)}` : '', cpu > 85 ? 'warn' : '');
  setBars('vt-cpu-glyph', cpu == null ? null : cpu / 100);
  // full is a GPU at work, not one in trouble: the glyph fills and keeps its colour
  const use = g.use_pct, mhz = (g.clock || {}).mhz;
  vital('vt-use', use != null ? `${use} %` : unread(F.gpu), mhz != null ? `${fmtN(mhz)} MHz` : '');
  setGauge('vt-use-glyph', use == null ? null : use / 100, 'ok');
  const procs = Array.isArray(g.procs) ? g.procs : null;
  const pw = g.power_w, pwRatio = pw == null ? null : pw / 100;
  vital('vt-gpu', pw != null ? pw.toFixed(0) + ' W' : unread(F.gpu), procs ? `${procs.length} process${procs.length === 1 ? '' : 'es'}` : '');
  setGauge('vt-gpu-glyph', pwRatio, pwRatio == null ? 'none' : pwRatio >= .9 ? 'bad' : pwRatio >= .7 ? 'orange' : pwRatio >= .5 ? 'warn' : 'ok');
  const t = g.temp_c;
  const tempKind = t == null ? 'none' : t >= 85 ? 'bad' : t >= 80 ? 'orange' : t >= 75 ? 'warn' : 'ok';
  vital('vt-temp', t != null ? t.toFixed(0) + ' °C' : unread(F.gpu), t == null ? '' : t >= 85 ? 'hot: give it air' : t >= 75 ? 'warm' : 'cool', t == null ? '' : tempKind === 'bad' ? 'err' : tempKind === 'warn' || tempKind === 'orange' ? 'warn' : '');
  setGauge('vt-temp-glyph', t == null ? null : t / 100, tempKind);
  // the tightest of the disks the box works on (its home, Docker's, the models'), against the line each is watched at:
  // Now said 128 GiB free of the home while the disk of the models had 2 left (audit, 2026-11-30)
  const line = x => Math.min(60 * GIB, x.total * .2);
  const [dkName, dk] = Object.entries(m.disks || {}).filter(([, x]) => x && x.total).sort((a, b) => a[1].free / line(a[1]) - b[1].free / line(b[1]))[0] || [];
  const alone = dk && !Object.values(m.disks).some(x => x && (x.total !== dk.total || Math.abs(x.free - dk.free) > GIB));   // two of one size are two
  const diskRatio = dk && dk.total ? dk.free / dk.total : null;
  // a small volume is not a full one: the warning line follows the smaller of the 60 GiB the box
  // has always watched and a fifth of the volume, so a 31 GiB container with 28 GiB free stays green
  const diskLow = dk ? dk.free < Math.min(60 * GIB, dk.total * .2) : false;
  const diskVeryLow = dk ? dk.free < Math.min(30 * GIB, dk.total * .1) : false;
  vital('vt-disk', dk ? fmtGiB(dk.free, 0) : unread(F.machine), dk ? `of ${fmtGiB(dk.total, 0)}` + (alone ? '' : `, ${({home: 'home', docker: 'Docker', models: 'models'})[dkName] || dkName}`) : '', diskLow ? 'warn' : '');
  setGauge('vt-disk-glyph', diskRatio, !dk ? 'none' : diskVeryLow ? 'bad' : diskLow ? 'orange' : 'ok');
  const mem = m.mem || {}; const sw = (mem.SwapTotal || 0) - (mem.SwapFree || 0);
  const swapRatio = mem.SwapTotal ? sw / mem.SwapTotal : null;
  vital('vt-swap', mem.SwapTotal != null ? fmtGiB(sw) : unread(F.machine), mem.SwapTotal ? `of ${fmtGiB(mem.SwapTotal, 0)}` : '', sw > 8 * GIB ? 'warn' : '');
  setGauge('vt-swap-glyph', swapRatio, swapRatio == null ? 'none' : swapRatio >= .75 ? 'bad' : swapRatio >= .5 ? 'orange' : swapRatio >= .25 ? 'warn' : 'ok');
  const k = F.kernel || {}, n = k.nvrm_oom_1h;
  const nvrmKind = n == null ? 'none' : n === 0 ? 'ok' : n <= 10 ? 'warn' : n <= 200 ? 'orange' : 'bad';
  vital('vt-nvrm', n != null ? String(n) : unread(F.kernel), n == null ? '' : k.nvrm_last ? `last ${String(k.nvrm_last).slice(11, 16)}` : 'none', nvrmKind === 'bad' ? 'err' : nvrmKind === 'warn' || nvrmKind === 'orange' ? 'warn' : '');
  setGauge('vt-nvrm-glyph', n == null ? null : n === 0 ? 0 : n <= 10 ? .25 : n <= 50 ? .5 : n <= 200 ? .75 : 1, nvrmKind);
}
on('kernel', d => { F.kernel = d; });

// ── the other box of a pair (docs/pair.md, decision 975): what its own proxy says of it, read through the
// pair's TLS by this box's proxy. Its words are set as text, never as markup: they come from another box.
on('pair', d => { F.pair = d; });
// a model both boxes serve: what this box sent there, and why (docs/pair.md, decisions 996 to 998), or null
function sharedRow(sent){
  sent = sent && typeof sent === 'object' ? sent : {};
  const num = v => Number.isFinite(v) && v > 0 ? Math.floor(v) : 0;
  const kept = num(sent.affinity), even = num(sent.balance), back = num(sent.failover), long = num(sent.too_long),
        saved = num(sent.rescued), parts = [];
  if (kept + even) parts.push(`${kept + even} sent there (${kept} to stay with their conversation, ${even} to even the load)`);
  if (back) parts.push(`${back} served here when it did not answer`);
  if (long) parts.push(`${long} served here as too long for its pool`);
  if (saved) parts.push(`${saved} sent there when this box could not serve it`);
  return parts.length ? ['shared', parts.join(', ')] : null;
}
function renderPair(){
  const sec = $('now-pair'); if (!sec) return;
  const boxes = (F.pair || {}).boxes || {}, names = Object.keys(boxes);
  sec.hidden = !names.length;
  if (!names.length) return;
  setText('pair-title', names.length === 1 ? `The other box: ${names[0]}` : 'The other boxes');
  const rows = [];
  for (const n of names){
    const b = boxes[n] || {}, s = b.state || {};
    if (b.error){
      // the proxy's own words already name the box: "box spark2 does not answer: <why>"
      const said = `box ${n} does not answer: `, why = String(b.error);
      rows.push([n, `does not answer: ${why.startsWith(said) ? why.slice(said.length) : why}`]);
      // what this box served while it did not answer is said then too (found in review, 2026-11-03)
      const shared = sharedRow(b.sent);
      if (shared) rows.push(shared);
      continue;
    }
    const models = (Array.isArray(s.models) ? s.models : []).join(', ');
    rows.push([n, models ? `serves ${models}` : 'serves nothing now']);
    // its cockpit stopped or not installed: what it serves is still known, the rest is not
    if (s.cockpit) rows.push(['cockpit', `does not answer: ${s.cockpit}`]);
    // the same figures as this box's own memory card: 121.6 GiB, not 122
    if (s.mem_total) rows.push(['memory', `${fmtGiB(s.mem_total - (s.mem_available || 0))} of ${fmtGiB(s.mem_total)} in use`]);
    if (s.gpu_temp_c != null || s.gpu_power_w != null)
      rows.push(['GPU', [s.gpu_temp_c != null ? `${Number(s.gpu_temp_c).toFixed(0)} °C` : '', s.gpu_power_w != null ? `${Number(s.gpu_power_w).toFixed(0)} W` : ''].filter(Boolean).join(', ')]);
    if (s.job && s.job.action) rows.push(['job', `${s.job.action}${s.job.status ? ', ' + s.job.status : ''}${s.job.elapsed != null ? ', ' + fmtDur(s.job.elapsed) : ''}`]);
    if (s.version) rows.push(['Alzeo', 'v' + s.version]);
    const shared = sharedRow(s.sent);
    if (shared) rows.push(shared);
  }
  $('pair-facts').replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = k; dd.textContent = v;
    return [dt, dd];
  }));
}

// the facts the spine and the video/image studios share, filled by their own views
const VID_NOW = {label: '', run: null, port: 30022};
// the port belongs to whichever image lane serves (Qwen-Image 2.1 on 30020, MiniMax-H3-Image on
// 30026): no default may claim one for the other, so the Image view fills it from /api/image and
// the Now view asks that route once of its own (found in review of v1.50)
// The port is the one the cockpit read for the unit that serves (its "unit" with it): until it says, each lane's own
// default (30020 and 30026), never the other's; a switch from one image lane to the other asks again.
const IMG_NOW = {label: '', port: null, unit: null};
let imgPortAsked = null;
const imgNowPort = unit => (IMG_NOW.unit === unit && IMG_NOW.port) || (unit === IMAGE_H3_UNIT ? 30026 : 30020);
function imgPortAsk(unit){
  if (imgPortAsked === unit || (IMG_NOW.unit === unit && IMG_NOW.port)) return;
  imgPortAsked = unit;
  fetch('/api/image').then(r => r.status === 401 ? null : r.json())
    // kept only when it answers for this unit; any other answer (the other lane mid-switch, a 401) lets the next render ask
    .then(d => { if (d && d.port && d.unit === unit) Object.assign(IMG_NOW, {port: d.port, unit}); else imgPortAsked = null; })
    .catch(() => { imgPortAsked = null; });
}

afterApply(() => {
  renderServing(); renderPool(); renderRack(); renderActivity(); renderVitals(); renderPair();
  renderEvents($('now-timeline'), 8);
  const bad = Object.values(engines()).find(e => ['wedged', 'failed', 'degraded', 'orphan'].includes(e.state));
  const trans = Object.values(engines()).find(e => TRANSITIONAL.has(e.state) || e.state === 'stopping');
  badge('now', bad ? '!' : '', bad ? 'err' : '');
  // an update that waits for a lane's Load (decision 1409): orange until its Load
  const waits = Object.keys(F.pending || {}).length;
  badge('lanes', bad ? bad.state : trans ? (trans.state === 'stopping' ? 'stopping' : 'booting') : waits ? 'update' : '',
        bad ? 'err' : trans || waits ? 'warn' : '');
});
