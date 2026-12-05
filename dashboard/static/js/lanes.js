"use strict";
/* Lanes: the lanes as cards, each with what it serves, what it costs, and the one
   verb that makes sense now. Loading a lane is a journey (base.js, askJourney); stop and
   start stay single actions for when that is all you want. */

const LCARDS = new Map();
function laneCard(unit){
  let c = LCARDS.get(unit); if (c) return c;
  // a short card, whose box no state changes (Hasan, 2026-11-30): the name and what the lane is for, a slot that says the
  // boot or what is wrong in the description's own place, three facts at one pitch, the versions, one action; the rest of
  // the facts, its boots and its other actions are a press away
  const root = el('section', 'panel lane-panel'); root.dataset.src = 'lifecycle,units'; root.dataset.kind = laneSort(unit);
  const head = el('header'); const h = el('h2'); const state = el('span', 'cap');
  const who = el('div', 'who'), names = el('div', 'names'), kind = el('p', 'kind'); names.append(h, kind); who.append(makerMark(unit), names); head.append(who, state);
  // the newest lane: its pill beside its name and the crystal art behind its card (NEW_LANES)
  if (NEW_LANES.has(unit)){ root.classList.add('fresh'); who.append(newPill()); }
  const grid = el('div', 'lane-body');
  const left = el('div', 'lane-left'), slot = el('div', 'lane-slot');
  const desc = el('p', 'muted desc');
  const boot = el('div', 'stack boot'); boot.style.gap = '8px'; boot.hidden = true;
  const why = el('p', 'why-off'); why.hidden = true;
  slot.append(desc, boot, why);
  const actions = el('div', 'btn-row lane-acts');
  // The versions a lane can load, all in sight: one button each, the chosen one lit. A select
  // hid them behind one line, and nobody could tell there was a choice (2026-10-11). The choice
  // is the card's own value (c.target).
  const pickBox = el('div', 'pickbox');
  const pickLab = el('p', 'pick-label', `Version (${LANE_TARGETS[unit].length})`);
  const pick = el('div', 'pick'); pick.setAttribute('role', 'radiogroup'); pick.setAttribute('aria-label', `Version of ${LANE_NAME[unit]}`);
  const opts = LANE_TARGETS[unit].map(t => {
    const b = el('button', 'opt', TARGET_SHORT_NAME[t] || TARGET_NAME[t]); b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset.target = t;
    b.addEventListener('click', () => { if (!targetFits(t)) return; c.target = t; c.touched = true; renderLanes(); });
    return b;
  });
  const pickLine = el('p', 'pick-line');
  pick.append(...opts); pickBox.append(pickLab, pick, pickLine);
  // the arrow keys move the choice, as in any group of radio buttons, over the versions to be picked:
  // a disabled one took neither the click nor the focus, and the focus stayed (found in review, 2026-10-23)
  pick.addEventListener('keydown', ev => {
    const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[ev.key];
    if (!step || ev.altKey || ev.ctrlKey || ev.metaKey) return;
    ev.preventDefault();
    const live = opts.filter(b => !b.disabled); if (!live.length) return;
    const i = live.indexOf(document.activeElement), next = live[(Math.max(0, i) + step + live.length) % live.length];
    next.click(); next.focus();
  });
  const load = el('button', 'btn primary'); load.type = 'button';
  const stop = el('button', 'btn danger'); stop.type = 'button';
  const start = el('button', 'btn'); start.type = 'button';
  const logs = el('button', 'btn ghost', 'Journal'); logs.type = 'button';
  const more = el('button', 'btn ghost more', 'More'); more.type = 'button'; more.setAttribute('aria-expanded', 'false');
  more.setAttribute('aria-label', `More about ${LANE_NAME[unit]}`);
  // takes a lane out of the boot and back. A lane of the GPU's turn takes the boot by its switch (boot_off, switch); a lane
  // beside every lane starts with the box once loaded, and has the systemd verbs the server takes for it alone (code review
  // of v1.60.0: nothing on the page took the embeddings lane out of the boot)
  const boot_ = el('button', 'btn ghost'); boot_.type = 'button';
  [[load, 'l-load'], [start, 'l-start'], [stop, 'l-stop'], [boot_, 'l-boot'], [logs, 'l-logs'], [more, 'l-more']].forEach(([b, k]) => b.classList.add(k));
  actions.append(load, start, stop, boot_, logs, more);
  left.append(slot);
  const main = el('dl', 'facts main'), right = el('dl', 'facts');
  grid.append(left, main);
  const hist = el('div'), rest = el('div', 'lane-more'); rest.hidden = true;
  const watch = el('div', 'stack watch'); watch.style.gap = '8px'; rest.append(el('p', 'muted whole'), watch, right, hist);
  more.addEventListener('click', () => { const open = rest.hidden; rest.hidden = !open; root.classList.toggle('open', open);
    more.setAttribute('aria-expanded', String(open)); setText(more, open ? 'Less' : 'More'); });
  root.append(head, grid); if (LANE_TARGETS[unit].length > 1) root.append(pickBox); root.append(actions, rest);
  c = {root, kind, main, more, rest, watch, h, state, desc, boot, why, target: LANE_TARGETS[unit][0], pickBox, opts, pickLine, load, stop, start, atBoot: boot_, logs, right, hist, touched: false};
  // a choice holds the selector until the lane serves it; a journey not gone through
  // gives the selector back to the lane
  load.addEventListener('click', () => askJourney(c.target || LANE_TARGETS[unit][0],
    {onClose: () => { if (!(SHEET && SHEET.running)) { c.touched = false; renderLanes(); } }}));
  stop.addEventListener('click', () => {
    const e = engines()[unit] || {};
    const warns = [];
    if (TRANSITIONAL.has(e.state) && unit === UFLASH) warns.push('This boot is thrown away: every flash boot writes its 47.7 GiB table from scratch, so the next start takes a whole boot again (' + readyIn(unit) + ').');
    if (e.state === 'ready') warns.push(isImageLane(unit) ? 'An image being made right now is lost.' : unit === VIDEO_UNIT ? 'A video being made right now is lost: the runtime cancels it as it stops.'
      : unit === TRANSCRIBE_UNIT ? 'A transcription being made right now is lost.' : `Clients on ${proxyPort()} get "engine unavailable" until an engine answers again.`);
    askAction('unit', {verb: 'stop', unit}, warns);
  });
  start.addEventListener('click', () => askAction('unit', {verb: 'start', unit}, []));
  // the lane the box starts, chosen without loading it, or none: it was only a step of a Load, which stops the one that
  // serves (visual audit, 2026-11-30). To another lane it is the switch, alone; away from this one, systemd's disable
  boot_.addEventListener('click', () => BESIDE_UNITS.has(unit) ? askAction('unit', {verb: (F.units[unit] || {}).enabled === 'enabled' ? 'disable' : 'enable', unit}, [])
    : (F.units[unit] || {}).enabled === 'enabled' ? askAction('boot_off', {unit}, [])
    : askAction('switch', {target: c.target || LANE_TARGETS[unit][0]}, (servingEngine() || [unit])[0] !== unit ? [`Nothing stops: ${laneLabel(servingEngine()[0])} goes on serving until the next boot, or a Load.`] : []));
  logs.addEventListener('click', () => { LOGS_WANT.src = unit; showView('logs'); });
  LCARDS.set(unit, c); $('lanes-list').append(root);
  return c;
}
function bootChart(box, e, unit){
  clear(box);
  const boots = (e.boots || []);
  if (!boots.length){ box.append(el('p', 'help', 'No boot of this lane seen by the cockpit yet: estimates use the reference box.')); return; }
  const wrap = el('div'); wrap.style.cssText = 'display:flex; align-items:flex-end; gap:6px; height:54px';
  const mx = Math.max(...boots, READY_DEFAULT[unit] || 0);
  boots.forEach(b => { const bar = el('span'); bar.title = fmtDur(b); bar.style.cssText = `flex:0 0 18px; border-radius:4px 4px 2px 2px; height:${Math.max(6, 50 * b / mx).toFixed(0)}px; background:linear-gradient(180deg, var(--bootbar-top), var(--bootbar-bottom)); opacity:.85`; wrap.append(bar); });
  // one boot is said in the singular, with no median of one beside it
  const lab = el('p', 'help'); lab.textContent = boots.length === 1 ? `Last boot: ${fmtDur(boots[0])}.`
    : `Last ${boots.length} boots: ${boots.map(fmtDur).join(', ')}. Median ${fmtDur(bootSeconds(unit))}.`;
  const row = el('div'); row.style.cssText = 'display:flex; gap:var(--s-4); align-items:flex-end; flex-wrap:wrap'; row.append(wrap, lab);
  box.append(row);
  const pool = lanePool(unit, e);
  if (pool){
    const live = livePool(unit, e);
    box.append(el('p', 'help', `KV pool ${live ? 'this' : 'last'} boot: ${fmtN(pool)} tokens` + (e.pools && e.pools.n > 1 ? `, between ${fmtN(e.pools.min)} and ${fmtN(e.pools.max)} over the ${e.pools.n} boots this cockpit watched (${e.pools.spread_pct} % spread). The pool is decided at boot by the memory free at that moment.` : '.')));
  }
}
function renderLanes(){
  const s = servingEngine(), why = busyWhy();
  LANE_UNITS.forEach(unit => {
    const c = laneCard(unit), e = engines()[unit], has = installed(unit);
    const st = e ? e.state : null, here = seated(unit);
    setText(c.h, LANE_META[unit].title + (here && (st === 'ready' || st === 'degraded') ? ', serving' : ''));
    cap(c.state, !has ? 'not installed' : stateLabel(e) || 'unknown', has ? startKind(e) || stateKind(st) : '', has ? stateLive(st) : false);
    setText(c.kind, laneKind(unit)); setText(c.desc, LANE_META[unit].desc);
    setText(c.rest.firstChild, LANE_META[unit].desc);
    const served = laneTarget(unit);
    if (c.touched && served && served === c.target && (engines()[unit] || {}).state === 'ready') c.touched = false;
    if (!c.touched && served && c.target !== served) c.target = served;
    // a version picked before the machine panel said the box cannot hold it gives way to one it can:
    // it stayed the choice once disabled, and its Load ended on the switch's refusal (found in review,
    // 2026-10-24)
    if (c.target && c.target !== served && !targetFits(c.target)){
      c.target = served && targetFits(served) ? served : LANE_TARGETS[unit].find(targetFits); c.touched = false;
    }
    const target = c.target || LANE_TARGETS[unit][0];
    // a lane that is not here has no checkpoint to pick: it installs with its default one
    c.pickBox.hidden = !has;
    // the served version is marked once the lane serves for real, as its bay and its card are:
    // a boot, a stop or a wedge is not serving
    const live = here && (st === 'ready' || st === 'degraded');
    c.opts.forEach(b => {
      const t = b.dataset.target;
      // a version a 64 GB box cannot hold is shown, and not to be picked (its Load would stop at the
      // switch); said at each render, as the box's class comes with the machine panel, which may come
      // after the card was built (found in review, 2026-10-23)
      const fits = targetFits(t); b.disabled = !fits; b.title = fits ? TARGET_NAME[t] : `${TARGET_NAME[t]}: ${NEEDS_128}`;
      b.setAttribute('aria-checked', String(t === target)); b.tabIndex = t === target ? 0 : -1;
      b.classList.toggle('served', live && t === served);
    });
    // an update that waits for this lane's Load (decision 1409): what its Load downloads, said on the card
    const pendAll = (F.pending || {})[unit];
    // a wait the unit in place changed since (a switch) is marked stale by the cockpit: said here, and no Load
    // is proposed for it, one that would download what it lacks and then drop it (review of v1.52.0, 2026-11-19)
    const stale = !!pendAll && pendAll.length > 0 && String(pendAll[0]).startsWith('stale:');
    const pend = stale ? null : pendAll;
    setText(c.pickLine, `${TARGET_NAME[target]}.` + (TARGET_LINE[target] ? ` ${TARGET_LINE[target]}.` : '') + (live && target === served ? ' Serving now.' : '')
      + (stale ? ' An update waited for its Load, but the unit in place changed since (a switch): it is dropped, and ./install.sh writes it again.'
        : pend ? ` An update waits for its Load, which downloads ${pend.length ? pend.join('; ') : 'what it lacks'}; until then it serves the release it served.` : ''));
    const on = !!e && (!UNIT_DOWN.has(st) || !!e.restarting);
    const sameTarget = !laneTarget(unit) || laneTarget(unit) === target;
    // a wait serving another target than the picked one is not this Load's: the switch renders the unit in
    // place for the asked target and clears it (third review of v1.52.0, 2026-11-19, GLM 5.3)
    const pendTarget = (F.pendingTargets || {})[unit] || null;
    const pendAsked = !pend || !pendTarget || pendTarget === target;
    // the verbs that make sense now
    // the lane that serves what it is set to has nothing to load, unless an update is owed to it
    // the same test as the journey's (base.js, laneJourneySteps): the card names the restart
    // only when its Load is that restart
    const owedUpdate = here && laneTarget(unit) === target && (!!updateOwed(unit) || (!!pend && pendAsked));
    c.load.hidden = !has || (here && sameTarget && !owedUpdate);
    setText(c.load, pend && pendAsked && owedUpdate ? `Load the update of ${LANE_NAME[unit]}`
      : owedUpdate ? `Restart ${LANE_NAME[unit]} to apply the update`
      : here || LANE_TARGETS[unit].length > 1 ? `Load ${TARGET_NAME[target]}` : `Load ${LANE_NAME[unit]}`);
    // installed on demand and not prepared yet, or prepared and not switched to yet (its
    // checkpoint, its chat template): only its Load, which prepares and switches it, can start it
    const unbuilt = has && SIDE_LANE[unit] && (F.lanesReady || {})[SIDE_LANE[unit]] === false;
    const unstartable = has && SIDE_LANE[unit] && (F.lanesStartable || {})[SIDE_LANE[unit]] === false;
    // another lane serving holds a lane of the GPU's turn back, never one beside every lane (code review of v1.60.0)
    c.start.hidden = !has || on || !!(s && s[0] !== unit && !BESIDE_UNITS.has(unit)) || !!unbuilt || !!unstartable;
    setText(c.start, `Start ${LANE_NAME[unit]} as installed`);
    c.stop.hidden = !has || !on;
    setText(c.stop, st === 'stopping' ? 'Stopping…' : `Stop ${LANE_NAME[unit]}`);
    const blocked = on ? null : blockedFor(`unit:start:${unit}`);
    [c.load, c.start, c.stop].forEach(b => { b.disabled = !!why || st === 'stopping'; b.title = why; });
    const enabled = (F.units[unit] || {}).enabled, beside = BESIDE_UNITS.has(unit);
    // only a lane its Load has prepared and switched to once: before, pointing the boot at it is its first Load's work
    c.atBoot.hidden = !has || !enabled || enabled === '?' || (enabled !== 'enabled' && (unbuilt || unstartable));
    setText(c.atBoot, enabled === 'enabled' ? (beside ? 'Do not start with the box' : 'Do not start at boot') : beside ? 'Start with the box' : 'Start at boot');
    c.atBoot.disabled = !!why; c.atBoot.title = why;
    c.start.disabled = c.start.disabled || !!blocked;
    c.why.hidden = !(blocked && !c.start.hidden) && !(st === 'failed' || st === 'orphan');
    // a lane its GPU cannot start (issue #54): no journal to read or start to try again
    setText(c.why, st === 'orphan' ? 'Its container runs outside systemd: Start replaces it with the unit’s own.'
      : st === 'failed' && e.cannot ? 'This GPU cannot start it: its addressing mode is not ATS (docs/flash-lane.md). Load another lane.'
      // a file it reads is missing (its unit's guard): the reason says which, and the Load brings it back
      // or the box had too little memory for its start (a lane beside every lane)
      : st === 'failed' && (e.lacks || e.room) ? `${sentence(e.lacks || e.room)}.`
      : st === 'failed' ? 'The unit failed: read its journal, then start it again.' : blocked ? blocked[0] : '');
    c.logs.hidden = !has;
    // boot or stop in progress
    if (e && TRANSITIONAL.has(st)){
      c.boot.hidden = false; clear(c.boot);
      const stages = e.stages && e.stages.length ? e.stages : ALL_STAGES, done = (e.stage_done || []).length;
      const pct = startPct(unit, e) ?? 8 + done * 80 / stages.length, w = e.watch || {};
      const m = el('div', 'meter ' + startKind(e)); const i = el('i'); i.style.width = pct.toFixed(1) + '%'; m.append(i); c.boot.append(m);
      const ph = el('div', 'phases'); stages.forEach((sg, k) => ph.append(el('span', k < done ? 'done' : k === done ? 'now' : '', STAGE_LABEL[sg] || sg))); c.boot.append(ph);
      c.boot.append(el('p', 'help', e.held ? `Waiting for GPU memory: ${e.held}. It starts by itself once that memory is back.`
        : `${STATE_LABEL[st]}${e.detail && e.detail !== 'ready' ? ' (' + e.detail + ')' : ''}, ${e.elapsed ? fmtDur(e.elapsed) + ' elapsed' : 'just started'}`
          + (startLevel(e) === 'normal' && e.elapsed ? ', ' + startLeft(unit, e) : '')));
      if (startLevel(e) !== 'normal') c.boot.append(el('p', 'help ' + (startKind(e) === 'err' ? 'err-t' : 'warn-t'), `${sentence(startLeft(unit, e))}. ${startPace(w)}`.trim()));
      // what it has done and why it waits, whole: under More, whose card keeps its height while the start talks; three of the
      // facts take the place of the lane's own three meanwhile (below)
      clear(c.watch);
      if (!e.held){ const dl = el('dl', 'facts start-facts'); facts(dl, startFacts(e).map(([k, v]) => [k, v, 'wrap'])); if (dl.firstChild) c.watch.append(dl); }
      (w.causes || []).forEach(t => c.watch.append(el('p', 'help', t)));
    } else if (e && st === 'stopping'){
      c.boot.hidden = false; clear(c.boot);
      const m = el('div', 'meter indet'); m.append(el('i')); c.boot.append(m);
      c.boot.append(el('p', 'help', `stopping, ${e.state_elapsed != null ? fmtDur(e.state_elapsed) : '…'} elapsed`));
    } else c.boot.hidden = true;
    // the right column: the facts
    const en = (F.units[unit] || {}).enabled;
    // The unit's file says what the NEXT start loads; a switch not restarted yet makes it
    // another checkpoint than the one serving, and the card named the next one as served
    const servesNow = servedTarget(unit), pending = !!(servesNow && e && e.target && servesNow !== e.target && F.model);
    facts(c.right, [
      // '…' is a value on its way: once the lifecycle is in and names no checkpoint (a launch
      // file unreadable, a lane it does not list), it read '…' for good (found by the monkey
      // check, 2026-10-02)
      ['Checkpoint', pending ? F.model.split('/').pop() : e && e.model ? e.model.split('/').pop() : !has ? 'not installed' : e || F.life ? 'unknown' : '…'],
      ['Target', laneTarget(unit) ? TARGET_NAME[laneTarget(unit)] : null],
      // the engine and its version the lane's installer pins (decision 1178)
      ['Engine', engineLabel(unit) || null],
      ['Next start loads', pending ? TARGET_NAME[e.target] : null],
      ['At boot', has ? (en === 'enabled' ? 'starts' : en === '?' ? 'unknown' : 'manual start') : null],
      ['Boot takes', has ? readyIn(unit) : null],
      // a start that ended before it was ready, until one serves
      ['Last start', has && e && e.cut ? e.cut : null, 'wrap warn-t'],
      // installed on demand: its runtime is built at its first Load (LANE_RUNTIME says what)
      ['Runtime', has && SIDE_LANE[unit] && (F.lanesReady || {})[SIDE_LANE[unit]] === false ? `built at its first Load: ${LANE_RUNTIME[SIDE_LANE[unit]]}` : null],
      ['Up for', here && e && e.elapsed && (st === 'ready' || st === 'degraded') ? fmtDur(e.elapsed) : null],
      !has && !laneFits(unit) ? ['Install', NEEDS_128] : ['Install', !has ? LANE_INSTALL[unit] : null, 'code']]);
    const booting = !!e && TRANSITIONAL.has(st), doing = booting && !e.held ? startFacts(e).slice(0, 3) : [];
    if (!booting) clear(c.watch);
    facts(c.main, doing.length ? doing : !has ? [['Engine', engineLabel(unit) || 'not read'], [laneFits(unit) ? 'Installs with' : 'This box', laneFits(unit) ? LANE_INSTALL[unit] : NEEDS_128.replace('needs', 'too small:'), 'code'], ['Boot takes', 'not installed']]
      : [['Engine', engineLabel(unit) || 'not read'], ['Boot takes', readyIn(unit)], ['At boot', en === 'enabled' ? 'starts' : en === '?' ? 'unknown' : 'manual start']]);
    c.root.classList.toggle('seated-card', here);
    c.root.classList.toggle('serves', live); c.root.classList.toggle('moves', here && !live);
    c.root.classList.toggle('broken', st === 'failed' || st === 'orphan'); c.root.dataset.here = String(has);
    if (e) bootChart(c.hist, e, unit); else clear(c.hist);
  });
}
// ── what is where: the kinds of lane, the installed ones, and the one that serves ─────
const laneSort = unit => isImageLane(unit) ? 'image' : unit === VIDEO_UNIT ? 'video' : unit === TRANSCRIBE_UNIT ? 'voice'
  : unit === OCR_UNIT ? 'ocr' : BESIDE_UNITS.has(unit) ? 'embed' : 'text';
const LSHOW = {kind: 'all', here: false};
function renderLanesBar(){
  const bar = $('lanes-kinds'); if (!bar) return;
  // the Speech card counts with the voice lanes: it is one, on the CPU
  const speech = $('speech-box').firstElementChild ? 1 : 0, all = LANE_UNITS.length + speech;
  const here = LANE_UNITS.filter(installed).length + (speech && (F.speech || {}).installed ? 1 : 0);
  [...bar.children].forEach(b => {
    const k = b.dataset.kind, n = k === 'all' ? all : LANE_UNITS.filter(u => laneSort(u) === k).length + (k === 'voice' ? speech : 0);
    setText(b, `${({all: 'All', text: 'Text', image: 'Images', video: 'Video', voice: 'Voice', embed: 'Embeddings', ocr: 'Documents'})[k]} ${n}`);
    b.setAttribute('aria-pressed', String(k === LSHOW.kind));
  });
  setText('lanes-here-lab', `Installed only, ${here} of ${all}`);
  LCARDS.forEach((c, unit) => { c.root.hidden = (LSHOW.kind !== 'all' && laneSort(unit) !== LSHOW.kind) || (LSHOW.here && !installed(unit)); });
  $('speech-box').hidden = (LSHOW.kind !== 'all' && LSHOW.kind !== 'voice') || (LSHOW.here && !(F.speech || {}).installed);
  const s = servingEngine(), j = $('lanes-jump');
  j.disabled = !s; setText('lanes-jump-txt', s ? `To ${LANE_NAME[s[0]]}` : 'No lane serves');
  $('lanes-jump-lamp').className = 'lamp' + (s ? ' ' + stateKind(s[1].state) : '');
}
function wireLanes(){
  $('lanes-kinds').addEventListener('click', e => { const b = e.target.closest('button'); if (b){ LSHOW.kind = b.dataset.kind; renderLanesBar(); } });
  $('lanes-here').addEventListener('change', () => { LSHOW.here = $('lanes-here').checked; renderLanesBar(); });
  // to the card of the lane that holds the box, whatever the list shows
  $('lanes-jump').addEventListener('click', () => {
    const s = servingEngine(), c = s && LCARDS.get(s[0]); if (!c) return;
    if (c.root.hidden){ LSHOW.kind = 'all'; LSHOW.here = $('lanes-here').checked = false; renderLanesBar(); }
    c.root.scrollIntoView({block: 'center'}); c.more.focus({preventScroll: true});
  });
}
function renderEngineFacts(){
  const on = textReady();
  show('eng-facts', on);
  const s = servingEngine();
  show('eng-down', !on);
  setText('eng-down', on ? '' : imageServing() ? 'The image lane is serving, so there is no text engine. Its facts are on the Image view.'
    : videoServing() ? 'The video lane is serving, so there is no text engine. Its facts are on the Video view.'
    : transcribeServing() ? 'The NVIDIA Nemotron Transcribe lane is serving, so there is no text engine: it answers on its own port.'
    : s ? `The engine is ${STATE_LABEL[s[1].state] || s[1].state}: these facts arrive from the engine itself, once it answers.`
    : 'No engine is running.');
}
// each lane's engine, read again by the cockpit every 30 s (engineLabel in base.js)
on('engine_table', d => {
  F.engineTable = d.table || null;
  // the engine facts' version, said again once the table is in: engine_info can come first in a frame
  if (F.liveEngine) setText('eng-ver', engineLabel(F.liveEngine.unit) || $('eng-ver').textContent);
});
// the engine's word stops with its lane: kept, it named a stopped lane by the version of an engine gone (code
// review of v1.45.0). Cleared here, where the lanes' states arrive, not read again in every label
on('lifecycle', () => { if (F.liveEngine && (servingEngine() || [])[0] !== F.liveEngine.unit) F.liveEngine = null; });
on('engine_info', d => {
  const i = d.info || {};
  setText('eng-model', (i.model_path || '…').split('/').pop()); setTitle('eng-model', i.model_path || '');
  setText('eng-rev', (i.revision || '').slice(0, 12) || 'n/a');
  setText('eng-quant', i.quantization ?? 'n/a');
  setText('eng-ctx', i.context_length ? fmtN(i.context_length) + ' tokens' : '…');
  setText('eng-pool', i.max_total_num_tokens ? fmtN(i.max_total_num_tokens) + ' tokens' : '…');
  setText('eng-single', singleLimit() ? `about ${fmtN(singleLimit())} tokens` + (F.ceiling > 0 ? ' (proxy ceiling)' : '') : '…');
  // SGLang names steps and draft tokens; the Nemotron lane's vLLM drafter has a draft length only
  setText('eng-spec', !i.speculative_algorithm ? 'none' : i.speculative_num_steps != null
    ? `${i.speculative_algorithm}, ${i.speculative_num_steps} steps, ${i.speculative_num_draft_tokens} draft tokens`
    : i.speculative_num_draft_tokens != null ? `${i.speculative_algorithm}, ${i.speculative_num_draft_tokens} draft tokens` : i.speculative_algorithm);
  setText('eng-attn', i.prefill_attention_backend ? `${i.prefill_attention_backend} / ${i.decode_attention_backend}` : (i.attention_backend ?? 'n/a'));
  setText('eng-radix', i.mamba_radix_cache_strategy ?? 'n/a');
  // the version the serving engine reports, which engineLabel says for its lane (decision 1178)
  // its unit: the target it names, or the lane that serves when it names none (a checkpoint no pin names)
  const liveUnit = d.served_target ? TARGET_UNIT(d.served_target) : (servingEngine() || [])[0];
  F.liveEngine = liveUnit && i.version ? {unit: liveUnit, version: i.version, window: i.context_length || 0} : null;
  // which engine, named as everywhere else on the page: SGLang gives a bare number, the Kolibri lane "vLLM 0.29.0"
  // (the row read "SGLang vLLM 0.29.0" there: review, 2026-10-14), the flash lane's nightly "0.0.0.dev1+g53295c697"
  const named = F.liveEngine ? engineLabel(F.liveEngine.unit) : '';
  const ver = String(i.version ?? 'n/a').split('+')[0];
  setText('eng-ver', named || (/^\d/.test(ver) ? 'SGLang ' + ver : ver));
});
on('containers', d => {
  const serving = Object.entries(d.containers || {}).find(([, c]) => c.image);
  setText('eng-image', serving ? serving[1].image.replace(/@sha256:([0-9a-f]{12})[0-9a-f]+/, '@$1…') : 'no serving container');
  setTitle('eng-image', serving ? serving[1].image : '');
  setText('px-cont', serving ? serving[0] : imageServing() || videoServing() ? 'none (a diffusion lane runs natively)' : 'none');
});
on('canary', d => {
  setText('px-probe', F.canaryTxt || '…');
  setText('px-last', d.skipped && (servingEngine() || [])[0] === KOLIBRI_UNIT ? 'none on the Kolibri-1 lane'
    : d.skipped && isVllmTable((servingEngine() || [])[0]) ? `none on ${b12xName((servingEngine() || [])[0])}`
    : d.skipped && isLlamacpp((servingEngine() || [])[0]) ? `none on ${llamacppName((servingEngine() || [])[0])}`
    : d.last_ok ? clockTime(d.last_ok) : 'never in this cockpit’s life');
});
function renderProxy(){
  const u = F.units[PROXY_UNIT] || {};
  const onl = u.active === 'active';
  cap('px-state', onl ? 'running' : u.active || 'unknown', onl ? 'ok' : u.active === 'failed' ? 'err' : '');
  // the copy check compares the files themselves: it needs no version, and a version not read hid it (review, 2026-11-03)
  const v = F.proxy && F.proxy.version, other = !!F.proxy && F.proxy.same_as_repo === false;
  setText('px-ver', (v || 'version unknown') + (other ? ', not the repo’s copy' : F.proxy && F.proxy.same_as_repo ? ', the repo’s copy' : ''));
  const b = $('px-btn'); setText(b, onl ? 'Stop the proxy' : 'Start the proxy');
  b.className = 'btn sm ' + (onl ? 'danger' : '');
  b.disabled = !!busyWhy(); b.title = busyWhy();
  b.onclick = () => askAction('unit', {verb: onl ? 'stop' : 'start', unit: PROXY_UNIT},
    onl ? [`Agent clients on ${proxyPort()} lose the proxy until it is back; the engine itself keeps running.`] : []);
}
/* The speech lane (v1.58): speech recognition and synthesis on the CPU, beside whichever lane serves. It is no lane
   of the rack above: it takes no turn on the GPU, has no Load and no boot to follow, so its card says its unit's
   state and gives the two verbs a unit has, and whether it starts with the box. */
let SPEECH_CARD = null;
function speechCard(){
  if (SPEECH_CARD) return SPEECH_CARD;
  const root = el('section', 'panel lane-panel'); root.dataset.src = 'speech'; root.id = 'speech-panel';
  const head = el('header'); const h = el('h2', null, 'Speech'); const state = el('span', 'cap');
  const who = el('div', 'who'), names = el('div', 'names'); names.append(h, el('p', 'kind', 'Voice, on the CPU beside whichever lane serves')); who.append(names); head.append(who, state);
  const grid = el('div', 'lane-body');
  const left = el('div', 'lane-left');
  const desc = el('p', 'muted desc', 'Speech recognition (Qwen3-ASR, 30 languages) and voices (Kokoro, 41 voices in seven languages) behind OpenAI-style audio routes (/v1/audio/transcriptions, /v1/audio/speech, /v1/voices), on the CPU alone: no GPU memory, so it runs beside whichever lane serves. Another machine reaches it through an SSH tunnel.');
  const why = el('p', 'why-off'); why.hidden = true;
  const actions = el('div', 'btn-row');
  const start = el('button', 'btn primary', 'Start Speech'); start.type = 'button';
  const stop = el('button', 'btn danger', 'Stop Speech'); stop.type = 'button';
  const boot = el('button', 'btn'); boot.type = 'button';
  const logs = el('button', 'btn ghost', 'Journal'); logs.type = 'button';
  actions.append(start, stop, boot, logs);
  actions.className += ' lane-acts'; left.append(desc, why);
  const right = el('dl', 'facts');
  grid.append(left, right); root.append(head, grid, actions);
  start.addEventListener('click', () => askAction('unit', {verb: 'start', unit: SPEECH_UNIT}, []));
  stop.addEventListener('click', () => askAction('unit', {verb: 'stop', unit: SPEECH_UNIT},
    ['A transcription or a sentence being made right now is lost.']));
  boot.addEventListener('click', () => askAction('speech_boot', {verb: (F.speech || {}).boot ? 'disable' : 'enable'}, []));
  logs.addEventListener('click', () => { LOGS_WANT.src = SPEECH_UNIT; showView('logs'); });
  SPEECH_CARD = {root, state, why, start, stop, boot, logs, right};
  $('speech-box').append(root);
  return SPEECH_CARD;
}
function renderSpeech(){
  const d = F.speech; if (!d || !$('speech-box')) return;
  const c = speechCard(), has = !!d.installed, on = d.active === 'active', moving = d.active === 'activating' || d.active === 'deactivating';
  const failed = d.active === 'failed', why = busyWhy();
  cap(c.state, !has ? 'not installed' : on ? 'running' : failed ? 'failed' : d.active === 'activating' ? 'starting' : d.active === 'deactivating' ? 'stopping' : 'stopped',
      !has ? '' : on ? 'ok' : failed ? 'err' : moving ? 'warn' : '', on);
  c.start.hidden = !has || on || moving; c.stop.hidden = !has || !(on || moving); c.boot.hidden = !has; c.logs.hidden = !has;
  setText(c.boot, d.boot ? 'Do not start with the box' : 'Start with the box');
  [c.start, c.stop, c.boot].forEach(b => { b.disabled = !!why; b.title = why; });
  c.why.hidden = !failed;
  setText(c.why, failed ? 'The unit failed: read its journal, then start it again.' : '');
  // short values: a fact longer than its column is cut with an ellipsis (seen on the first capture of this card)
  facts(c.right, [
    ['Base URL', has ? `http://${d.host}:${d.port}/v1` : null, 'code'],
    ['Reached from', has ? (d.host === '127.0.0.1' || d.host === 'localhost' ? 'this box only, no key' : `${d.host}, no key`) : null],
    ['Recognizer', has ? (d.recognizer || null) : null],
    ['Default voice', has ? (d.voice || null) : null],
    ['At boot', has ? (d.boot ? 'starts' : 'manual start') : null],
    // what the lane holds once running, as measured (docs/speech-lane.md): 2.5 GB with the 0.6B, 4.2 with the 1.7B
    ['Host memory', has ? `about ${/1\.7b$/.test(d.recognizer || '') ? '4.2' : '2.5'} GB once running` : null],
    ['Install', !has ? './install-speech.sh' : null, 'code']]);
}
on('speech', d => { F.speech = d; renderSpeech(); });
afterApply(() => { renderLanes(); renderEngineFacts(); renderProxy(); renderSpeech(); renderLanesBar(); });
on('busy', () => { if (LCARDS.size) renderLanes(); });
