// Phone-layout check of the cockpit: a headless Chromium emulates real iPhone
// viewports (device metrics, touch, the device pixel ratio) and measures what a
// phone actually gets on every view. It reports, per device and per tab:
//
//   * horizontal overflow of the document (the phone tell: the page slides sideways)
//   * every element wider than the viewport that is NOT inside a scroller of its
//     own (a table that scrolls inside .tablewrap is intended; a card that pokes
//     out of the screen is not)
//   * form controls under 16px, because iOS Safari zooms the whole page when one
//     of those takes focus and never zooms back out
//   * touch targets under 44x44 CSS px, the size Apple's HIG asks for
//   * a text block in a pill: text over two lines or more inside a radius of half the
//     height runs against the curves (the engine actions menu was five such pills)
//   * a row of choices that wraps and leaves its last choice alone on a second line
//   * on the Agent tab, whether the embedded opencode frame fits the visual
//     viewport instead of pushing the page past it (100vh on iOS includes the
//     browser chrome, so calc(100vh - x) overflows by the toolbar's height)
//
//   node dashboard/tests/mobile-check.mjs [http://127.0.0.1:30090]
//
// Point it at the address the phone actually uses (the tailnet one, where the
// agent relay answers) to exercise the Agent tab the way it behaves in a hand:
// fullscreen, with opencode really loaded in the frame.
//
// Exit 0 when every device and tab passes. Any failure prints the offenders.
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';

const BASE = process.argv[2] || process.env.COCKPIT_BASE || 'http://127.0.0.1:30090';
const KEYFILE = process.env.COCKPIT_KEY_FILE || `${process.env.HOME}/.config/qwen38/api-key`;
const TAP_MIN = 44;          // Apple HIG minimum touch target, CSS px
const FONT_MIN = 16;         // below this iOS Safari zooms on focus
const checks = [];
const ok = (name, cond, detail = '') => checks.push({ name, ok: !!cond, detail: String(detail).slice(0, 300) });
const sleep = ms => new Promise(r => setTimeout(r, ms));

// Real iPhone CSS viewports (portrait unless named landscape).
const DEVICES = [
  { name: 'iPhone SE (375x667)', w: 375, h: 667, dpr: 2 },
  { name: 'iPhone 15 (393x852)', w: 393, h: 852, dpr: 3 },
  { name: 'iPhone 15 Pro Max (430x932)', w: 430, h: 932, dpr: 3 },
  { name: 'iPhone 15 landscape (852x393)', w: 852, h: 393, dpr: 3 },
];
const VIEWS = ['now', 'lanes', 'traffic', 'experts', 'machine', 'agent', 'decide', 'image', 'video', 'transcribe', 'ocr', 'library', 'logs', 'settings'];

const key = readFileSync(KEYFILE, 'utf8').trim();
const login = await fetch(`${BASE}/api/login`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key }),
});
if (!login.ok) { console.error(`login failed: HTTP ${login.status}`); process.exit(2); }
const cookie = (login.headers.get('set-cookie') || '').match(/cockpit=([^;]+)/)?.[1];
if (!cookie) { console.error('no session cookie'); process.exit(2); }

const chrome = spawn('/snap/bin/chromium', ['--headless=new', '--remote-debugging-port=0', '--no-first-run',
  '--disable-gpu', '--hide-scrollbars', '--window-size=500,1000', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const wsUrl = await new Promise((res, rej) => {
  let buf = ''; chrome.stderr.on('data', d => { buf += d; const m = buf.match(/DevTools listening on (ws:\S+)/); if (m) res(m[1]); });
  setTimeout(() => rej(new Error('no devtools url: ' + buf.slice(-300))), 20000);
});
const ws = new WebSocket(wsUrl); await new Promise(r => { ws.onopen = r; });
let id = 0; const pending = new Map(); const events = [];
ws.onmessage = e => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } else if (m.method) events.push(m);
};
const send = (method, params = {}, sessionId) => new Promise(r => {
  const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params, sessionId }));
});
const { result: { targetId } } = await send('Target.createTarget', { url: 'about:blank' });
const { result: { sessionId } } = await send('Target.attachToTarget', { targetId, flatten: true });
await send('Network.enable', {}, sessionId);
await send('Runtime.enable', {}, sessionId);
await send('Page.enable', {}, sessionId);
await send('Network.setCookie', { name: 'cockpit', value: cookie, url: BASE, httpOnly: true, sameSite: 'Strict' }, sessionId);

async function evalJs(expression) {
  const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }, sessionId);
  if (r.result?.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || 'eval threw');
  return r.result?.result?.value;
}

// A finger: a touch at the centre of an element brought on screen first.
const tapXY = async (x, y) => {
  await send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x, y, radiusX: 3, radiusY: 3, force: 1 }] }, sessionId);
  await sleep(40);
  await send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] }, sessionId);
};
const aim = sel => evalJs(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return null;
  e.scrollIntoView({block: 'center'}); const r = e.getBoundingClientRect(); if (!r.width || !r.height) return null;
  return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`);

// The audit runs in the page: one pass over the DOM per tab.
const AUDIT = `(() => {
  // the screen's width, not innerWidth alone: on a phone a page wider than the screen widens its layout viewport, innerWidth
  // with it, and the overflow measured against it read 0 (the OCR view's 464 px on a 393 px phone, found 2026-12-02)
  const vw = Math.min(window.innerWidth, Math.round(window.visualViewport ? window.visualViewport.width : window.innerWidth)), vh = window.innerHeight;
  const sel = el => {
    let s = el.tagName.toLowerCase();
    if (el.id) return s + '#' + el.id;
    if (el.className && typeof el.className === 'string') s += '.' + el.className.trim().split(/\\s+/).slice(0, 2).join('.');
    return s;
  };
  const scrollableX = el => {
    for (let p = el.parentElement; p; p = p.parentElement) {
      const o = getComputedStyle(p).overflowX;
      if (o === 'auto' || o === 'scroll' || o === 'hidden') return true;
    }
    return false;
  };
  const visible = el => {
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const all = [...document.querySelectorAll('body *')].filter(visible);
  const wide = [];
  for (const el of all) {
    const r = el.getBoundingClientRect();
    if (r.width > vw + 1 || r.right > vw + 1 || r.left < -1) {
      if (!scrollableX(el)) wide.push({ sel: sel(el), w: Math.round(r.width), left: Math.round(r.left), right: Math.round(r.right) });
    }
  }
  // Only text entry zooms iOS: a checkbox has a font size and no keyboard.
  const TYPED = ['text', 'search', 'url', 'tel', 'email', 'password', 'number', 'date', 'time', ''];
  const smallFonts = [...document.querySelectorAll('input, select, textarea')].filter(visible)
    .filter(el => el.tagName !== 'INPUT' || TYPED.includes((el.getAttribute('type') || '').toLowerCase()))
    .map(el => ({ sel: sel(el), px: parseFloat(getComputedStyle(el).fontSize) }))
    .filter(x => x.px < ${FONT_MIN} - 0.01);
  // The target is what a finger can hit, so a control wrapped in a label inherits
  // that label's box; an inline link inside a sentence is text, not a control.
  const target = el => {
    const lab = el.closest('label');
    const r = (lab && lab !== el ? lab : el).getBoundingClientRect();
    return { w: Math.round(r.width), h: Math.round(r.height) };
  };
  const taps = [...document.querySelectorAll('button, a[href], select, input:not([type=hidden]), [role=button], [tabindex]')]
    .filter(visible)
    .filter(el => !(el.tagName === 'A' && getComputedStyle(el).display === 'inline'))
    .map(el => ({ sel: sel(el), ...target(el) }))
    .filter(x => x.w < ${TAP_MIN} || x.h < ${TAP_MIN});
  // A pill is a radius of half the height or more. Around one line it is a chip; around text
  // that runs over two lines or more it puts that text against the curves (2026-10-17: the
  // engine actions menu). Under 52 px a pill holds two short lines beside its lamp, as the
  // header's serving pill does, and stays out of this.
  // Lines are the text boxes' tops, a few pixels apart counting as one; the defect is text that
  // comes nearer an end of the pill than 60 % of its radius, where the curve is.
  const textBoxes = el => { const out = []; const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    while (w.nextNode()) { if (!w.currentNode.textContent.trim()) continue; const rg = document.createRange(); rg.selectNodeContents(w.currentNode);
      out.push(...[...rg.getClientRects()].filter(q => q.width > 1)); }
    return out; };
  const linesOf = qs => { const tops = qs.map(q => q.top).sort((x, y) => x - y); let n = 0, last = -1e9;
    for (const t of tops) { if (t - last > 4) n++; last = t; } return n; };
  const pills = all.map(el => {
    const r = el.getBoundingClientRect(); if (r.height < 52 || !(el.innerText || '').trim()) return null;
    const rad = Math.min(parseFloat(getComputedStyle(el).borderTopLeftRadius) || 0, r.height / 2);
    if (rad < r.height / 2 - 1) return null;
    const qs = textBoxes(el); if (linesOf(qs) < 2) return null;
    const gap = Math.min(Math.min(...qs.map(q => q.left)) - r.left, r.right - Math.max(...qs.map(q => q.right)));
    return gap < 0.6 * rad ? { sel: sel(el), h: Math.round(r.height), gap: Math.round(gap), text: (el.innerText || '').trim().replace(/\\s+/g, ' ').slice(0, 40) } : null;
  }).filter(Boolean);
  // A row of choices that wraps must not leave its last choice alone on a second line,
  // squeezed to one side (2026-10-17: the 27B lane's four versions on a phone).
  const lone = [...document.querySelectorAll('[role=radiogroup]')].filter(visible).filter(g => {
    const opts = [...g.children].filter(visible); if (opts.length < 2) return false;
    const rows = new Map(); for (const o of opts) { const t = Math.round(o.getBoundingClientRect().top); rows.set(t, [...(rows.get(t) || []), o]); }
    if (rows.size < 2) return false;
    const last = [...rows.entries()].sort((x, y) => x[0] - y[0]).pop()[1];
    return last.length === 1 && last[0].getBoundingClientRect().width < g.getBoundingClientRect().width * 0.6;
  }).map(g => ({ sel: sel(g), label: g.getAttribute('aria-label') || '' }));
  const frame = document.querySelector('.agentframe');
  const fr = frame ? frame.getBoundingClientRect() : null;
  const agentmax = document.body.classList.contains('agentmax');
  const agentshut = !!document.querySelector('#ag-msg:not([hidden]) #ag-ways:not([hidden])');   // out of this address's reach: the view says why
  return JSON.stringify({
    vw, vh,
    docScrollW: document.documentElement.scrollWidth,
    bodyScrollW: document.body.scrollWidth,
    overflowX: document.documentElement.scrollWidth - vw,
    wide: wide.slice(0, 12), wideCount: wide.length,
    smallFonts: smallFonts.slice(0, 12), smallFontCount: smallFonts.length,
    taps: taps.slice(0, 12), tapCount: taps.length,
    pills: pills.slice(0, 12), pillCount: pills.length,
    lone: lone.slice(0, 12), loneCount: lone.length,
    frame: fr ? { top: Math.round(fr.top), h: Math.round(fr.height), bottom: Math.round(fr.bottom) } : null,
    agentmax, agentshut,
  });
})()`;

const report = [];
for (const d of DEVICES) {
  await send('Emulation.setDeviceMetricsOverride', {
    width: d.w, height: d.h, deviceScaleFactor: d.dpr, mobile: true,
  }, sessionId);
  await send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 }, sessionId);
  await send('Page.navigate', { url: BASE + '/#now' }, sessionId);
  await sleep(4500);
  // each device starts from the phone's default (fullscreen), not from a choice a previous
  // device's exit tap stored in this origin
  await evalJs("(() => { try { localStorage.removeItem('cockpit.agent.max'); } catch {} agentMaxChoice = null; return 1; })()");
  for (const tab of VIEWS) {
    // Switch the way a thumb does: out of the Agent's fullscreen, the menu button, then the
    // item. element.click() from script ignores what covers the item, and the drawer's own
    // veil covered every one of them while this check stayed green (2026-09-30).
    if (await evalJs("document.body.classList.contains('agentmax')")) {
      const ex = await aim('#ag-exit'); if (ex) { await tapXY(ex.x, ex.y); await sleep(400); }
    }
    if (await evalJs("getComputedStyle(document.getElementById('menubtn')).display !== 'none'")) {
      const m = await aim('#menubtn'); if (m) { await tapXY(m.x, m.y); await sleep(450); }
    }
    const it = await aim(`.rail .nav[data-view="${tab}"]`);
    if (it) await tapXY(it.x, it.y);
    await sleep(tab === 'agent' ? 2500 : 700);
    ok(`${d.name} ${tab}: a tap on the ${tab} item shows it`, it && await evalJs(`document.body.dataset.view === '${tab}'`),
      it ? await evalJs('document.body.dataset.view') : 'the item is not rendered');
    const a = JSON.parse(await evalJs(AUDIT));
    report.push({ device: d.name, tab, ...a });
    ok(`${d.name} ${tab}: no horizontal overflow`, a.overflowX <= 1, `document scrolls ${a.overflowX}px past ${a.vw}px`);
    ok(`${d.name} ${tab}: nothing pokes out of the screen`, a.wideCount === 0,
      a.wide.map(x => `${x.sel} w=${x.w} right=${x.right}`).join(' | '));
    ok(`${d.name} ${tab}: no control under ${FONT_MIN}px (iOS zoom on focus)`, a.smallFontCount === 0,
      a.smallFonts.map(x => `${x.sel} ${x.px}px`).join(' | '));
    ok(`${d.name} ${tab}: touch targets at least ${TAP_MIN}x${TAP_MIN}`, a.tapCount === 0,
      `${a.tapCount} small: ` + a.taps.map(x => `${x.sel} ${x.w}x${x.h}`).join(' | '));
    ok(`${d.name} ${tab}: no text block in a pill`, a.pillCount === 0,
      a.pills.map(x => `${x.sel} h=${x.h} gap=${x.gap} « ${x.text} »`).join(' | '));
    ok(`${d.name} ${tab}: no choice left alone on a wrapped row`, a.loneCount === 0,
      a.lone.map(x => `${x.sel} ${x.label}`).join(' | '));
    if (tab === 'agent') {
      const pct = a.frame ? `${a.frame.h}px of ${a.vh}px (${Math.round(100 * a.frame.h / a.vh)}%)` : 'no frame';
      if (a.agentshut) {
        // This cockpit was reached on an address the relay does not answer on, so the view
        // says what opens it. Covering that with fullscreen, or cutting it, is the failure here.
        ok(`${d.name} agent: the reason is shown whole, never under fullscreen`,
          !a.agentmax && a.frame && a.frame.h >= 190 && await evalJs("(() => { const f = document.getElementById('ag-frame'); return f.scrollHeight <= f.clientHeight + 1; })()"),
          `${pct}, fullscreen=${a.agentmax}`);
      } else {
        ok(`${d.name} agent: the opencode frame fits the viewport`,
          a.frame && a.frame.bottom <= a.vh + 2 && a.frame.h > 120,
          JSON.stringify(a.frame) + ` vh=${a.vh}`);
        // Fitting is not enough: a frame squeezed into a sliver under a tall head is
        // what this check exists to catch. A phone that can load the panel opens it
        // fullscreen, so the floor is the whole screen there.
        const floor = a.agentmax ? 0.98 : 0.55;
        ok(`${d.name} agent: the frame gets ${a.agentmax ? 'the whole screen' : 'most of the screen'}`,
          a.frame && a.frame.h >= a.vh * floor, `${pct}, fullscreen=${a.agentmax}`);
      }
    }
  }
  // The engine actions menu, opened the way a thumb does: five actions told in two or three
  // lines each, which were pills (2026-10-17).
  await evalJs("(() => { if (document.body.classList.contains('agentmax')) setAgentMax(false, false); showView('now'); return 1; })()");
  await sleep(300);
  const ab = await aim('#actbtn');
  if (ab) { await tapXY(ab.x, ab.y); await sleep(700); }
  const mn = JSON.parse(await evalJs(AUDIT));
  ok(`${d.name} engine actions: the menu opens`, ab && await evalJs("!document.getElementById('menu').hidden"), ab ? 'still hidden' : 'no #actbtn');
  ok(`${d.name} engine actions: no text block in a pill`, mn.pillCount === 0,
    mn.pills.map(x => `${x.sel} h=${x.h} gap=${x.gap} « ${x.text} »`).join(' | '));
  const mc = await aim('#menu-close'); if (mc) { await tapXY(mc.x, mc.y); await sleep(400); }
  // The inline frame, as a person who left fullscreen gets it on this phone: it was sized
  // on a guess of 150 px above it, and its composer sat below the fold (2026-09-30).
  await evalJs("(() => { if (document.body.classList.contains('agentmax')) setAgentMax(false, false); showView('now'); try { localStorage.setItem('cockpit.agent.max', '0'); } catch {} agentMaxChoice = null; return 1; })()");
  await sleep(300);
  if (await evalJs("getComputedStyle(document.getElementById('menubtn')).display !== 'none'")) {
    const m = await aim('#menubtn'); if (m) { await tapXY(m.x, m.y); await sleep(450); }
  }
  const ai = await aim('.rail .nav[data-view="agent"]'); if (ai) await tapXY(ai.x, ai.y);
  await sleep(2500);
  const inl = JSON.parse(await evalJs(AUDIT));
  if (inl.agentshut) ok(`${d.name} agent inline: the reason stays in place of the frame`, !inl.agentmax);
  else if (inl.frame && !inl.agentmax) {
    ok(`${d.name} agent inline: the opencode frame fits the viewport`,
      inl.frame.top >= 0 && inl.frame.bottom <= inl.vh + 2, JSON.stringify(inl.frame) + ` vh=${inl.vh}`);
    ok(`${d.name} agent inline: the frame gets most of the screen`, inl.frame.h >= inl.vh * 0.55,
      `${inl.frame.h}px of ${inl.vh}px`);
  } else {
    ok(`${d.name} agent inline: the frame is shown inline`, false, JSON.stringify({ frame: inl.frame, max: inl.agentmax }));
  }
  await evalJs("(() => { try { localStorage.removeItem('cockpit.agent.max'); } catch {} agentMaxChoice = null; return 1; })()");
}

try { ws.close(); } catch {}
chrome.kill('SIGTERM');

const pass = checks.filter(c => c.ok).length;
const fails = checks.filter(c => !c.ok);
for (const c of checks) if (!c.ok) console.log(`  ECHEC ${c.name}\n        ${c.detail}`);
if (process.env.MOBILE_VERBOSE === '1') console.log(JSON.stringify(report, null, 1));
console.log(`\n${pass}/${checks.length} checks passed on ${DEVICES.length} iPhone viewports x ${VIEWS.length} views`);
process.exit(fails.length ? 1 : 0);
