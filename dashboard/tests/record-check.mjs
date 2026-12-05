// The Transcription view's microphone, in a real browser. The page re-encodes what MediaRecorder
// gives (webm) as the WAV the lane reads, with three browser APIs the node tests can only fake: a
// fake with a method the browsers do not have (OfflineAudioContext.render) kept the tests green over
// a button that failed at every recording, from v1.54.0 to v1.59.0 (found 2026-11-30).
//
//   node dashboard/tests/record-check.mjs
//
// It OWNS its cockpit, like resilience-check.mjs: a dry-run instance on loopback with a key of its
// own, every engine and lane address closed, and a PATH whose box commands answer nothing. The
// microphone is the browser's own fake device (a beep a second): no sound card, no permission asked.
import { spawn } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, chmodSync, existsSync, rmSync } from 'node:fs';
import { randomBytes } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { portOf } from './localports.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const COCKPIT = join(HERE, '..', 'cockpit.py');
const CHROME = process.env.CHROME || ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  '/snap/bin/chromium'].find(existsSync);
const checks = [];
const ok = (name, cond, detail = '') => { checks.push({ name, ok: !!cond, detail: String(detail).slice(0, 400) }); };
const sleep = ms => new Promise(r => setTimeout(r, ms));

const root = mkdtempSync(join(tmpdir(), 'cockpit-record-'));
let server = null, chrome = null;
// process.exit() skips every finally (touch-check.mjs says why each of these lines is here)
process.on('exit', () => {
  try { if (chrome && chrome.exitCode === null && chrome.signalCode === null) chrome.kill('SIGKILL'); } catch { /* gone */ }
  try { if (server && server.exitCode === null && server.signalCode === null) process.kill(-server.pid, 'SIGTERM'); } catch { /* gone */ }
  rmSync(root, { recursive: true, force: true });
});
process.on('SIGINT', () => process.exit(130));
process.on('SIGTERM', () => process.exit(143));
const cfgDir = join(root, 'config');
const fence = join(root, 'bin');
mkdirSync(cfgDir); mkdirSync(fence);
const key = randomBytes(24).toString('hex');
writeFileSync(join(cfgDir, 'api-key'), key + '\n', { mode: 0o600 });
for (const cmd of ['docker', 'systemctl', 'journalctl', 'nvidia-smi', 'sudo', 'git', 'curl', 'tailscale', 'opencode']) {
  writeFileSync(join(fence, cmd), '#!/bin/sh\nexit 1\n'); chmodSync(join(fence, cmd), 0o755);
}
const CLOSED = 'http://127.0.0.1:1';

const gone = child => (!child || child.exitCode !== null || child.signalCode !== null) ? null
  : Promise.race([new Promise(r => child.once('exit', r)), sleep(5000)]);
try {
  server = spawn('python3', [COCKPIT], {
    env: { ...process.env, COCKPIT_DRY_RUN: '1', COCKPIT_PORT: '0', COCKPIT_CONFIG_DIR: cfgDir,
           COCKPIT_BIND: '127.0.0.1', COCKPIT_AGENT_PORT: '0', COCKPIT_AUTOHEAL: '0', COCKPIT_AUTOFIT: '0',
           COCKPIT_UPDATE_CHECK: '0', COCKPIT_ENGINE: CLOSED, COCKPIT_PROXY: CLOSED, COCKPIT_IMAGE: CLOSED, COCKPIT_IMAGE_H3: CLOSED, COCKPIT_VIDEO: CLOSED, COCKPIT_TRANSCRIBE: CLOSED,
           HOME: root, PATH: `${fence}:${process.env.PATH}` },
    stdio: ['ignore', 'ignore', 'ignore'], detached: true,
  });
  const BASE = `http://127.0.0.1:${await portOf(server)}`;
  const t0 = Date.now();
  for (;;) {
    let up = false;
    try { up = (await fetch(`${BASE}/api/health`, { signal: AbortSignal.timeout(1500) })).ok; } catch { up = false; }
    if (up) break;
    if (Date.now() - t0 > 25000) { console.error('the spawned cockpit never became healthy'); process.exit(2); }
    await sleep(300);
  }
  const login = await fetch(`${BASE}/api/login`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key }) });
  const cookie = (login.headers.get('set-cookie') || '').match(/cockpit=([^;]+)/)?.[1];
  if (!cookie) { console.error(`login failed: HTTP ${login.status}`); process.exit(2); }
  if (!CHROME) { console.error('no browser: set CHROME to a Chromium or Chrome binary'); process.exit(2); }

  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-pipe', '--no-first-run', '--disable-gpu',
    '--no-sandbox', `--user-data-dir=${join(root, 'chrome')}`, '--hide-scrollbars', '--window-size=1200,900',
    '--disable-background-networking', '--disable-component-update', '--disable-sync', '--disable-extensions',
    '--disable-default-apps', '--no-default-browser-check', '--disable-domain-reliability', '--no-pings',
    '--disable-client-side-phishing-detection', '--disable-features=OptimizationHints,Translate,MediaRouter',
    // a locked desktop keyring holds the first cookie for 25 s (the reference box, 2026-11-30)
    '--password-store=basic',
    // the browser's own fake microphone, allowed without a prompt
    '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
    '--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1', 'about:blank'], { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] });
  let id = 0; const pending = new Map(); const events = []; let inbox = '';
  chrome.stdio[4].on('data', d => {
    inbox += d.toString(); let cut;
    while ((cut = inbox.indexOf('\0')) >= 0) {
      const m = JSON.parse(inbox.slice(0, cut)); inbox = inbox.slice(cut + 1);
      if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } else if (m.method) events.push(m);
    }
  });
  const send = (method, params = {}, sessionId) => new Promise(r => { const i = ++id; pending.set(i, r); chrome.stdio[3].write(JSON.stringify({ id: i, method, params, sessionId }) + '\0'); });
  const { result: { targetId } } = await send('Target.createTarget', { url: 'about:blank' });
  const { result: { sessionId } } = await send('Target.attachToTarget', { targetId, flatten: true });
  const cdp = (m, p = {}) => send(m, p, sessionId);
  await cdp('Runtime.enable'); await cdp('Page.enable'); await cdp('Network.enable');
  await cdp('Network.setCookie', { name: 'cockpit', value: cookie, url: BASE, httpOnly: true, sameSite: 'Strict' });
  const evalJs = async expression => {
    const r = await cdp('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.result?.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || 'eval threw');
    return r.result.result.value;
  };
  const waitFor = async (expression, ms = 8000) => {
    const t = Date.now();
    for (;;) {
      try { if (await evalJs(expression)) return true; } catch { /* navigating */ }
      if (Date.now() - t > ms) return false;
      await sleep(100);
    }
  };
  // what the page said, whole: a toast is gone after a few seconds, before a wait that fails ends
  const toasts = () => evalJs("window.__said.join(' | ')");
  const click = async sel => {
    const at = await evalJs(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return null;
      e.scrollIntoView({block: 'center'}); const r = e.getBoundingClientRect(); return r.width ? {x: r.x + r.width / 2, y: r.y + r.height / 2} : null; })()`);
    if (!at) return false;
    for (const type of ['mouseMoved', 'mousePressed', 'mouseReleased'])
      await cdp('Input.dispatchMouseEvent', { type, x: at.x, y: at.y, button: type === 'mouseMoved' ? 'none' : 'left', clickCount: 1 });
    return true;
  };

  // a click where the button was when measured: a page that grows above it meanwhile moves it, and the click is lost (GitHub's
  // runner, 2026-11-30). Measured and clicked again until what it does shows, as a person who sees nothing does.
  const clickUntil = async (sel, done, tries = 5) => {
    for (let i = 0; i < tries; i++) if (await click(sel) && await waitFor(done, 3000)) return true;
    return false;
  };

  // every microphone the page is given and how often it asked; while window.__held is a list, the browser's question stays open
  await cdp('Page.addScriptToEvaluateOnNewDocument', { source: `window.__mics = []; window.__asked = 0; window.__held = null;
    const md = navigator.mediaDevices;
    if (md) { const give = md.getUserMedia.bind(md);
      md.getUserMedia = async want => { window.__asked++; if (window.__held) await new Promise(r => window.__held.push(r));
        const mic = await give(want); window.__mics.push(mic); return mic; }; }` });
  await cdp('Page.navigate', { url: BASE + '/#transcribe' });
  ok('the Transcription view loads', await waitFor("typeof wireTranscribe === 'function' && document.body.dataset.view === 'transcribe'", 20000));
  await evalJs("(window.__said = [], (t => { window.toast = (...a) => { __said.push(a[0]); return t(...a); }; })(toast), true)");
  ok('its microphone button is offered on a loopback address', await waitFor("!document.getElementById('tcr-rec').disabled"),
     await evalJs("document.getElementById('tcr-rec-note').textContent"));
  ok('a click on it records', await clickUntil('#tcr-rec', '!!TRS.recording'), await toasts());
  await sleep(2200);
  ok('a click on Stop ends in a file ready to send', await clickUntil('#tcr-rec-stop', '!!TRS.audio'), await toasts());
  // what the lane reads: RIFF/WAVE, PCM 16 bits, one channel, 16 kHz, and the sound that was recorded in it
  const wav = JSON.parse(await evalJs(`(() => { if (!TRS.audio) return '{}';
    // decoded by hand: the page's own policy (connect-src) refuses a fetch of a data URL
    const buf = Uint8Array.from(atob(TRS.audio.dataUrl.split(',')[1]), c => c.charCodeAt(0)).buffer, v = new DataView(buf);
    const tag = o => String.fromCharCode(...new Uint8Array(buf, o, 4));
    let peak = 0; for (let o = 44; o + 1 < buf.byteLength; o += 2) peak = Math.max(peak, Math.abs(v.getInt16(o, true)));
    return JSON.stringify({riff: tag(0), wave: tag(8), format: v.getUint16(20, true), channels: v.getUint16(22, true), rate: v.getUint32(24, true),
      bits: v.getUint16(34, true), seconds: (buf.byteLength - 44) / 32000, peak, name: TRS.audio.name, type: TRS.audio.type, said: TRS.audio.duration}); })()`));
  ok('that file is a WAV the lane reads: PCM 16 bits, mono, 16 kHz', wav.riff === 'RIFF' && wav.wave === 'WAVE' && wav.format === 1
     && wav.channels === 1 && wav.rate === 16000 && wav.bits === 16 && wav.type === 'audio/wav' && /\.wav$/.test(wav.name || ''), JSON.stringify(wav));
  ok('it holds what was recorded: its length, and its sound', wav.seconds > 1 && wav.seconds < 8 && Math.abs(wav.seconds - wav.said) < 0.1 && wav.peak > 500, JSON.stringify(wav));
  const said = await toasts();
  ok('and the page says so', /^Recorded \d+ s as WAV/.test(said), said);
  // the next one works too: the decode context of the first is closed, and the buttons are back
  ok('a second recording works as the first', await evalJs('(TRS.audio = null, trSync(), true)') && await clickUntil('#tcr-rec', '!!TRS.recording')
     && (await sleep(1200), await clickUntil('#tcr-rec-stop', '!!TRS.audio')), await toasts());
  const open = () => evalJs("__mics.filter(m => m.getTracks().some(t => t.readyState === 'live')).length");
  const given = await evalJs('__mics.length');
  ok('Stop closed every microphone it was given', given >= 2 && await open() === 0, `${given} given, ${await open()} still open`);
  // a person takes their time to answer, and a click meanwhile opened a microphone Stop never closed
  await evalJs('(TRS.audio = null, trSync(), __mics.length = 0, window.__asked = 0, window.__held = [], true)');
  const twice = await clickUntil('#tcr-rec', '__asked >= 1') && await clickUntil('#tcr-rec', '__asked >= 2');
  await evalJs('(window.__held.splice(0).forEach(r => r()), window.__held = null, true)');
  const records = await waitFor('!!TRS.recording && __mics.length >= 2', 8000);
  const whileOn = await open();
  await sleep(1200);                          // something to encode
  const stopped = await clickUntil('#tcr-rec-stop', '!!TRS.audio');
  ok('two clicks while the browser asks: it asked twice, one microphone is open, and Stop closes it',
     twice && records && whileOn === 1 && stopped && await open() === 0,
     `asked twice ${twice}, ${whileOn} open while it records, ${await open()} after Stop`);
  const errors = events.filter(m => m.method === 'Runtime.exceptionThrown').map(m => m.params.exceptionDetails?.exception?.description || m.params.exceptionDetails?.text);
  ok('no page exception under any of it', errors.length === 0, errors.slice(0, 3).join(' | '));
} finally {
  const browser = gone(chrome);
  try { if (chrome) chrome.kill('SIGTERM'); } catch { /* gone */ }
  await browser;
  const cockpit = gone(server);
  try { if (server) process.kill(-server.pid, 'SIGTERM'); } catch { try { server.kill('SIGTERM'); } catch { /* gone */ } }
  await cockpit;
}

const failed = checks.filter(c => !c.ok);
for (const c of checks) console.log(`  ${c.ok ? 'ok  ' : 'FAIL'} ${c.name}${c.ok || !c.detail ? '' : '  <- ' + c.detail}`);
console.log(`\n${checks.length - failed.length}/${checks.length} checks passed`);
process.exit(failed.length ? 1 : 0);
