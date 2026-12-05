// Stability check: nothing on the page moves because a value, a state or a duration changed. Hasan, 2026-11-30: "il y a des
// textes qui changent et font changer la taille des éléments [...] ça bouge et ça fait cheap". A headless Chromium is fed
// the life of a box, snapshot after snapshot (every reading at both ends of its range, a Load and each stage of its boot, a
// lane that serves 0 then 1,248 requests, the longest names, notices that come and go, a failure, a stop), and after each one
// the boxes of the head, what serves, the notices' line, the vitals, the pool, the bays, the cards and the panels are read:
// none may have moved or changed size by more than half a pixel since the first. On the page before it, what serves changed
// its width by 161 px, a job moved the pool's gauge by 276, a banner pushed every card by 122 to 418 px.
//
//   node dashboard/tests/stability-check.mjs
//
// It OWNS its cockpit, like touch-check.mjs: a dry-run instance on loopback with a key of its own, its engine, proxy and
// image lane on a closed port, and a PATH whose box commands answer nothing; the page's own stream is muted, so the
// snapshots are the only thing that changes it. It runs in CI, over a pipe, with the browser CHROME names.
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
const ok = (name, cond, detail = '') => { checks.push({ name, ok: !!cond, detail: String(detail).slice(0, 700) }); };
const sleep = ms => new Promise(r => setTimeout(r, ms));

const WIDTHS = [[1920, 1080], [1366, 768], [1200, 800], [393, 852]];
const THEMES = ['indigo', 'graphite', 'paper'];
const VIEWS = ['now', 'lanes', 'traffic', 'machine', 'settings', 'logs'];

// ── in the page: the snapshots, and the boxes ────────────────────────────────
const PAGE = `window.__story = () => {
  const G = 1024 ** 3, now = () => Date.now() / 1000, STAGES = ALL_STAGES;
  const eng = u => ({state: 'stopped', model: 'RadixArk/Qwen3.8-27B-NVFP4', target: LANE_TARGETS[u][0], stage_done: [], stages: STAGES, detail: '', boots: [211, 213], eta: 212,
    pools: {n: 2, last: 895151, min: 882060, max: 907661, spread_pct: 2.8}, elapsed: null});
  const s = {
    config: {version: '1.59.1', dry_run: false, usable_frac: .92, periods: {}, repo_dir: '/home/u/alzeo'},
    units: {units: Object.fromEntries(LANE_UNITS.concat(PROXY_UNIT).map(u => [u, {active: u === PROXY_UNIT ? 'active' : 'inactive', enabled: 'disabled'}]))},
    engine_table: {table: Object.fromEntries(LANE_UNITS.map(u => [u, {engine: 'SGLang', version: '0.5.22', label: 'SGLang 0.5.22', reports: '0.5.22'}]))},
    lifecycle: {engines: Object.fromEntries(LANE_UNITS.map(u => [u, eng(u)])), events: [], blocked: {}, pool_guard: {enabled: true, threshold: .9}},
    machine: {mem: {MemTotal: 121.6 * G, MemAvailable: 114 * G, Cached: 40 * G, SwapTotal: 32 * G, SwapFree: 32 * G}, cpu_pct: {cpu: 12, cpu0: 4, cpu1: 90},
      load: [1.2, 1, 1], disks: {home: {total: 915 * G, free: 127 * G}, docker: {total: 915 * G, free: 127 * G}}, box: {cls: '128', name: 'ASUS Ascent GX10'}},
    gpu: {power_w: 34.2, temp_c: 61, use_pct: 7, procs: [], driver: '615.71.09', kernel: '6.17.0-1032-nvidia', clock: {mhz: 2411, nvidia_smi: true, kept: 'none', set: null, error: null}},
    kernel: {nvrm_oom_1h: 0, nvrm_last: null}, engine_fast: {load: null, mem_floor: {gib: 3, aborts: 0}}, engine_info: {info: {}, served_target: null},
    job: {current: null, recent: []}, update: {installed: 'v1.59.1', latest: 'v1.59.1', conformity: {release: 'v1.59.1', items: []}}, pending: {}, pending_targets: {},
    feed: {rows: []}, decode: {lane: null}, metrics: {lane: null}, canary: {fails: 0, skipped: true, why: 'no text engine is ready'}, containers: {containers: {}},
    api: {known: true, port: 30001, bind: '0.0.0.0', key_file: '/home/u/.config/qwen38/api-key', addresses: [{iface: 'tailscale0', addr: '100.64.0.7'}], transcribe: {installed: true, base: 'http://127.0.0.1:30036', port: 30036}},
    speech: {installed: true, active: 'inactive', boot: false, port: 30024, host: '127.0.0.1', recognizer: 'qwen3-asr-1.7b', voice: 'af_heart'},
    repo: {head: 'abc def', branch: 'stable', tag: 'v1.59.1', dirty: false, proxy: {version: 'v6.62', same_as_repo: true}}, agent: {enabled: true, relay: {}, server: {}},
    opencode: {enabled: true, launcher: {present: true, ours: true, cap: 32000}, real: {present: true, default: 'qwen38/qwen3.8-27b', limits: {}}, follows: true, why: 'no engine serving right now', fit: null},
    reqguard: {state: 'ok', verdict: 'no abandoned request in this window', guard: {version: '6.62'}, zombies: {}, window: '10m'}, lanes_ready: {}, lanes_startable: {}, transcribe: {serving: false}, pair: {boxes: {}}};
  const out = [], step = (name, f) => { if (f) f(); out.push([name, structuredClone(s)]); };
  const L = s.lifecycle.engines, M = s.machine, ev = m => s.lifecycle.events.push({ts: now(), kind: 'state', msg: m});
  step('nothing serves');
  // every reading, at both ends of its range and unread
  const read = (cpu, load, w, deg, use, mhz, free, swap, oom, procs) => () => { M.cpu_pct.cpu = cpu; M.load = [load, load, load]; M.disks.home.free = free * G; M.mem.SwapFree = (32 - swap) * G;
    Object.assign(s.gpu, {power_w: w, temp_c: deg, use_pct: use, procs}); s.gpu.clock.mhz = mhz; s.kernel.nvrm_oom_1h = oom; s.kernel.nvrm_last = oom ? '2026-11-30T23:59:59Z' : null; };
  step('readings: low', read(0, 0.02, 4, 9, 0, 9, 1, 0, 0, []));
  for (const p of [1, 9, 10, 55, 99, 100]) step('readings: ' + p + ' %', read(p, p / 2, p * 1.3, p, p, [208, 999, 1000, 2100, 2411, 3003][[1, 9, 10, 55, 99, 100].indexOf(p)], p * 9, p / 4, p * 12, [{pid: 1, name: 'x', mem: p * 900 + ' MiB'}]));
  step('readings: unread', read(null, 0, null, null, null, null, 127, 0, null, null));
  step('readings: back', read(12, 1.2, 34.2, 61, 7, 2411, 127, 0, 0, []));
  step('memory: 0.4 to 121 GiB', () => { M.mem.MemAvailable = 0.4 * G; M.mem.Cached = 0.2 * G; });
  step('memory: back', () => { M.mem.MemAvailable = 114 * G; M.mem.Cached = 40 * G; });
  // a Load: its jobs, then its boot, stage by stage
  const job = (id, action, params, elapsed, lines) => ({id, action, params, status: 'running', started: now() - elapsed, elapsed, lines, argv: ['bash', 'x']});
  step('job: switch', () => { s.job.current = job('a', 'switch', {target: 'stock'}, 1, []); });
  step('job: a long line', () => { s.job.current = job('a', 'switch', {target: 'flash-unsloth-iq3'}, 3722, ['model-00007-of-00031.safetensors:  43%|####3     | 2.11G/4.93G [00:31<00:41, 68.2MB/s] of 135.9 GB in all']); });
  step('job over', () => { s.job.current = null; });
  const U = U27, boot = (state, done, elapsed, detail, more) => () => { s.units.units[U].active = 'active'; Object.assign(L[U], {state, stage_done: STAGES.slice(0, done), elapsed, detail, held: null, overdue: false}, more || {}); ev('sglang: to ' + state); };
  step('starting', boot('starting', 0, 1, ''));
  for (const p of [0, 3, 41, 100]) step('weights ' + p + ' %', () => { boot('loading-weights', 1, 10 + p, p + '% of 22 shards read')(); M.mem.MemAvailable = (114 - p * .9) * G; s.gpu.procs = [{pid: 4, name: 'sglang', mem: 930 * p + ' MiB'}]; });
  step('draft', boot('loading-draft', 2, 121, ''));
  step('KV pool', boot('allocating-kv', 3, 130, ''));
  step('graphs', boot('capturing-graphs', 4, 141, 'capturing CUDA graphs (bs=128), 17 of 52'));
  step('a long wait', boot('capturing-graphs', 4, 3599, 'capturing CUDA graphs (bs=128), 51 of 52', {overdue: true}));
  step('held', boot('starting', 0, 75, '', {held: 'what is left of an engine still holds 16 GiB of GPU memory: 1756018 sglang::stuck 16578 MiB'}));
  // a start the cockpit watches: as usual, longer than usual, barely moving, with what it did and why
  const W = over => Object.assign({level: 'normal', still_s: null, line: '[2026-11-29 02:34:53 PID135] Found local HF snapshot for thinkingmachines/Inkling-2-Mini at /root/.cache/huggingface/hub', line_age: 14, line_least: false,
    taken: 20e9, took: 90e9, read: 7.2e9, size: 20.4e9, read_rate: 155e6, mem_rate: 168e6, gpu_w: 14, gpu_use: 2, causes: [], todo: [], pace_s: null}, over || {});
  const usual = {usual: {s: 232, n: 5, long: 290}};
  step('a start as usual', boot('loading-weights', 1, 60, '', {...usual, watch: W()}));
  step('longer than usual', boot('loading-weights', 1, 420, '', {...usual, watch: W({level: 'long'})}));
  step('barely moving', () => { boot('loading-weights', 1, 453, '', {...usual, watch: W({level: 'still', still_s: 396, read: 4096, read_rate: 0, mem_rate: 3.1e6, gpu_w: 5, gpu_use: 1, line_age: 396, pace_s: 6580,
      causes: ["The GPU's clock is held at 942 MHz of 3,003, 5 W, while this lane loads; the driver says what limits it: reliability policy (0x400).", 'The NVIDIA driver is 615.71.09; this lane last started under 580.178.04, on 2026-11-24.'],
      todo: ['Read its journal, then stop it: nothing of a start is kept, and a stop costs only this one.']})})(); s.gpu.held = {mhz: 942, max_mhz: 3003, limits: ['reliability policy (0x400)']}; });
  step('as usual again', () => { boot('loading-weights', 1, 60, '', {...usual, watch: W()})(); delete s.gpu.held; });
  step('the start before was cut', () => { L[U].cut = 'ended after 6 min 37, barely moving for 6 min 36 (2026-11-29 02:41)'; delete L[U].watch; delete L[U].usual; });
  step('warming up', boot('warming-up', 5, 200, ''));
  step('ready', () => { boot('ready', 6, 213, 'ready')(); s.engine_info = {served_target: 'stock', prompt_ceiling_tokens: 0, info: {served_model_name: 'qwen3.8-27b', model_path: 'RadixArk/Qwen3.8-27B-NVFP4', revision: 'a'.repeat(40),
      context_length: 1010000, max_total_num_tokens: 895151, max_running_requests: 8, version: '0.5.22', quantization: 'modelopt_fp4', speculative_algorithm: 'DFLASH2', speculative_num_steps: 3, speculative_num_draft_tokens: 12}};
    s.containers = {containers: {'qwen38-sglang': {image: 'lmsysorg/sglang@sha256:' + 'e'.repeat(64)}}}; s.canary = {fails: 0, last_ok: now(), latency: 1.4}; });
  const load = (n, w, used, d, m) => () => { s.engine_fast.load = [{num_reqs: n + w, num_waiting_reqs: w, num_tokens: used, num_used_tokens: used}]; s.decode = {lane: 'qwen38-sglang', decode: d, usage: {tokens: 0}}; s.metrics = Object.assign({lane: 'qwen38-sglang', requests: 0, watched_s: 300}, m || {}); };
  step('0 requests', load(0, 0, 0, null));
  step('1 request, 3.2 tok/s', () => { load(1, 0, 14000, {accept_len: 1.02, token_usage: .016}, {requests: 1, decode_tps: 3.2, throughput_tps: 3.2, generated_tokens: 12, ttft_s: .04, reuse: 0, prompt_tokens: 9, acc_len: 1.02, idle_share: .99, running_max: 1})(); L[U].elapsed = 59; });
  step('1,248 requests, 3,912 tok/s', () => { load(1248, 37, 889001, {accept_len: 11.97, token_usage: .993}, {requests: 124801, decode_tps: 112.4, throughput_tps: 3912.6, generated_tokens: 1173780, ttft_s: 138.4, queue_s: 61.2, prefill_tps: 21078, reuse: .991, prompt_tokens: 98123004, acc_len: 11.97, idle_share: 0, pool_max: 1, running_max: 1248, queued_max: 37, aborted: 1204})(); L[U].elapsed = 349199; });
  step('a long prompt', () => { load(1, 0, 400000, null)(); s.engine_fast.prompt = {share: .412, tokens: 494089, elapsed: 512, left_min_s: 730}; });
  step('idle', () => { load(0, 0, 120, null)(); s.engine_fast.prompt = null; });
  // what a box is told, and told no longer
  step('a notice', () => { Object.assign(s.update, {behind: true, latest: 'v1.60.0'}); });
  step('four notices', () => { s.update.stale_code = ['static/js/base.js']; s.pending = {[UFLASH]: ['its checkpoint (about 136 GB)']}; s.update.conformity.items = [{group: 'moves', knob: 'ENGINE_BIND', value: '0.0.0.0', recommended: '127.0.0.1', old: 'v1.17.0'}]; });
  step('no notice', () => { Object.assign(s.update, {behind: false, stale_code: [], conformity: {release: 'v1.59.1', items: []}}); s.pending = {}; });
  step('degraded', () => { L[U].state = 'degraded'; });
  step('wedged', () => { L[U].state = 'wedged'; });
  step('stopping', () => { Object.assign(L[U], {state: 'stopping', state_elapsed: 0}); });
  step('stopping, long', () => { L[U].state_elapsed = 95; });
  step('failed', () => { s.units.units[U].active = 'failed'; Object.assign(L[U], {state: 'failed', elapsed: null}); s.engine_fast.load = null; s.engine_info = {info: {}, served_target: null}; s.containers = {containers: {}}; s.decode = {lane: null}; s.metrics = {lane: null}; M.mem.MemAvailable = 112 * G; s.gpu.procs = []; });
  step('a file is missing', () => { L[U].lacks = '/home/u/.cache/huggingface/hub/models--RadixArk--Qwen3.8-27B-NVFP4/snapshots/b9ce18a6887e18c089fdea8509a33e63429a3300/model.safetensors.index.json is missing'; });
  step('restarting', () => Object.assign(L[U], {lacks: null, restarting: true, restarts: 12}));
  step('stopped', () => { s.units.units[U].active = 'inactive'; Object.assign(L[U], {state: 'stopped', restarting: false, elapsed: null, stage_done: [], detail: ''}); });
  // every lane in turn, the longest names among them
  for (const u of LANE_UNITS) for (const t of LANE_TARGETS[u]) step('serves: ' + t, () => { LANE_UNITS.forEach(x => { L[x].state = 'stopped'; L[x].elapsed = null; s.units.units[x].active = 'inactive'; });
    s.units.units[u].active = 'active'; Object.assign(L[u], {state: 'ready', elapsed: 4021, target: t, served_target: t});
    s.engine_info = {served_target: t, info: {served_model_name: t, model_path: 'x/' + t, version: '0.5.22', max_total_num_tokens: 1048576, context_length: 1048576}}; });
  step('nothing serves again', () => LANE_UNITS.forEach(x => { L[x].state = 'stopped'; L[x].elapsed = null; s.units.units[x].active = 'inactive'; }));
  return out;
};
window.__put = f => { const t = Date.now() / 1000; apply(Object.fromEntries(Object.entries(f).map(([k, d]) => [k, {data: structuredClone(d), ts: t}]))); setConn(true, 'live'); };
// the boxes a person sees as things: never a run of text inside one
window.__boxes = () => { const o = {}, add = (name, e) => { const r = e.getBoundingClientRect(); o[name] = r.width < .5 && r.height < .5 ? null : [r.left + scrollX, r.top + scrollY, r.width, r.height]; };
  const all = (sel, name) => document.querySelectorAll(sel).forEach((e, i) => add(name + (e.id ? ' #' + e.id : ' ' + i), e));
  all('#spine', 'head'); all('#spine > :not(.dry):not(.sr):not(.beam)', 'head'); all('#spine .spine-right > :not(#jobpip)', 'head'); all('.rail .nav', 'rail'); all('#notices > button, #banners:not([hidden])', 'notices');
  const v = '.view.active ';
  all(v + '.vhead', 'view head'); all(v + '.vital', 'tile'); all(v + '.vital-glyph', 'gauge'); all(v + '.pool-card', 'pool'); all(v + '.pool-top > *', 'pool part'); all(v + '.reservoir', 'pool gauge');
  all(v + '.pool-legend', 'pool legend'); all(v + '.bay', 'bay'); all(v + '.bay h3', 'bay name'); all(v + '.panel', 'panel'); all(v + '.panel > header', 'panel head'); all(v + '.lane-panel .btn-row', 'lane actions');
  all(v + '.lane-panel .facts.main', 'lane facts'); all(v + '.readout', 'readout'); all(v + 'canvas', 'curve'); return o; };
window.__run = async frames => {
  const story = window.__story(), bad = {}, d = {}; window.__shift = 0;
  window.__put(story[0][1]); window.__put(story[0][1]); await new Promise(r => setTimeout(r, 350)); window.__put(story[0][1]);
  const first = window.__boxes(); window.__shift = 0;
  for (const [name, f] of story.slice(1)) {
    window.__put(f); if (frames) await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    const b = window.__boxes();
    for (const k of Object.keys(first)) { const a = first[k], c = b[k]; if (!a && !c) continue;
      const far = !a || !c ? 9999 : Math.max(...a.map((x, i) => Math.abs(x - c[i])));
      if (far > .5 && far > (d[k] || 0)) { d[k] = far; bad[k] = name; } } }
  const worst = Object.keys(d).sort((x, y) => d[y] - d[x]);
  return {n: Object.keys(first).length, steps: story.length, moved: worst.length, worst: worst.slice(0, 6).map(k => k + ' ' + (d[k] > 9000 ? 'comes or goes' : d[k].toFixed(1) + ' px') + ' at "' + bad[k] + '"'), shift: Math.round(window.__shift * 1e4) / 1e4};
};`;
const MUTE = `(() => { const of = window.fetch.bind(window); window.fetch = (u, o) => String(u) === '/api/state' ? new Promise(() => {}) : of(u, o);
  window.EventSource = class { close(){} }; window.__shift = 0;
  try { new PerformanceObserver(l => l.getEntries().forEach(e => { window.__shift += e.value; })).observe({ type: 'layout-shift', buffered: true }); } catch { /* no such entry here */ } })();`;

const root = mkdtempSync(join(tmpdir(), 'cockpit-stability-'));
let server = null, chrome = null;
process.on('exit', () => {
  try { if (chrome && chrome.exitCode === null && chrome.signalCode === null) chrome.kill('SIGKILL'); } catch { /* gone */ }
  try { if (server && server.exitCode === null && server.signalCode === null) process.kill(-server.pid, 'SIGTERM'); } catch { /* gone */ }
  rmSync(root, { recursive: true, force: true });
});
process.on('SIGINT', () => process.exit(130));
process.on('SIGTERM', () => process.exit(143));
const cfgDir = join(root, 'config'), fence = join(root, 'bin');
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
  const BASE = `http://127.0.0.1:${await portOf(server)}`, t0 = Date.now();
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
    '--no-sandbox', `--user-data-dir=${join(root, 'chrome')}`, '--hide-scrollbars', '--window-size=1400,900', '--password-store=basic',
    '--disable-background-networking', '--disable-component-update', '--disable-sync', '--disable-extensions',
    '--disable-default-apps', '--no-default-browser-check', '--disable-domain-reliability', '--no-pings',
    '--disable-client-side-phishing-detection', '--disable-features=OptimizationHints,Translate,MediaRouter',
    '--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1', 'about:blank'], { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] });
  let id = 0; const pending = new Map(), events = []; let inbox = '';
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
  await cdp('Page.addScriptToEvaluateOnNewDocument', { source: MUTE });
  // the boxes are read where they end: what moves on purpose (a curve, a bar) is at its place at once
  await cdp('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
  const evalJs = async expression => {
    const r = await cdp('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.result?.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || 'eval threw');
    return r.result.result.value;
  };
  for (const [w, h] of WIDTHS) {
    const phone = w < 700;
    await cdp('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: phone ? 2 : 1, mobile: phone });
    await cdp('Emulation.setTouchEmulationEnabled', { enabled: phone, maxTouchPoints: phone ? 5 : 0 });
    await cdp('Page.navigate', { url: BASE + '/#now' });
    for (let i = 0; i < 100; i++) { try { if (await evalJs("document.readyState === 'complete' && typeof apply === 'function' && typeof startTransport === 'function'")) break; } catch { /* navigating */ } await sleep(100); }
    await evalJs(PAGE + '\ndocument.fonts.ready.then(() => 1)');
    for (const theme of THEMES) for (const view of VIEWS) {
      if (theme !== 'indigo' && !['now', 'lanes'].includes(view)) continue;   // the other views share their parts with these two
      await evalJs(`(applyTheme('${theme}', false), showView('${view}'), window.scrollTo(0, 0), 1)`);
      const r = await evalJs(`window.__run(${theme === 'indigo'})`);
      ok(`${w} px, ${theme}, ${view}: none of its ${r.n} boxes moves through ${r.steps} snapshots`, r.n > 20 && r.steps > 50 && r.moved === 0, `${r.moved} moved: ${r.worst.join('; ')}`);
      // the whole life of a box under the score the web calls good for a page's load: what is left is the pool's own gauge,
      // whose parts are the reading, and words that end at a fixed edge (0.57 to 3.0 on the page before)
      if (theme === 'indigo') ok(`${w} px, ${view}: what the browser counts as layout shift stays under 0.1`, r.shift < 0.1, r.shift);
    }
  }
  const errs = events.filter(m => m.method === 'Runtime.exceptionThrown').map(m => m.params.exceptionDetails?.exception?.description || m.params.exceptionDetails?.text);
  ok('no page exception under any of it', errs.length === 0, errs.slice(0, 3).join(' | '));
} finally {
  const browser = gone(chrome);
  try { if (chrome) chrome.kill('SIGTERM'); } catch { /* gone */ }
  await browser;
  const cockpit = gone(server);
  if (server) { try { process.kill(-server.pid, 'SIGTERM'); } catch { try { server.kill('SIGTERM'); } catch { /* gone */ } } }
  await cockpit;
}
const failed = checks.filter(c => !c.ok);
for (const c of checks) console.log(`  ${c.ok ? 'ok  ' : 'FAIL'} ${c.name}${c.ok || !c.detail ? '' : '  <- ' + c.detail}`);
console.log(`\n${checks.length - failed.length}/${checks.length} checks passed`);
process.exit(failed.length ? 1 : 0);
