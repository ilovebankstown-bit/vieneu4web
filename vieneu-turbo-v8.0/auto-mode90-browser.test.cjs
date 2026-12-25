'use strict';
/*
 * Automatic speed mode in a real browser, on the built release folder. Needs a
 * computer with a hardware GPU. SCENARIOS selects a comma-separated subset.
 */
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright-core');

const DIR = path.resolve(__dirname, '..', 'dist', 'vieneu-turbo-v8.0');
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm' };
const TEXT = 'Xin chào, hôm nay trời đẹp quá.';
const expected = device => JSON.parse(fs.readFileSync(path.join(__dirname, `V9.0-vs-V7.5-${device}.json`), 'utf8'))
  .results.find(result => result.mode === 'baseline' && result.caption === TEXT).reports[0].wavHash;
const HASH = { gpu: expected('GPU'), cpu: expected('CPU') };

const renamed = new Set();

const server = http.createServer((req, res) => {
  const name = path.basename(decodeURIComponent(new URL(req.url, 'http://x').pathname)) || 'index.html';
  const file = path.join(DIR, name);
  if (!fs.existsSync(file)) { res.writeHead(name === 'favicon.ico' ? 204 : 404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(name)] || 'application/octet-stream', 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' });
  fs.createReadStream(file).pipe(res);
});

// Runs in the page before the app. Only the first page load gets the fault.
function inject(fault) {
  if (sessionStorage.fault90) return;
  sessionStorage.fault90 = 1;
  if (fault === 'no-adapter') GPU.prototype.requestAdapter = async () => null;
  if (fault === 'no-webgpu') Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined });
  if (/^(arm|other-card)$/.test(fault)) Object.defineProperty(GPUAdapter.prototype, 'info', { get: () => ({ vendor: fault, architecture: 'test', device: '', description: '', subgroupMaxSize: 16 }) });
  const request = GPUAdapter.prototype.requestDevice, devices = [];
  GPUAdapter.prototype.requestDevice = async function (...args) {
    if (fault === 'no-device' || (fault === 'decoder-device' && devices.length === 1)) { devices.push(null); throw Error('injected device failure'); }
    const device = await request.apply(this, args);
    devices.push(device); return device;
  };
  if (/^lost/.test(fault)) {
    const submit = GPUQueue.prototype.submit; let count = 0;
    GPUQueue.prototype.submit = function (...args) {
      const out = submit.apply(this, args);
      if (devices[0]?.queue === this && ++count === (fault === 'lost-early' ? 1 : 8)) devices[0].destroy();
      return out;
    };
  }
}

const scenarios = {
  'gpu': { modes: ['gpu', 'gpu'] },
  // This computer's GPU behind a phone's user agent: checks the choice, not speed.
  'phone': { phone: true, modes: ['gpu', 'gpu'] },
  'phone-lost': { phone: true, fault: 'lost-midway', recovers: true, modes: ['cpu', 'cpu'], reload: 'cpu' },
  // This computer's GPU under another name. An unknown name also changes the
  // backbone kernel, and with it the audio, so ARM is compared with other-card.
  'other-card': { fault: 'other-card', renamed: true, modes: ['gpu', 'gpu'] },
  'arm': { fault: 'arm', renamed: true, modes: ['gpu', 'gpu'], prefill: '8/64/64' },
  'arm-kernel-fails': { fault: 'arm', renamed: true, breakPrefill: true, modes: ['gpu', 'gpu'], prefill: '8/64/64' },
  'no-webgpu': { fault: 'no-webgpu', modes: ['cpu', 'cpu'] },
  'no-adapter': { fault: 'no-adapter', modes: ['cpu', 'cpu'] },
  'no-device': { fault: 'no-device', recovers: true, modes: ['cpu', 'cpu'], reload: 'cpu' },
  'lost-early': { fault: 'lost-early', recovers: true, modes: ['cpu', 'cpu'], reload: 'cpu' },
  'lost-midway': { fault: 'lost-midway', recovers: true, modes: ['cpu', 'cpu'], reload: 'cpu' },
  // One failed stage restarts everything on CPU. It never leaves a mix.
  'decoder-device': { fault: 'decoder-device', recovers: true, modes: ['cpu', 'cpu'], reload: 'cpu' },
  'acoustic-fails': { breakAcoustic: true, recovers: true, modes: ['cpu', 'cpu'], reload: 'cpu' },
  'manual-gpu-fails': { fault: 'no-device', select: { '#mode90': 'gpu' }, recovers: true, modes: [null, null], hash: 'cpu', ui: 'cpu' },
  'device-round-trip': { select: { '#device': 'cpu', '#device ': 'v2' }, modes: [null], hash: 'gpu', ui: 'custom' },
  'compare-tools': { select: { '#batch59': '0' }, compare: ['compareAc', 'compareAudio', 'compareSchedule'], modes: [undefined, undefined] },
  'slow-gpu': { slow: true, modes: ['cpu', 'cpu'] },
  'empty-text': { text: '   ', modes: [] },
  'user-cpu': { select: { '#mode90': 'cpu' }, modes: [null], hash: 'cpu', ui: 'cpu' },
  'user-device': { select: { '#device': 'cpu' }, modes: [null], hash: 'cpu', ui: 'custom' },
  'stop': { stop: true, modes: ['gpu'] },
};

async function run(name) {
  const scenario = scenarios[name], problems = [], details = [];
  const browser = await chromium.launch({ headless: true, executablePath: CHROME });
  try {
    const page = await browser.newPage(scenario.phone ? { userAgent: 'Mozilla/5.0 (Linux; Android 15; Phone) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Mobile Safari/537.36' } : {});
    page.on('pageerror', error => problems.push('page error: ' + error.message));
    if (scenario.fault) await page.addInitScript(inject, scenario.fault);
    const ready = async () => {
      await page.waitForFunction(() => !document.querySelector('#go').disabled, null, { timeout: 30000 });
      if (await page.evaluate(() => document.querySelector('#go').getBoundingClientRect().bottom > innerHeight)) problems.push('Generate is not visible without scrolling');
      await page.evaluate(() => { const advanced = document.querySelector('#advanced90'); if (advanced) advanced.open = true; });
    };
    await page.goto(`http://127.0.0.1:${server.address().port}/`, { waitUntil: 'load' });
    await ready();
    if (scenario.slow) {
      await page.evaluate(async () => { const found = await V90AutoMode.probe(); for (let i = 0; i < 2; i++) V90AutoMode.recordSpeed(localStorage, found, 'gpu', 0.5); });
    }
    for (const [selector, value] of Object.entries(scenario.select || {})) await page.selectOption(selector.trim(), value);
    if (scenario.breakPrefill) await page.evaluate(() => { TurboGPU.prototype.preparePrefill64 = async () => { throw Error('injected kernel failure'); }; });
    if (scenario.breakAcoustic) await page.evaluate(() => { for (const name of ['residentFrames', 'runJoint', 'run']) AcousticGPU.prototype[name] = async () => { throw Error('injected acoustic failure'); }; });
    const generate = async () => {
      await page.evaluate(() => { globalThis.__v80LastReport = null; globalThis.__v88LastStopState70 = null; });
      await page.click('#go');
      if (scenario.stop && !details.length && !scenario.stopped) {
        scenario.stopped = true;
        await page.waitForTimeout(700); await page.click('#stop');
      }
      await page.waitForFunction(() => globalThis.__v88LastStopState70 && !document.querySelector('#go').disabled, null, { timeout: 60000 });
      return page.evaluate(async () => {
        const report = globalThis.__v80LastReport, audio = document.querySelector('#r4 audio');
        if (!report) return { error: document.querySelector('#status').textContent, cancelled: globalThis.__v88LastStopState70.cancelled };
        const digest = await crypto.subtle.digest('SHA-256', await fetch(audio.src).then(response => response.arrayBuffer()));
        const cpu = report.profile.cpuRuntime;
        return { mode: report.autoMode90?.mode ?? null, recoveredFrom: report.autoMode90?.recoveredFrom ?? null, verifiedGPU: report.series.at(-1).verifiedGPU,
          prefill: report.settings.experiments.prefill,
          pureGPU: report.device !== 'cpu' && report.profile.frames > 0 && report.profile.acousticGPUFrames === report.profile.frames && report.profile.decoderRuns.every(r => r.provider === 'WebGPU + WASM'),
          pureCPU: report.device === 'cpu' && !report.profile.acousticGPUFrames && !report.profile.jointFrames && report.profile.decoderRuns.every(r => r.provider === 'WASM'),
          threads: cpu ? `${cpu.backbone.configuredThreads}+${cpu.threads}` : null, ms: Math.round(report.timing.includingInitMS),
          wavHash: [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, '0')).join('') };
      });
    };
    const check = (result, mode, label) => {
      details.push({ label, ...result, wavHash: result.wavHash?.slice(0, 8) });
      if (result.error) return problems.push(`${label}: ${result.error}`);
      if (!result.pureGPU && !result.pureCPU) problems.push(`${label}: GPU and CPU were mixed`);
      if (result.pureGPU && !scenario.compare && result.prefill !== (scenario.prefill ?? '')) problems.push(`${label}: prompt kernel ${result.prefill}`);
      if (mode === undefined) return;
      if (result.mode !== mode) problems.push(`${label}: mode ${result.mode}, expected ${mode}`);
      const kind = mode ?? scenario.hash;
      if (scenario.renamed) renamed.add(result.wavHash);
      else if (result.wavHash !== HASH[kind]) problems.push(`${label}: audio differs`);
      if (kind === 'gpu' && !result.verifiedGPU) problems.push(`${label}: GPU not used`);
      if (kind === 'cpu' && result.threads !== (scenario.phone ? '2+2' : '4+2')) problems.push(`${label}: threads ${result.threads}`);
    };
    await page.fill('#line', scenario.text ?? TEXT);
    if (scenario.text || scenario.stop) {
      const result = await generate();
      if (!result.error || Boolean(result.cancelled) !== Boolean(scenario.stop)) problems.push('expected no audio: ' + JSON.stringify(result));
      const saved = await page.evaluate(() => Object.keys(localStorage).filter(key => key.startsWith('V90')).map(key => localStorage[key]).join());
      if (/"failedAt":\d/.test(saved)) problems.push('blamed the graphics card');
    }
    for (const [index, mode] of scenario.modes.entries()) {
      const result = await generate();
      check(result, mode, 'run ' + (index + 1));
      if (!index) for (const id of scenario.compare || []) {
        await page.click('#' + id); await page.waitForFunction(() => !document.querySelector('#go').disabled, null, { timeout: 60000 });
        const said = await page.textContent({ compareAc: '#acStats', compareAudio: '#audioStats', compareSchedule: '#scheduleStats' }[id]);
        if (!/ ms/.test(said)) problems.push(`${id}: ${said}`);
      }
      if (Boolean(result.recoveredFrom) !== Boolean(scenario.recovers && !index)) problems.push(`run ${index + 1}: recoveredFrom ${result.recoveredFrom}`);
    }
    if (scenario.ui && await page.inputValue('#mode90') !== scenario.ui) problems.push('speed mode shows ' + await page.inputValue('#mode90'));
    if (scenario.reload) { await page.reload({ waitUntil: 'load' }); await ready(); await page.fill('#line', TEXT); check(await generate(), scenario.reload, 'after reload'); }
  } catch (error) { problems.push(error.message.slice(0, 300)); }
  finally { await browser.close(); }
  return { name, passed: !problems.length, problems, details };
}

(async () => {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const queue = (process.env.SCENARIOS || Object.keys(scenarios).join(',')).split(','), results = [];
  // Three browsers at a time keeps memory and the graphics card within reason.
  await Promise.all(Array.from({ length: 3 }, async () => { while (queue.length) results.push(await run(queue.shift())); }));
  server.close();
  if (renamed.size > 1) results.push({ name: 'renamed cards agree', passed: false, problems: ['the prompt kernel changed the audio'], details: [] });
  for (const r of results) console.log(r.passed ? 'PASS' : 'FAIL', r.name, r.problems.join(' | '), r.passed ? '' : JSON.stringify(r.details));
  console.log(`${results.filter(r => r.passed).length}/${results.length}`, JSON.stringify(results.flatMap(r => r.details.filter(d => d.recoveredFrom).map(d => [r.name, d.recoveredFrom, d.ms]))));
  if (results.some(r => !r.passed)) process.exitCode = 1;
})();
