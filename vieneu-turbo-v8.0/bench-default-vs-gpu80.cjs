'use strict';
/*
 * Speed modes on the built release folder: 'default' is the mix that was the
 * default until automatic mode, 'gpu' is full GPU, 'auto' leaves the page alone.
 * Each session is a new browser profile: one first-ever generation, warm runs,
 * then a relaunch of the same profile (a returning visitor). Sessions alternate
 * between arms. Run alone; it opens visible Chrome windows.
 */
const http = require('node:http');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require('playwright-core');

const ROOT = path.resolve(__dirname, '..');
const DIR = path.join(ROOT, 'dist', 'vieneu-turbo-v8.0');
const SAMPLES = path.join(ROOT, 'dist', 'samples-default-vs-gpu');
const OUT = process.env.OUT || path.join(__dirname, 'V9.1-Default-vs-Full-GPU.json');
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm' };
const captions = [...new Set(JSON.parse(fs.readFileSync(path.join(__dirname, 'V9.0-vs-V7.5-GPU.json'), 'utf8')).results.map(r => r.caption))].sort((a, b) => a.length - b.length);
const TEXTS = { short: captions[0], medium: captions[1], long: captions[2] };
const FULL = { '#device': 'v2', '#audioMode': 'gpu', '#acMode': 'gpu', '#acKernel': 'tile8-merge-int', '#gpuSchedule': 'joint', '#batch59': '2' };
const MIXED = { '#device': 'v2', '#audioMode': 'cpu', '#acMode': 'cpu', '#gpuSchedule': 'separate', '#batch59': '0' };
const ORDER = (process.env.ORDER || 'default,gpu,gpu,default,default,gpu').split(',');
const WARM = Number(process.env.WARM || 2);
const median = values => { const s = [...values].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

const server = http.createServer((req, res) => {
  const name = path.basename(decodeURIComponent(new URL(req.url, 'http://x').pathname)) || 'index.html';
  const file = path.join(DIR, name);
  if (!fs.existsSync(file)) { res.writeHead(name === 'favicon.ico' ? 204 : 404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(name)] || 'application/octet-stream', 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' });
  fs.createReadStream(file).pipe(res);
});

async function open(profile, errors) {
  const context = await chromium.launchPersistentContext(profile, { headless: false, executablePath: CHROME });
  const page = context.pages()[0] || await context.newPage();
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/`, { waitUntil: 'load' });
  await page.waitForFunction(() => !document.querySelector('#go').disabled, null, { timeout: 30000 });
  return { context, page };
}

async function generate(page, arm, size, phase, sample) {
  if (arm !== 'auto') for (const [selector, value] of Object.entries(arm === 'gpu' ? FULL : MIXED)) await page.selectOption(selector, value);
  await page.fill('#line', TEXTS[size]);
  await page.evaluate(() => { globalThis.__v80LastReport = null; globalThis.__v88LastStopState70 = null; });
  await page.click('#go');
  await page.waitForFunction(() => globalThis.__v88LastStopState70 && !document.querySelector('#go').disabled, null, { timeout: 60000 });
  const run = await page.evaluate(async wantAudio => {
    const report = globalThis.__v80LastReport, audio = document.querySelector('#r4 audio');
    if (!report || !audio) return { error: document.querySelector('#status').textContent };
    const buffer = await fetch(audio.src).then(response => response.arrayBuffer());
    const digest = await crypto.subtle.digest('SHA-256', buffer);
    const p = report.profile, bytes = new Uint8Array(buffer);
    let base64 = null;
    if (wantAudio) { let text = ''; for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode(...bytes.subarray(i, i + 32768)); base64 = btoa(text); }
    return { base64, wavHash: [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, '0')).join(''),
      synthesisMS: report.total, withSetupMS: report.timing.includingInitMS, firstSoundMS: report.timing.firstOutputEstimateMS,
      audioSeconds: report.audioSeconds, underruns: report.timing.underruns, ended: report.ended,
      modes: { device: report.device, acoustic: document.querySelector('#acMode').value, audio: document.querySelector('#audioMode').value, schedule: document.querySelector('#gpuSchedule').value },
      fallbacks: [p.jointFallback, p.acFallback].filter(Boolean), adapter: report.adapter,
      stages: Object.fromEntries(['prompt', 'generation', 'acoustic', 'projections', 'jointGPU', 'decoder'].map(key => [key, p[key]])) };
  }, sample);
  if (run.base64) { fs.mkdirSync(SAMPLES, { recursive: true }); fs.writeFileSync(path.join(SAMPLES, `${size}-${arm}.wav`), Buffer.from(run.base64, 'base64')); }
  delete run.base64;
  return { arm, size, phase, ...run };
}

(async () => {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const runs = [], errors = [];
  for (const [session, arm] of ORDER.entries()) {
    const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'v80-bench-'));
    try {
      let { context, page } = await open(profile, errors);
      try {
        const add = async (...args) => runs.push({ session, ...await generate(page, arm, ...args) });
        await add('short', 'first', false);
        for (let i = 0; i < WARM; i++) for (const size of Object.keys(TEXTS)) await add(size, 'warm', session < 2 && i === 0 && arm !== 'auto');
      } finally { await context.close(); }
      ({ context, page } = await open(profile, errors));
      try { runs.push({ session, ...await generate(page, arm, 'short', 'returning', false) }); } finally { await context.close(); }
    } catch (error) { errors.push(`session ${session} ${arm}: ${error.message}`); }
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  }
  server.close();
  const summary = [];
  for (const [phase, size] of [['first', 'short'], ['returning', 'short'], ['warm', 'short'], ['warm', 'medium'], ['warm', 'long']]) {
    const row = { phase, size };
    for (const arm of new Set(ORDER)) {
      const set = runs.filter(r => r.arm === arm && r.phase === phase && r.size === size && !r.error);
      if (!set.length) continue;
      row[arm] = { n: set.length, ...Object.fromEntries(['synthesisMS', 'withSetupMS', 'firstSoundMS', 'audioSeconds'].map(key => [key, +median(set.map(r => r[key])).toFixed(key === 'audioSeconds' ? 2 : 0)])),
        rangeMS: [Math.min, Math.max].map(f => Math.round(f(...set.map(r => r.withSetupMS)))), outputs: new Set(set.map(r => r.wavHash)).size, paused: set.filter(r => r.underruns).length };
    }
    summary.push(row);
  }
  fs.writeFileSync(OUT, JSON.stringify({ timestamp: new Date().toISOString(), texts: TEXTS, order: ORDER, summary, errors, runs }, null, 1) + '\n');
  for (const row of summary) console.log(JSON.stringify(row));
  console.log('modes', [...new Set(runs.map(r => r.arm + ' ' + JSON.stringify(r.modes)))].join('\n      '));
  console.log('fallbacks', JSON.stringify([...new Set(runs.flatMap(r => r.fallbacks || []))]), 'failed', runs.filter(r => r.error || !r.ended).length, 'errors', JSON.stringify(errors));
  if (errors.length || runs.some(r => r.error || !r.ended)) process.exitCode = 1;
})();
