'use strict';

/*
 * V8.0 progress benchmark.
 *
 * This harness serves an assembled V7.5/V7.3 application, overlays the V8.0 files,
 * and runs each caption in a fresh browser context. It intentionally does not
 * report a speedup unless both output length and PCM hash match the baseline.
 * Set BASE_DIR to the assembled application directory before running it. If
 * omitted, the repository version folders are searched for the shared assets.
 */
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { chromium } = require('F:/Projects/RopeKnotSimulator/node_modules/playwright-core');

const ROOT = __dirname;
const BASE_DIR = process.env.BASE_DIR || path.resolve(ROOT, '..', 'vieneu-turbo-v7.5');
const SOURCE_ROOTS = [
  BASE_DIR,
  ...fs.readdirSync(path.resolve(ROOT, '..'), { withFileTypes: true })
    .filter(entry => entry.isDirectory() && /^vieneu-turbo-v\d/.test(entry.name))
    .filter(entry => path.resolve(ROOT, '..', entry.name) !== ROOT)
    .sort((a, b) => b.name.localeCompare(a.name, undefined, { numeric: true }))
    .map(entry => path.resolve(ROOT, '..', entry.name)),
  path.resolve(ROOT, '..', 'Turbo-B-GPU-V6.1'),
];
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const OUT_FILE = process.env.V80_OUT_FILE ? path.resolve(process.env.V80_OUT_FILE) : path.join(ROOT, 'V8.0-Benchmark.json');
const THREADS = Math.max(1, Math.floor(Number(process.env.V80_CPU_THREADS) || 1));
const VOICE = 'Adam';
const RUNS = Math.max(1, Math.floor(Number(process.env.V80_RUNS) || 3));
const CASE_LIMIT = Math.max(1, Math.floor(Number(process.env.V80_CASE_LIMIT) || 3));
const GENERATION_TIMEOUT = Math.max(1000, Number(process.env.V80_GENERATION_TIMEOUT) || 300000);
const DEFAULT_CASES = [
  { name: 'short', text: 'Xin chào, hôm nay trời đẹp quá.' },
  { name: 'medium', text: 'Xin chào, hôm nay trời đẹp quá. Tôi đang kiểm tra tốc độ tạo giọng nói tiếng Việt.' },
  { name: 'long', text: 'Xin chào, hôm nay trời đẹp quá. Tôi đang kiểm tra tốc độ tạo giọng nói tiếng Việt trực tiếp trên máy tính bằng WebAssembly và muốn đo từng giai đoạn xử lý.' },
];
const sentenceText84 = count => Array.from({length:count},(_,i)=>`Câu thử nghiệm số ${i+1}, hôm nay trời đẹp quá.`).join(' ');
const requestedSentenceCounts = (process.env.V84_SENTENCES||'').split(',').map(Number).filter(Number.isInteger).filter(x=>x>0);
const CASES = (requestedSentenceCounts.length
  ? requestedSentenceCounts.map(count=>({name:`sentences-${count}`,text:sentenceText84(count),sentenceCount:count}))
  : DEFAULT_CASES).slice(0, CASE_LIMIT);

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8', '.bin': 'application/octet-stream',
};

function hashPCM(pcm) {
  return crypto.createHash('sha256').update(Buffer.from(pcm)).digest('hex');
}

function overlaySource(name) {
  const overlay = path.join(ROOT, name);
  return fs.readFileSync(overlay);
}

function findSource(rel) {
  for (const root of SOURCE_ROOTS) {
    const candidate = path.resolve(root, rel);
    if (candidate.startsWith(path.resolve(root) + path.sep) && fs.existsSync(candidate) && !fs.statSync(candidate).isDirectory()) {
      return candidate;
    }
  }
  return null;
}

function serve(base) {
  let activeMode = 'baseline';
  const server = http.createServer((req, res) => {
    const requestURL = new URL(req.url || '/', 'http://127.0.0.1');
    const urlPath = decodeURIComponent(requestURL.pathname);
    if (urlPath === '/__set_mode') {
      activeMode = requestURL.searchParams.get('mode') === 'v8.0' ? 'v8.0' : 'baseline';
      res.writeHead(204); res.end(); return;
    }
    if (urlPath === '/__bench') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end('<!doctype html><meta charset="utf-8"><title>V8.0 benchmark</title><p>Running V8.0 benchmark…</p>');
      return;
    }
    const rel = urlPath.replace(/^\/+/, '') || 'index.html';
    const overlayName = activeMode === 'v8.0' && ['engine.js', 'studio.js', 'assets70.js', 'index.html', 'simd.js'].includes(rel)
      ? rel : null;
    const full = overlayName ? path.join(ROOT, overlayName) : findSource(rel);
    if (!full) {
      res.writeHead(404); res.end('Not found'); return;
    }
    const body = overlayName ? overlaySource(overlayName) : fs.readFileSync(full);
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(rel).toLowerCase()] || 'application/octet-stream',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    });
    res.end(body);
  });
  server.setMode = mode => { activeMode = mode === 'v8.0' ? 'v8.0' : 'baseline'; };
  return server;
}

async function benchmarkPage(page, baseURL, mode, caption) {
  const reports = [];
  for (let i = 0; i < RUNS; i++) {
    await page.goto(`${baseURL}/index.html?bench=${mode}-${i}`, { waitUntil: 'load' });
    await page.waitForFunction(() => document.querySelector('#go') && !document.querySelector('#go').disabled, null, { timeout: 120000 });
    const started = await page.evaluate(() => performance.now());
    await page.selectOption('#device', 'cpu');
    await page.selectOption('#audioMode', 'cpu');
    await page.fill('#line', caption);
    await page.click('#go');
    await page.waitForFunction(() => {
      const audio = document.querySelector('#r4 audio');
      const go = document.querySelector('#go');
      return Boolean(audio?.src) || Boolean(go && !go.disabled);
    }, null, { timeout: GENERATION_TIMEOUT });
    const state = await page.evaluate(() => ({
      goDisabled: document.querySelector('#go')?.disabled ?? null,
      saveDisabled: document.querySelector('#saveProfile')?.disabled ?? null,
      status: document.querySelector('#status')?.textContent || '',
      summary: document.querySelector('#summary')?.textContent || '',
      audio: Boolean(document.querySelector('#r4 audio')?.src),
    }));
    if (!state.audio) throw Error(`Generation did not produce audio: ${JSON.stringify(state)}`);
    const result = await page.evaluate(async start => {
      const audio = document.querySelector('#r4 audio, audio');
      const wav = audio?.src ? new Uint8Array(await fetch(audio.src).then(response => response.arrayBuffer())) : null;
      const digest = wav ? await crypto.subtle.digest('SHA-256', wav) : null;
      const pcmBytes = wav ? new DataView(wav.buffer).getUint32(40, true) : null;
      return {
      wallMS: performance.now() - start,
      report: globalThis.__v80LastReport || null,
      summary: document.querySelector('#summary')?.textContent || '',
      samples: pcmBytes == null ? null : pcmBytes / 2,
      wavHash: digest ? Array.from(new Uint8Array(digest)).map(v => v.toString(16).padStart(2, '0')).join('') : null,
      };
    }, started);
    reports.push({ ...result, run: i + 1 });
  }
  return { mode, caption, reports };
}

async function main() {
  if (!fs.existsSync(path.join(BASE_DIR, 'index.html'))) {
    throw Error(`BASE_DIR must contain an assembled index.html: ${BASE_DIR}`);
  }
  const server = serve(BASE_DIR);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const browser = await chromium.launch({
    headless: true,
    executablePath: CHROME,
    args: ['--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'],
  });
  const report = {
    format: 'v80-cpu-progress-v1',
    timestamp: new Date().toISOString(),
    baseDir: BASE_DIR,
    threadsRequested: THREADS,
    runs: RUNS,
    cases: CASES,
    browser: { executablePath: CHROME },
    platform: { node: process.version, platform: process.platform, arch: process.arch },
    results: [],
    errors: [],
  };
  try {
    for (const mode of ['baseline', 'v8.0']) {
      server.setMode(mode);
      for (const item of CASES) {
        const context = await browser.newContext();
        await context.addInitScript(({ threads }) => {
          globalThis.V80_CPU_THREADS = threads;
        }, { threads: THREADS });
        const page = await context.newPage();
        const consoleErrors = [];
        page.on('pageerror', error => consoleErrors.push(`pageerror: ${error.message}`));
        page.on('console', message => {
          if (message.type() === 'error') consoleErrors.push(`console: ${message.text()}`);
        });
        try {
          report.results.push(await benchmarkPage(page, `http://127.0.0.1:${port}`, mode, item.text));
          report.results.at(-1).consoleErrors = consoleErrors;
        } catch (error) {
          report.errors.push({ mode, case: item.name, error: error.stack || String(error), consoleErrors });
        } finally {
          await context.close();
        }
      }
    }
  } finally {
    await browser.close();
    server.close();
  }
  report.comparison = compare(report.results);
  fs.writeFileSync(OUT_FILE, JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ output: OUT_FILE, comparison: report.comparison, errors: report.errors }, null, 2));
  if (report.errors.length) process.exitCode = 1;
}

function median(values) {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[(sorted.length - 1) >> 1];
}

function compare(results) {
  const rows = [];
  for (const item of CASES) {
    const base = results.find(x => x.mode === 'baseline' && x.caption === item.text);
    const next = results.find(x => x.mode === 'v8.0' && x.caption === item.text);
    if (!base || !next || !base.reports.length || !next.reports.length) continue;
    const b = base.reports, n = next.reports;
    const baselineMS = median(b.map(run => run.wallMS));
    const v80MS = median(n.map(run => run.wallMS));
    const baselineOutput = b[0];
    const sameOutput = baselineOutput.samples != null
      && b.every(run => run.samples === baselineOutput.samples && run.wavHash === baselineOutput.wavHash)
      && n.every(run => run.samples === baselineOutput.samples && run.wavHash === baselineOutput.wavHash);
    rows.push({ case: item.name, baselineMS, v80MS, speedup: baselineMS / v80MS, sameOutput, accepted: sameOutput && v80MS < baselineMS });
  }
  return { rows, acceptedCount: rows.filter(x => x.accepted).length, total: rows.length };
}

main().catch(error => { console.error(error.stack || error); process.exitCode = 1; });
