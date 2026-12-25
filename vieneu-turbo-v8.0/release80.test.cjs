'use strict';
/*
 * Tests the built release folder and nothing else: a file missing from it is a
 * 404 here, as it would be on a real host. RELEASE_MODES selects a subset of
 * isolated,plain,file,gpu. gpu opens a visible Chrome window.
 */
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright-core');

const DIR = path.resolve(__dirname, '..', 'dist', 'vieneu-turbo-v8.0');
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm' };
const modes = (process.env.RELEASE_MODES || 'isolated,plain,file,gpu').split(',');
// Expected audio comes from the V7.5 arm of the recorded comparison.
const TEXT = 'Xin chào, hôm nay trời đẹp quá.';
const expected = device => JSON.parse(fs.readFileSync(path.join(__dirname, `V9.0-vs-V7.5-${device}.json`), 'utf8'))
  .results.find(result => result.mode === 'baseline' && result.caption === TEXT).reports[0].wavHash;

function serve(isolated) {
  const server = http.createServer((req, res) => {
    const name = decodeURIComponent(new URL(req.url, 'http://x').pathname).slice(1) || 'index.html';
    if (name === 'favicon.ico') { res.writeHead(204); res.end(); return; }
    const file = path.join(DIR, path.basename(name));
    if (name !== path.basename(name) || !fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(name)] || 'application/octet-stream',
      ...(isolated ? { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } : {}) });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(server)));
}

async function run(mode) {
  const server = mode === 'file' ? null : await serve(mode !== 'plain');
  const browser = await chromium.launch({ headless: mode !== 'gpu', executablePath: CHROME });
  const problems = [];
  try {
    const page = await browser.newPage();
    page.on('pageerror', error => problems.push('page error: ' + error.message));
    page.on('response', response => { if (response.status() >= 400) problems.push(`HTTP ${response.status()} ${response.url()}`); });
    page.on('requestfailed', request => { if (!request.url().startsWith('blob:')) problems.push(`failed ${request.url()}`); });
    await page.goto(server ? `http://127.0.0.1:${server.address().port}/` : pathToFileURL(path.join(DIR, 'index.html')).href, { waitUntil: 'load' });
    await page.waitForFunction(() => !document.querySelector('#go').disabled, null, { timeout: 30000 });
    await page.evaluate(() => { const advanced = document.querySelector('#advanced90'); if (advanced) advanced.open = true; });
    if (!/V8\.0/.test(await page.title())) problems.push('title is ' + await page.title());
    const generate = async setup => {
      await page.evaluate(() => { globalThis.__v80LastReport = null; globalThis.__v88LastStopState70 = null; });
      for (const [selector, value] of Object.entries(setup)) await page.selectOption(selector, value);
      await page.fill('#line', TEXT);
      await page.click('#go');
      await page.waitForFunction(() => globalThis.__v88LastStopState70 && !document.querySelector('#go').disabled, null, { timeout: 60000 });
      return page.evaluate(async () => {
        const report = globalThis.__v80LastReport, audio = document.querySelector('#r4 audio');
        if (!report || !audio) return { error: document.querySelector('#status').textContent };
        const digest = await crypto.subtle.digest('SHA-256', await fetch(audio.src).then(response => response.arrayBuffer()));
        const cpu = report.profile.cpuRuntime;
        return { device: report.device, wavHash: [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, '0')).join(''),
          synthesisMS: Math.round(report.total), realTime: report.realTime, threads: cpu ? `${cpu.backbone.configuredThreads}+${cpu.threads}` : null,
          verifiedGPU: report.series.at(-1).verifiedGPU, auto: report.autoMode90, ended: report.ended };
      });
    };
    const result = { mode };
    // Exactly what a visitor gets: type and press Generate.
    result.untouched = await generate({});
    if (result.untouched.error || !result.untouched.ended) problems.push('default settings failed: ' + JSON.stringify(result.untouched));
    // Automatic mode picks GPU on a computer with a graphics card, else CPU.
    const picked = result.untouched.auto?.mode;
    if (picked === 'gpu' ? !result.untouched.verifiedGPU || result.untouched.wavHash !== expected('GPU') : picked !== 'cpu' || result.untouched.wavHash !== expected('CPU'))
      problems.push('automatic mode: ' + JSON.stringify(result.untouched));
    if (mode === 'gpu') {
      result.full = await generate({ '#device': 'v2', '#acKernel': 'tile8-merge-int', '#gpuSchedule': 'joint', '#batch59': '2' });
      if (result.full.wavHash !== expected('GPU')) problems.push('GPU audio differs from V7.5');
      if (!result.full.verifiedGPU) problems.push('GPU path was not used');
    } else {
      const capable = mode === 'isolated' && await page.evaluate(() => navigator.hardwareConcurrency) >= 8;
      const cpu = async (name, threads) => {
        const run = result[name] = await generate({ '#device': 'cpu' });
        if (run.wavHash !== expected('CPU')) problems.push(`${name}: audio differs from V7.5`);
        if (run.threads !== threads) problems.push(`${name}: threads ${run.threads}, expected ${threads}`);
      };
      await cpu('switchedToCPU', capable ? '4+2' : '1+1');
      await page.reload({ waitUntil: 'load' });
      await page.waitForFunction(() => !document.querySelector('#go').disabled, null, { timeout: 30000 });
      await page.evaluate(() => { const advanced = document.querySelector('#advanced90'); if (advanced) advanced.open = true; });
      await cpu('cpuFirst', capable ? '4+2' : '1+1');
    }
    return { ...result, problems, passed: !problems.length };
  } catch (error) {
    return { mode, problems: [...problems, error.message], passed: false };
  } finally {
    await browser.close(); server?.close();
  }
}

(async () => {
  const results = await Promise.all(modes.filter(mode => mode !== 'gpu').map(run));
  if (modes.includes('gpu')) results.push(await run('gpu'));
  console.log(JSON.stringify(results, null, 1));
  if (!results.length || results.some(result => !result.passed)) process.exitCode = 1;
})();
