'use strict';
/*
 * V8.5 worker-pool resilience test.
 *
 * Runs the real browser synthesis path and verifies that serial, threaded,
 * non-isolated, startup-failure, crashed-worker timeout, and cancellation
 * scenarios produce identical acoustic codes, stop flags, and WAV output.
 */
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { chromium } = require('playwright-core');

const ROOT = __dirname;
const BASE_DIR = path.resolve(ROOT, '..', 'vieneu-turbo-v7.5');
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
const OUT_FILE = process.env.V85_FALLBACK_OUT ? path.resolve(process.env.V85_FALLBACK_OUT) : path.join(ROOT, 'V8.5-Fallback-Test.json');
const CAPTION = 'Xin chào, hôm nay trời đẹp quá.';
const LONG_CAPTION = 'Xin chào, hôm nay trời đẹp quá. Tôi đang kiểm tra tốc độ tạo giọng nói tiếng Việt trực tiếp trên máy tính bằng WebAssembly và muốn đo từng giai đoạn xử lý.';
const OVERLAY_FILES = new Set(['engine.js', 'studio.js', 'assets70.js', 'index.html', 'simd.js', 'playback72.js', 'adaptive-cpu84.js', 'acoustic-kernel83.js', 'adaptive-settings89.js', 'auto-mode90.js', 'sentence-lanes88.js']);
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm' };

function findSource(rel) {
  for (const root of SOURCE_ROOTS) {
    const candidate = path.resolve(root, rel);
    if (candidate.startsWith(path.resolve(root) + path.sep) && fs.existsSync(candidate) && !fs.statSync(candidate).isDirectory()) return candidate;
  }
  return null;
}

function createServer() {
  let isolated = true;
  const server = http.createServer((req, res) => {
    const requestURL = new URL(req.url || '/', 'http://127.0.0.1');
    const urlPath = decodeURIComponent(requestURL.pathname);
    if (urlPath === '/__set_isolation') {
      isolated = requestURL.searchParams.get('isolated') !== '0';
      res.writeHead(204); res.end(); return;
    }
    if (urlPath === '/favicon.ico') { res.writeHead(204); res.end(); return; }
    const rel = urlPath.replace(/^\/+/, '') || 'index.html';
    const overlay = OVERLAY_FILES.has(rel);
    const full = overlay ? path.join(ROOT, rel) : findSource(rel);
    if (!full) { res.writeHead(404); res.end('Not found'); return; }
    const headers = { 'Content-Type': MIME[path.extname(rel).toLowerCase()] || 'application/octet-stream' };
    if (isolated) {
      headers['Cross-Origin-Opener-Policy'] = 'same-origin';
      headers['Cross-Origin-Embedder-Policy'] = 'require-corp';
    }
    res.writeHead(200, headers);
    res.end(fs.readFileSync(full));
  });
  server.setIsolation = value => { isolated = value !== false; };
  return server;
}

async function runScenario(browser, url, scenario) {
  const context = await browser.newContext(scenario.userAgent ? { userAgent: scenario.userAgent } : {});
  await context.addInitScript(flags => {
    if (flags.threads) globalThis.V80_CPU_THREADS = flags.threads;
    if (flags.backbone) globalThis.V85_BACKBONE_THREADS = flags.backbone;
    if (flags.cores) Object.defineProperty(Navigator.prototype, 'hardwareConcurrency', { get: () => flags.cores });
    if (flags.staleCache) {
      const get = Storage.prototype.getItem;
      Storage.prototype.getItem = function (key) {
        return key.includes('v89-adaptive-settings-v1') ? JSON.stringify({ version: 'v89-adaptive-settings-v1', value: { backboneThreads: 1, onnxThreads: 1, layoutFlags: 0 } }) : get.call(this, key);
      };
    }
    if (flags.testFail) globalThis.V85_TEST_FAIL_WORKER = true;
    if (flags.testCrash) globalThis.V85_TEST_CRASH_WORKER = true;
    if (flags.cancelOnDispatch) globalThis.V85_TEST_CANCEL_ON_DISPATCH = true;
    if (flags.timeoutMs) globalThis.V85_TASK_TIMEOUT_MS = flags.timeoutMs;
  }, scenario.flags);
  const page = await context.newPage();
  const consoleErrors = [], pageErrors = [], failedRequests = [];
  page.on('pageerror', error => pageErrors.push(error.message));
  // ONNX logs its warnings as errors. This one is normal: the GPU decoder runs
  // shape operations on CPU.
  page.on('console', message => { if (message.type() === 'error' && !/\[W:onnxruntime:.*(VerifyEachNodeIsAssignedToAnEp|Rerunning with verbose output)/.test(message.text())) consoleErrors.push(message.text()); });
  page.on('response', response => { if (response.status() >= 400) failedRequests.push({ status: response.status(), url: response.url() }); });
  page.on('requestfailed', request => failedRequests.push({ error: request.failure()?.errorText, url: request.url() }));
  try {
    await page.goto(`${url}/index.html?scenario=${encodeURIComponent(scenario.name)}`, { waitUntil: 'load' });
    await page.waitForFunction(() => document.querySelector('#go') && !document.querySelector('#go').disabled, null, { timeout: 120000 });
    await page.evaluate(() => { const advanced = document.querySelector('#advanced90'); if (advanced) advanced.open = true; });
    await page.evaluate(() => {
      globalThis.__v85LastReport = null;
      globalThis.__v85Cancelled = false;
      globalThis.__v85CancelWatcher = null;
    });
    if (scenario.scenarioCancel) {
      await page.evaluate(() => {
        const started = performance.now();
        globalThis.__v85CancelWatcher = setInterval(() => {
          const snap = globalThis.__v80RuntimeSnapshot?.();
          if (snap?.poolOpen || snap?.cpuRuntime?.backbone?.active) {
            clearInterval(globalThis.__v85CancelWatcher);
            setTimeout(() => {
              globalThis.__v85Cancelled = true;
              globalThis.__v85CancelPool?.();
            }, 25);
          } else if (performance.now() - started > 10000) {
            clearInterval(globalThis.__v85CancelWatcher);
          }
        }, 5);
      });
    }
    if (scenario.stopWhileHeld) {
      // Stop after part one is decoded but before held playback starts.
      await page.evaluate(() => {
        globalThis.__v90Starts = 0;
        const start = AudioBufferSourceNode.prototype.start;
        AudioBufferSourceNode.prototype.start = function (...args) { globalThis.__v90Starts++; return start.apply(this, args); };
        let decoded = false;
        const status = document.querySelector('#status');
        new MutationObserver((_, observer) => {
          if (status.textContent.startsWith('Decoding')) decoded = true;
          else if (decoded && status.textContent.startsWith('Generating')) { observer.disconnect(); globalThis.__v90StopStarts = globalThis.__v90Starts; document.querySelector('#stop').click(); }
        }).observe(status, { childList: true, characterData: true, subtree: true });
      });
      await page.selectOption('#device', 'cpu');
      await page.fill('#line', LONG_CAPTION);
      await page.click('#go');
      await page.waitForFunction(() => globalThis.__v90StopStarts != null && !document.querySelector('#go').disabled, null, { timeout: 60000 });
      await page.waitForTimeout(6000); // longer than the wait that was cancelled
      const held = await page.evaluate(() => ({ atStop: globalThis.__v90StopStarts, after: globalThis.__v90Starts, status: document.querySelector('#status').textContent, report: Boolean(globalThis.__v80LastReport) }));
      if (held.atStop !== 0 || held.after !== 0 || held.report || held.status !== 'Generation stopped.') throw Error(`Stop while holding failed: ${JSON.stringify(held)}`);
    }
    for (const device of scenario.firstDevices ?? []) {
      await page.selectOption('#device', device);
      await page.fill('#line', CAPTION);
      await page.click('#go');
      await page.waitForFunction(() => globalThis.__v80LastReport && !document.querySelector('#go').disabled, null, { timeout: 60000 });
      await page.evaluate(() => { globalThis.__v80LastReport = null; });
    }
    await page.selectOption('#device', 'cpu');
    await page.fill('#line', CAPTION);
    const startedAt = Date.now();
    await page.click('#go');
    await page.waitForFunction(() => {
      const report = globalThis.__v80LastReport;
      const audio = document.querySelector('#r4 audio');
      const go = document.querySelector('#go');
      return Boolean(report && audio?.src && go && !go.disabled);
    }, null, { timeout: 180000 });
    const result = await page.evaluate(async () => {
      clearInterval(globalThis.__v85CancelWatcher);
      const audio = document.querySelector('#r4 audio');
      const wav = new Uint8Array(await fetch(audio.src).then(response => response.arrayBuffer()));
      const digest = await crypto.subtle.digest('SHA-256', wav);
      const pcmBytes = new DataView(wav.buffer).getUint32(40, true);
      const report = globalThis.__v80LastReport;
      const snap = globalThis.__v80RuntimeSnapshot?.() ?? null;
      return {
        report,
        snapshot: snap,
        samples: pcmBytes / 2,
        wavHash: Array.from(new Uint8Array(digest)).map(v => v.toString(16).padStart(2, '0')).join(''),
        acousticCodes: report.acousticCodes,
        stopFlags: report.stopFlags,
        cancelledByTest: globalThis.__v85Cancelled === true,
        crossOriginIsolated: globalThis.crossOriginIsolated,
        sharedArrayBuffer: typeof SharedArrayBuffer !== 'undefined',
      };
    });
    return {
      scenario: scenario.name,
      expected: scenario.expected,
      flags: scenario.flags,
      isolated: scenario.isolated !== false,
      wallMS: Date.now() - startedAt,
      synthesisMS: result.report.total,
      realTime: result.report.realTime,
      samples: result.samples,
      wavHash: result.wavHash,
      acousticCodes: result.acousticCodes,
      stopFlags: result.stopFlags,
      runtime: result.report.profile?.cpuRuntime ?? null,
      snapshot: result.snapshot,
      cancelledByTest: result.cancelledByTest,
      crossOriginIsolated: result.crossOriginIsolated,
      sharedArrayBuffer: result.sharedArrayBuffer,
      consoleErrors,
      pageErrors,
      failedRequests,
    };
  } finally {
    await context.close();
  }
}

(async () => {
  const allScenarios = [
    { name: 'serial-reference', isolated: true, flags: { threads: 2, backbone: 1 }, expected: { mode: 'serial', active: false, configured: 1, observed: 0, failures: 0 } },
    { name: 'threaded-success', isolated: true, flags: { threads: 2, backbone: 4 }, expected: { mode: 'threaded', active: true, configured: 4, observed: 4, failures: 0 } },
    { name: 'non-isolated-fallback', isolated: false, flags: { threads: 2, backbone: 4 }, expected: { mode: 'serial', active: false, configured: 1, observed: 0, failures: 0 } },
    { name: 'worker-startup-failure', isolated: true, flags: { threads: 2, backbone: 2, testFail: true }, expected: { mode: 'serial-fallback', active: false, minFailures: 1 } },
    { name: 'worker-crash-timeout', isolated: true, flags: { threads: 2, backbone: 2, testCrash: true, timeoutMs: 1000 }, expected: { mode: 'serial-fallback', active: false, minFailures: 1 } },
    { name: 'cancel-pool-dispatch', isolated: true, flags: { threads: 2, backbone: 4, cancelOnDispatch: true }, expected: { mode: 'serial-fallback', active: false, minFailures: 1 } },
    { name: 'cancel-pool-user', isolated: true, scenarioCancel: true, flags: { threads: 2, backbone: 4 }, expected: { active: false, modes: ['closed', 'serial-fallback'] } },
    // No thread settings supplied: what a visitor actually gets.
    { name: 'default-desktop', flags: { cores: 16 }, expected: { mode: 'threaded', active: true, configured: 4, observed: 4, failures: 0, onnx: 2 } },
    { name: 'default-stale-cache', flags: { cores: 16, staleCache: true }, expected: { mode: 'threaded', active: true, configured: 4, observed: 4, failures: 0, onnx: 2 } },
    // ONNX keeps the thread count it was opened with for the life of the page.
    { name: 'default-after-other-device', firstDevices: ['classic'], flags: { cores: 16 }, expected: { mode: 'threaded', active: true, configured: 4, observed: 4, failures: 0, onnx: 1 } },
    { name: 'default-after-gpu', firstDevices: ['v2'], flags: { cores: 16 }, expected: { mode: 'threaded', active: true, configured: 4, observed: 4, failures: 0, onnx: 2 } },
    { name: 'default-cpu-gpu-cpu', firstDevices: ['cpu', 'v2'], flags: { cores: 16 }, expected: { mode: 'threaded', active: true, configured: 4, observed: 4, failures: 0, onnx: 2 } },
    { name: 'default-startup-failure', flags: { cores: 16, testFail: true }, expected: { mode: 'serial-fallback', active: false, minFailures: 1 } },
    { name: 'default-few-cores', flags: { cores: 4 }, expected: { mode: 'serial', active: false, configured: 1, observed: 0, failures: 0, onnx: 1 } },
    { name: 'default-non-isolated', isolated: false, flags: { cores: 16 }, expected: { mode: 'serial', active: false, configured: 1, observed: 0, failures: 0, onnx: 1 } },
    { name: 'default-android', userAgent: 'Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Mobile Safari/537.36', flags: { cores: 8 }, expected: { mode: 'threaded', active: true, configured: 2, observed: 2, failures: 0, onnx: 2 } },
    { name: 'default-iphone', userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1', flags: { cores: 8 }, expected: { mode: 'serial', active: false, configured: 1, observed: 0, failures: 0, onnx: 1 } },
    { name: 'stop-while-holding-playback', stopWhileHeld: true, flags: { cores: 16 }, expected: { mode: 'threaded', active: true, configured: 4, observed: 4, failures: 0, onnx: 2 } },
    { name: 'override-one-thread', flags: { cores: 16, threads: 1, backbone: 1 }, expected: { mode: 'serial', active: false, configured: 1, observed: 0, failures: 0, onnx: 1 } },
  ];
  // Optional comma-separated subset, so groups can run side by side.
  const only = (process.env.V85_SCENARIOS || '').split(',').filter(Boolean);
  const scenarios = only.length ? allScenarios.filter(x => x.name === 'serial-reference' || only.includes(x.name)) : allScenarios;
  const server = createServer();
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const url = `http://127.0.0.1:${port}`;
  const browser = await chromium.launch({
    headless: true,
    executablePath: CHROME,
    args: ['--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'],
  });
  const report = {
    format: 'v85-fallback-v1',
    timestamp: new Date().toISOString(),
    caption: CAPTION,
    scenarios: [],
    errors: [],
  };
  try {
    for (const scenario of scenarios) {
      server.setIsolation(scenario.isolated !== false);
      console.error(`[V8.5 fallback] ${scenario.name}`);
      try {
        const result = await runScenario(browser, url, scenario);
        report.scenarios.push(result);
        console.error(`[V8.5 fallback] ${scenario.name} done mode=${result.runtime?.backbone?.mode} wall=${result.wallMS}ms`);
      } catch (error) {
        report.errors.push({ scenario: scenario.name, error: error.stack || String(error) });
      }
    }
  } finally {
    await browser.close();
    server.close();
  }
  const reference = report.scenarios.find(x => x.scenario === 'serial-reference');
  if (!reference) report.errors.push({ scenario: 'reference', error: 'missing serial reference result' });
  for (const row of report.scenarios) {
    const failures = [];
    if (reference) {
      if (row.samples !== reference.samples) failures.push(`samples ${row.samples} !== ${reference.samples}`);
      if (row.wavHash !== reference.wavHash) failures.push(`wavHash ${row.wavHash} !== ${reference.wavHash}`);
      if (JSON.stringify(row.acousticCodes) !== JSON.stringify(reference.acousticCodes)) failures.push('acoustic codes differ from serial reference');
      if (JSON.stringify(row.stopFlags) !== JSON.stringify(reference.stopFlags)) failures.push('stop flags differ from serial reference');
    }
    if (row.wallMS <= 0 || !(row.synthesisMS > 0)) failures.push('missing timing');
    if (row.consoleErrors.length || row.pageErrors.length || row.failedRequests.length) failures.push(`browser errors: ${JSON.stringify({ consoleErrors: row.consoleErrors, pageErrors: row.pageErrors, failedRequests: row.failedRequests })}`);
    const runtime = row.runtime || {};
    const backbone = runtime.backbone || {};
    const expected = row.expected || {};
    if (expected.mode && backbone.mode !== expected.mode) failures.push(`mode ${backbone.mode} !== ${expected.mode}`);
    if (expected.modes && !expected.modes.includes(backbone.mode)) failures.push(`mode ${backbone.mode} not in ${expected.modes.join('/')}`);
    if (expected.onnx !== undefined && runtime.threads !== expected.onnx) failures.push(`onnx threads ${runtime.threads} !== ${expected.onnx}`);
    if (expected.active !== undefined && backbone.active !== expected.active) failures.push(`active ${backbone.active} !== ${expected.active}`);
    if (expected.configured !== undefined && backbone.configuredThreads !== expected.configured) failures.push(`configured ${backbone.configuredThreads} !== ${expected.configured}`);
    if (expected.observed !== undefined && backbone.observedWorkers !== expected.observed) failures.push(`observed ${backbone.observedWorkers} !== ${expected.observed}`);
    if (expected.failures !== undefined && backbone.failures !== expected.failures) failures.push(`failures ${backbone.failures} !== ${expected.failures}`);
    if (expected.minFailures !== undefined && !(backbone.failures >= expected.minFailures)) failures.push(`failures ${backbone.failures} < ${expected.minFailures}`);
    if (row.scenario === 'non-isolated-fallback' && row.crossOriginIsolated) failures.push('non-isolated scenario unexpectedly crossOriginIsolated');
    if (row.scenario === 'cancel-pool-user' && !row.cancelledByTest) failures.push('user cancellation was not invoked');
    row.pass = failures.length === 0;
    row.failures = failures;
    if (!row.pass) report.errors.push({ scenario: row.scenario, failures });
  }
  report.passed = report.scenarios.filter(x => x.pass).length;
  report.total = report.scenarios.length;
  fs.writeFileSync(OUT_FILE, JSON.stringify(report, null, 2));
  console.log(JSON.stringify({
    output: OUT_FILE,
    passed: report.passed,
    total: report.total,
    rows: report.scenarios.map(x => ({
      scenario: x.scenario,
      pass: x.pass,
      mode: x.runtime?.backbone?.mode,
      active: x.runtime?.backbone?.active,
      configured: x.runtime?.backbone?.configuredThreads,
      observed: x.runtime?.backbone?.observedWorkers,
      failures: x.runtime?.backbone?.failures,
      wallMS: Math.round(x.wallMS),
      synthesisMS: Math.round(x.synthesisMS),
      realTime: x.realTime,
      failuresDetail: x.failures,
    })),
    errors: report.errors,
  }, null, 2));
  if (report.passed !== report.total || report.errors.length) process.exitCode = 1;
})().catch(error => { console.error(error.stack || error); process.exitCode = 1; });
