'use strict';

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const ADB = 'C:/Users/one/AppData/Local/Microsoft/WinGet/Packages/Google.PlatformTools_Microsoft.Winget.Source_8wekyb3d8bbwe/platform-tools/adb.exe';
const READER_PUBLIC = 'F:/temp/user/opencode/vieneu-v75-reader/public';
const OUT_FILE = path.join(__dirname, 'V7.5-Bench-phone.json');
const SENTENCE = 'Xin chào, hôm nay trời đẹp quá.';
const VOICE = 'Adam';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.bin': 'application/octet-stream',
};

const BENCH_HTML = `<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VieNeu Phone GPU vs CPU Benchmark</title>
<style>
  body { font: 15px/1.45 system-ui; padding: 18px; background: #101916; color: #e8f5ee; }
  pre { background: #172621; padding: 12px; border-radius: 10px; overflow: auto; white-space: pre-wrap; word-break: break-word; }
</style>
<h2>VieNeu V7.5 Phone Benchmark</h2>
<div id="status">Starting…</div>
<pre id="out"></pre>
<script type="module">
const statusEl = document.getElementById('status');
const outEl = document.getElementById('out');
const log = (m) => { statusEl.textContent = m; console.log('[phone-bench]', m); };

async function runMode(mod, label, cpuOnly) {
  log(label + ': loading model…');
  let lastDetails = null;
  const t0 = performance.now();
  const model = await mod.loadVieneuModel((m, p, b, d) => { if (d) lastDetails = d; log(label + ': ' + m + ' (' + p + '%)'); }, cpuOnly);
  const readyMS = performance.now() - t0;
  const ctrl = new AbortController();
  log(label + ': cold synthesis…');
  const t1 = performance.now();
  const pcm1 = await model.synthesize(${JSON.stringify(SENTENCE)}, ${JSON.stringify(VOICE)}, ctrl.signal, () => {});
  const coldSynthMS = performance.now() - t1;
  log(label + ': warm synthesis…');
  const t2 = performance.now();
  const pcm2 = await model.synthesize(${JSON.stringify(SENTENCE)}, ${JSON.stringify(VOICE)}, ctrl.signal, () => {});
  const warmSynthMS = performance.now() - t2;
  await model.dispose();
  return {
    mode: label,
    cpuOnly,
    readyMS: Math.round(readyMS),
    coldSynthMS: Math.round(coldSynthMS),
    coldFirstCompleteMS: Math.round(readyMS + coldSynthMS),
    warmSynthMS: Math.round(warmSynthMS),
    samples1: pcm1.length,
    samples2: pcm2.length,
    durationSec: +(pcm1.length / 48000).toFixed(2),
    details: lastDetails,
  };
}

async function main() {
  const report = {
    userAgent: navigator.userAgent,
    hardwareConcurrency: navigator.hardwareConcurrency || null,
    deviceMemoryGB: navigator.deviceMemory || null,
    webgpuAvailable: !!navigator.gpu,
    adapter: null,
    results: [],
    errors: [],
    timestamp: new Date().toISOString(),
  };

  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        const info = adapter.info || {};
        report.adapter = {
          vendor: info.vendor || null,
          architecture: info.architecture || null,
          device: info.device || null,
          description: info.description || null,
          isFallbackAdapter: !!info.isFallbackAdapter,
          features: Array.from(adapter.features || []),
        };
      }
    } catch (e) {
      report.errors.push('requestAdapter: ' + (e?.message || e));
    }
  }

  const mod = await import('/vieneu-turbo/engine.js');

  // 1. CPU-only benchmark
  try {
    report.results.push(await runMode(mod, 'CPU (WASM)', true));
  } catch (e) {
    report.errors.push('CPU: ' + (e?.message || e));
  }

  // 2. GPU benchmark (if WebGPU available)
  if (navigator.gpu && report.adapter) {
    try {
      report.results.push(await runMode(mod, 'GPU (WebGPU)', false));
    } catch (e) {
      report.errors.push('GPU: ' + (e?.message || e));
    }
  }

  outEl.textContent = JSON.stringify(report, null, 2);
  log('Done! Sending results to PC…');
  await fetch('/__phone_result', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(report),
  });
  log('Done! Results sent to PC.');
}

main().catch(async (e) => {
  const err = { fatal: e?.stack || String(e), userAgent: navigator.userAgent };
  outEl.textContent = JSON.stringify(err, null, 2);
  log('Error: ' + (e?.message || e));
  await fetch('/__phone_result', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(err),
  }).catch(() => {});
});
</script>`;

function adb(...args) {
  const r = spawnSync(ADB, args, { encoding: 'utf8' });
  if (r.stdout?.trim()) console.log('[adb]', r.stdout.trim());
  if (r.stderr?.trim()) console.error('[adb]', r.stderr.trim());
  return r;
}

async function main() {
  let resolveDone;
  const donePromise = new Promise((r) => { resolveDone = r; });

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/__phone_bench') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(BENCH_HTML);
      return;
    }
    if (urlPath === '/__phone_result' && req.method === 'POST') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const body = Buffer.concat(chunks).toString('utf8');
        fs.writeFileSync(OUT_FILE, body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end('{"ok":true}');
        resolveDone(JSON.parse(body));
      });
      return;
    }
    const rel = decodeURIComponent(urlPath).replace(/^\/+/, '');
    const full = path.join(READER_PUBLIC, rel);
    if (!full.startsWith(path.resolve(READER_PUBLIC)) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.writeHead(404);
      res.end('Not found');
      return;
    }
    const ext = path.extname(full).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
    fs.createReadStream(full).pipe(res);
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  console.log(`Serving read-only on http://127.0.0.1:${port}/__phone_bench`);

  adb('start-server');
  const rev = adb('reverse', `tcp:${port}`, `tcp:${port}`);
  if (rev.status !== 0) {
    // Try connecting explicitly to discovered mDNS address if needed
    adb('connect', '192.168.1.19:40465');
    adb('reverse', `tcp:${port}`, `tcp:${port}`);
  }
  adb('shell', 'am', 'start', '-a', 'android.intent.action.VIEW', '-d', `http://localhost:${port}/__phone_bench`, 'com.android.chrome');

  console.log('Waiting for phone benchmark to complete (timeout 180s)…');
  const timeout = new Promise((_, reject) => setTimeout(() => reject(new Error('Phone benchmark timed out after 180s')), 180000));
  try {
    const data = await Promise.race([donePromise, timeout]);
    console.log('\n=== PHONE BENCHMARK RESULTS ===');
    console.log('User-Agent:', data.userAgent);
    console.log('WebGPU:', data.webgpuAvailable, 'Adapter:', JSON.stringify(data.adapter));
    if (data.results?.length) console.table(data.results);
    if (data.errors?.length) console.log('Errors:', data.errors);
    if (data.fatal) console.error('Fatal:', data.fatal);
    console.log(`Saved ${OUT_FILE}`);
  } finally {
    adb('reverse', '--remove', `tcp:${port}`);
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
