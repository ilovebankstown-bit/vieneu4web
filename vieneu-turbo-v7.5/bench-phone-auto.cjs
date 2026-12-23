'use strict';

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const ADB = 'C:/Users/one/AppData/Local/Microsoft/WinGet/Packages/Google.PlatformTools_Microsoft.Winget.Source_8wekyb3d8bbwe/platform-tools/adb.exe';
const READER_PUBLIC = 'F:/temp/user/opencode/vieneu-v75-reader/public';
const PHONE_ADDR = '192.168.1.19:40465';
const OUT_FILE = path.join(__dirname, 'V7.5-Phone-Auto-Bench.json');

const TEXTS = [
  { name: 'short', text: 'Xin chào, hôm nay trời đẹp quá.' },
  { name: 'long', text: 'Xin chào, hôm nay trời đẹp quá. Tôi đang kiểm tra tốc độ tạo giọng nói tiếng Việt trực tiếp trên điện thoại bằng WebGPU.' },
];
const VOICE = 'Adam';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.bin': 'application/octet-stream',
};

function patchEngineForAdreno(source) {
  const oldVal = "const validated=(info?.vendor==='amd'&&info?.architecture==='gcn-4')||(info?.vendor==='nvidia'&&info?.architecture==='pascal');";
  const newVal = "const validated=(info?.vendor==='amd'&&info?.architecture==='gcn-4')||(info?.vendor==='nvidia'&&info?.architecture==='pascal')||(info?.vendor==='qualcomm');";
  if (!source.includes(oldVal)) throw new Error('validated check not found');
  let patched = source.replace(oldVal, newVal);

  const startMarker = '   const initAudio=async()=>{';
  const endMarker = "   const details=()=>({synthesis:device==='cpu'?'cpu':gpuAcoustic?'optimized-gpu':'standard-gpu',decoder:gpuDecoder?'webgpu-wasm':'cpu'});";
  const s = patched.indexOf(startMarker);
  const e = patched.indexOf(endMarker, s);
  if (s < 0 || e < 0) throw new Error('initAudio block not found');

  const replacement = `   const coordinator={
    queue:Promise.resolve(),sessions:new Map(),active:0,peak:0,
    acquire(key,factory){
     if(this.sessions.has(key))return this.sessions.get(key);
     const run=async()=>{this.active++;if(this.active>this.peak)this.peak=this.active;try{return await factory();}finally{this.active--;}};
     const task=this.queue.then(run,run);
     this.sessions.set(key,task);
     this.queue=task.catch(()=>{});
     task.catch(()=>{if(this.sessions.get(key)===task)this.sessions.delete(key);});
     return task;
    },
   };
   const ensureCPUAudio=async()=>{
    if(!ac)ac=await coordinator.acquire('cpu-acoustic',()=>ort.InferenceSession.create(acousticGraph,{executionProviders:['wasm']}));
    if(!decoder)decoder=await coordinator.acquire('cpu-decoder',()=>ort.InferenceSession.create(decoderGraph,{executionProviders:['wasm']}));
   };
   let device=!cpuOnly&&navigator.gpu?'gpu':'cpu';
   const initBackbone=async()=>{
    try{await startBackbone(device,weights)}catch(error){
     if(device==='cpu')throw error;
     device='cpu';
     report('Starting Turbo CPU/WASM',97);
     await startBackbone(device,await loadBackbone(report));
    }
   };
   const createGPUDecoder=async()=>{
    try{
     return await coordinator.acquire('gpu-decoder',()=>ort.InferenceSession.create(decoderGraph,{executionProviders:['webgpu','wasm']}));
    }catch(error){console.warn('GPU decoder failed:',error);return undefined;}
   };
   if(device==='gpu'){
    const decP=createGPUDecoder();
    await initBackbone();
    if(device==='gpu'&&backbone instanceof TurboGPU){
     try{
      const nvidia=backbone.info.vendor==='nvidia'&&backbone.info.architecture==='pascal';
      const amd=backbone.info.vendor==='amd'&&backbone.info.architecture==='gcn-4';
      const qcom=backbone.info.vendor==='qualcomm';
      if(amd||nvidia||qcom){
       const selected=backbone;
       const settings={sampling:nvidia?'bitonic':'fused',prefix:true};
       const acoustic=new AcousticGPU();gpuAcoustic=acoustic;
       const projection=async()=>{
        const [choice,prefill,hybrid]=await Promise.all([
         selected.candidate(nvidia?512:64,nvidia?32:16,false),
         selected.preparePrefill64(...(nvidia?[8,64,64]:[8,256,32])),
         nvidia?Promise.all(Object.entries({qkv:32,attentionOut:64,gateUp:512,down:128}).map(async ([kind,size])=>[kind,await selected.projectionCandidate63(kind,{size,width:32,accum:1,load:4,reduction:'tree'})])):Promise.resolve([]),
        ]);
        selected.choice=choice;selected.prefill64=prefill;selected.hybrid=Object.fromEntries(hybrid);selected.v64Settings=settings;
       };
       const audio=async()=>{await acoustic.init('tile8-merge-int',selected,false,{api,weightsBase,heads,acousticGraph});await acoustic.prepare64(settings);};
       await Promise.all([projection(),audio()]);
      }
     }catch(error){
      console.warn('Optimized GPU unavailable on phone, falling back:',error);
      gpuAcoustic?.dispose();gpuAcoustic=undefined;
      const d=await decP.catch(()=>undefined);
      if(d)await d.release().catch(()=>{});
      backbone.close();
      backbone=new StandardTurboGPU();
      try{const std=await loadBackbone(report);await backbone.init(std.projections,std.data,4);}catch{
       device='cpu';
       report('Starting Turbo CPU/WASM',97);
       await startBackbone(device,await loadBackbone(report));
      }
     }
    }
    gpuDecoder=await decP;
    if(device==='cpu'||!gpuDecoder){await ensureCPUAudio();}
   }else{
    await initBackbone();
    await ensureCPUAudio();
   }
`;
  return patched.slice(0, s) + replacement + patched.slice(e);
}

const AUTO_HTML = `<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VieNeu Phone Auto Benchmark</title>
<style>
  body { font: 14px/1.45 system-ui; padding: 16px; background: #0f1714; color: #e8f5ee; }
  pre { background: #16231e; padding: 10px; border-radius: 10px; white-space: pre-wrap; word-break: break-word; }
</style>
<h3>VieNeu V7.5 · Auto Phone Test</h3>
<div id="status">Starting…</div>
<pre id="out"></pre>
<script type="module">
const status = m => { document.getElementById('status').textContent = m; fetch('/__progress?m=' + encodeURIComponent(m)).catch(()=>{}); };
const TEXTS = ${JSON.stringify(TEXTS)};
const VOICE = ${JSON.stringify(VOICE)};

function stats(pcm) {
  let peak = 0, sq = 0, finite = true;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) { finite = false; break; }
    const a = Math.abs(v);
    if (a > peak) peak = a;
    sq += v * v;
  }
  const rms = pcm.length ? Math.sqrt(sq / pcm.length) : 0;
  return { samples: pcm.length, durationSec: +(pcm.length / 48000).toFixed(2), finite, peak: +peak.toFixed(4), rms: +rms.toFixed(4) };
}

async function testMode(label, url, cpuOnly) {
  status(label + ': loading…');
  const mod = await import(url);
  let details = null;
  const t0 = performance.now();
  const model = await mod.loadVieneuModel((m, p, _b, d) => { if (d) details = d; }, cpuOnly);
  const readyMS = Math.round(performance.now() - t0);
  const runs = [];
  for (const item of TEXTS) {
    status(label + ': generating ' + item.name + '…');
    const t1 = performance.now();
    const pcm = await model.synthesize(item.text, VOICE, new AbortController().signal, () => {});
    const synthMS = Math.round(performance.now() - t1);
    const s = stats(pcm);
    const rtf = s.durationSec > 0 ? +(synthMS / (s.durationSec * 1000)).toFixed(2) : null;
    runs.push({ name: item.name, synthMS, rtf, ...s });
  }
  await model.dispose();
  return { mode: label, readyMS, details, runs };
}

async function main() {
  const report = {
    userAgent: navigator.userAgent,
    adapter: null,
    results: [],
    errors: [],
    timestamp: new Date().toISOString(),
  };
  if (navigator.gpu) {
    const a = await navigator.gpu.requestAdapter();
    if (a) {
      const info = a.info || {};
      report.adapter = { vendor: info.vendor || null, architecture: info.architecture || null, isFallbackAdapter: !!info.isFallbackAdapter };
    }
  }
  for (const [label, url, cpuOnly] of [
    ['GPU Opt (V7.5 B)', '/vieneu-turbo/engine-opt.js', false],
    ['GPU Standard', '/vieneu-turbo/engine.js', false],
    ['CPU (WASM)', '/vieneu-turbo/engine.js', true],
  ]) {
    try {
      report.results.push(await testMode(label, url, cpuOnly));
    } catch (e) {
      report.errors.push({ mode: label, error: e?.message || String(e), stack: e?.stack || null });
    }
  }
  document.getElementById('out').textContent = JSON.stringify(report, null, 2);
  status('Done! Sent results to PC.');
  await fetch('/__done', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(report) });
}

main().catch(async e => {
  const err = { fatal: e?.stack || String(e) };
  document.getElementById('out').textContent = JSON.stringify(err, null, 2);
  await fetch('/__done', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(err) }).catch(()=>{});
});
</script>`;

function adb(...args) {
  const r = spawnSync(ADB, args, { encoding: 'utf8' });
  if (r.stdout?.trim()) console.log('[adb]', r.stdout.trim());
  if (r.stderr?.trim()) console.error('[adb]', r.stderr.trim());
  return r;
}

async function main() {
  const rawEngine = fs.readFileSync(path.join(READER_PUBLIC, 'vieneu-turbo/engine.js'), 'utf8');
  const optEngine = patchEngineForAdreno(rawEngine);

  let resolveDone;
  const donePromise = new Promise((r) => { resolveDone = r; });

  const server = http.createServer((req, res) => {
    const u = new URL(req.url || '/', 'http://127.0.0.1');
    if (u.pathname === '/__auto') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(AUTO_HTML);
      return;
    }
    if (u.pathname === '/__progress') {
      console.log('[phone]', u.searchParams.get('m'));
      res.writeHead(200);
      res.end('ok');
      return;
    }
    if (u.pathname === '/vieneu-turbo/engine-opt.js') {
      res.writeHead(200, { 'Content-Type': 'text/javascript; charset=utf-8' });
      res.end(optEngine);
      return;
    }
    if (u.pathname === '/__done' && req.method === 'POST') {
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
    const rel = decodeURIComponent(u.pathname).replace(/^\/+/, '');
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
  adb('start-server');
  adb('connect', PHONE_ADDR);
  adb('reverse', `tcp:${port}`, `tcp:${port}`);
  adb('shell', 'am', 'start', '-a', 'android.intent.action.VIEW', '-d', `http://localhost:${port}/__auto`, 'com.android.chrome');

  console.log(`Waiting for auto phone benchmark on port ${port}…`);
  const timeout = new Promise((_, reject) => setTimeout(() => reject(new Error('Timed out after 180s')), 180000));
  try {
    const data = await Promise.race([donePromise, timeout]);
    console.log('\n=== PHONE AUTO RESULTS ===');
    console.log('Adapter:', JSON.stringify(data.adapter));
    for (const r of data.results || []) {
      console.log(`\n${r.mode} | ready=${r.readyMS}ms | details=${JSON.stringify(r.details)}`);
      console.table(r.runs);
    }
    if (data.errors?.length) console.log('Errors:', data.errors);
    if (data.fatal) console.log('Fatal:', data.fatal);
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
