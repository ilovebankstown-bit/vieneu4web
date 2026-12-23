'use strict';

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('F:/Projects/RopeKnotSimulator/node_modules/playwright-core');

const READER_PUBLIC = 'F:/temp/user/opencode/vieneu-v75-reader/public';
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const LUIDS = { nvidia: '0,59893', amd: '0,62775' };
const OUT_FILE = path.join(__dirname, 'V7.5-PC-Same-Profile.json');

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

function patchEngineOpt(source) {
  const oldVal = "const validated=(info?.vendor==='amd'&&info?.architecture==='gcn-4')||(info?.vendor==='nvidia'&&info?.architecture==='pascal');";
  const newVal = "const validated=Boolean(adapter&&!info?.isFallbackAdapter&&(adapter.limits?.maxComputeInvocationsPerWorkgroup??0)>=256);";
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
      const capable=!backbone.info.isFallbackAdapter;
      if(capable){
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

async function runCard(baseUrl, card) {
  const browser = await chromium.launch({
    headless: true,
    executablePath: CHROME,
    args: [
      '--enable-unsafe-webgpu',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--disable-backgrounding-occluded-windows',
      `--use-adapter-luid=${LUIDS[card]}`,
    ],
  });
  try {
    const page = await browser.newPage();
    await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
    const data = await page.evaluate(async ({ texts, voice }) => {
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
        const mod = await import(url);
        let details = null;
        const t0 = performance.now();
        const model = await mod.loadVieneuModel((_m, _p, _b, d) => { if (d) details = d; }, cpuOnly);
        const readyMS = Math.round(performance.now() - t0);
        const runs = [];
        for (const item of texts) {
          const t1 = performance.now();
          const pcm = await model.synthesize(item.text, voice, new AbortController().signal, () => {});
          const synthMS = Math.round(performance.now() - t1);
          const s = stats(pcm);
          const rtf = s.durationSec > 0 ? +(synthMS / (s.durationSec * 1000)).toFixed(2) : null;
          runs.push({ name: item.name, synthMS, rtf, ...s });
        }
        await model.dispose();
        return { mode: label, readyMS, details, runs };
      }

      const info = (await (await navigator.gpu.requestAdapter()).info) || {};
      const results = [];
      for (const [label, url, cpuOnly] of [
        ['GPU Opt (V7.5 B)', '/vieneu-turbo/engine-opt.js', false],
        ['GPU Standard', '/vieneu-turbo/engine.js', false],
        ['CPU (WASM)', '/vieneu-turbo/engine.js', true],
      ]) {
        results.push(await testMode(label, url, cpuOnly));
      }
      return { adapter: { vendor: info.vendor || null, architecture: info.architecture || null }, results };
    }, { texts: TEXTS, voice: VOICE });
    return { card, luid: LUIDS[card], ...data };
  } finally {
    await browser.close();
  }
}

async function main() {
  const rawEngine = fs.readFileSync(path.join(READER_PUBLIC, 'vieneu-turbo/engine.js'), 'utf8');
  const optEngine = patchEngineOpt(rawEngine);

  const server = http.createServer((req, res) => {
    const u = new URL(req.url || '/', 'http://127.0.0.1');
    if (u.pathname === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end('<!doctype html><title>V7.5 PC Same Profile</title>');
      return;
    }
    if (u.pathname === '/vieneu-turbo/engine-opt.js') {
      res.writeHead(200, { 'Content-Type': 'text/javascript; charset=utf-8' });
      res.end(optEngine);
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
  const baseUrl = `http://127.0.0.1:${port}`;
  try {
    const cards = [];
    for (const card of ['nvidia', 'amd']) {
      console.log(`Running same phone profile on PC (${card})…`);
      const res = await runCard(baseUrl, card);
      cards.push(res);
      console.log(`\n=== ${card.toUpperCase()} (${JSON.stringify(res.adapter)}) ===`);
      for (const r of res.results) {
        console.log(`${r.mode} | ready=${r.readyMS}ms | details=${JSON.stringify(r.details)}`);
        console.table(r.runs);
      }
    }
    const output = {
      format: 'v75-pc-same-profile-v1',
      texts: TEXTS,
      voice: VOICE,
      timestamp: new Date().toISOString(),
      cards,
    };
    fs.writeFileSync(OUT_FILE, JSON.stringify(output, null, 2));
    console.log(`\nSaved ${OUT_FILE}`);
  } finally {
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
