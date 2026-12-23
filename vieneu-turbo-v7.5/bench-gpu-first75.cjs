'use strict';

// Real-hardware V7.5 benchmark harness for Arms A, B, C, D, and CPU-only.
// Serves the reader's public/ directory read-only over an ephemeral local HTTP
// server and injects the V7.5 GPU-first initialization patch in-memory via
// Playwright page.route — never modifying the source reader directory.

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('F:/Projects/RopeKnotSimulator/node_modules/playwright-core');

const READER_PUBLIC = 'F:/temp/user/opencode/vieneu-v75-reader/public';
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const LUIDS = { nvidia: '0,59893', amd: '0,62775' };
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

function startServer(rootDir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      if (urlPath === '/') {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end('<!doctype html><title>V7.5 GPU-first bench</title>');
        return;
      }
      const rel = decodeURIComponent(urlPath).replace(/^\/+/, '');
      const full = path.join(rootDir, rel);
      if (!full.startsWith(path.resolve(rootDir)) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = path.extname(full).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      fs.createReadStream(full).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      resolve({ server, baseUrl: `http://127.0.0.1:${port}` });
    });
  });
}

function patchEngineForArm(source, arm) {
  if (arm === 'A' || arm === 'cpu') {
    // Arm A: exact unmodified V7.3 production engine.
    // cpu: called with loadVieneuModel(report, true).
    return source;
  }

  // Arms B, C, D: GPU-first initialization with serialized SessionCoordinator
  // and lazy CPU fallback (standalone CPU sessions deferred until fallback).
  const startMarker = '   const initAudio=async()=>{';
  const endMarker = "   const details=()=>({synthesis:device==='cpu'?'cpu':gpuAcoustic?'optimized-gpu':'standard-gpu',decoder:gpuDecoder?'webgpu-wasm':'cpu'});";
  const startIdx = source.indexOf(startMarker);
  const endIdx = source.indexOf(endMarker, startIdx);
  if (startIdx < 0 || endIdx < 0) {
    throw new Error(`Could not locate initAudio block in reader engine.js (start=${startIdx}, end=${endIdx})`);
  }

  const doWarmup = arm === 'C';
  const earlyGen = arm === 'D';

  const replacement = `   // V7.5 SessionCoordinator: serializes all ONNX InferenceSession.create calls.
   const coordinator={
    queue:Promise.resolve(),sessions:new Map(),active:0,peak:0,
    acquire(key,factory){
     if(this.sessions.has(key))return this.sessions.get(key);
     const run=async()=>{
      this.active++;if(this.active>this.peak)this.peak=this.active;
      try{return await factory();}finally{this.active--;}
     };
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
    let session;
    try{
     session=await coordinator.acquire('gpu-decoder',()=>ort.InferenceSession.create(decoderGraph,{executionProviders:['webgpu','wasm']}));
    }catch{return undefined;}
    ${doWarmup ? `try{
     const feed={audio_codes:tensor('int32',new Int32Array(24*16),[1,24,16]),audio_code_lengths:tensor('int32',Int32Array.of(24),[1])};
     try{const outputs=await session.run(feed);for(const value of Object.values(outputs))value.dispose?.();}
     finally{for(const value of Object.values(feed))value.dispose?.();}
    }catch(error){console.warn('V7.5 Arm C warmup skipped:',error);}` : '// Arm B/D: defer synthetic warmup.'}
    return session;
   };
   globalThis.__v75meta={arm:${JSON.stringify(arm)},cpuSessionsCreatedAtInit:false,peakSessionCreations:0};
   let gpuDecoderPromise=null;
   report('Starting Turbo GPU-first runtime',95);
   if(device==='gpu'){
    const t0=performance.now();
    // 1. Start GPU backbone and GPU decoder concurrently; defer CPU sessions.
    gpuDecoderPromise=createGPUDecoder().then(s=>{globalThis.__v75meta.gpuDecoderReadyMS=performance.now()-t0;return s;});
    await initBackbone();
    globalThis.__v75meta.backboneReadyMS=performance.now()-t0;
    if(device==='gpu'&&backbone instanceof TurboGPU){
     try{
      const nvidia=backbone.info.vendor==='nvidia'&&backbone.info.architecture==='pascal';
      const amd=backbone.info.vendor==='amd'&&backbone.info.architecture==='gcn-4';
      if(amd||nvidia){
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
       globalThis.__v75meta.gpuAcousticReadyMS=performance.now()-t0;
      }
     }catch(error){
      gpuAcoustic?.dispose();gpuAcoustic=undefined;
      const d=await gpuDecoderPromise.catch(()=>undefined);
      if(d){await d.release().catch(()=>{});}
      gpuDecoderPromise=null;
      backbone.close();
      backbone=new StandardTurboGPU();
      try{const standard=await loadBackbone(report);await backbone.init(standard.projections,standard.data,4)}catch{
       device='cpu';
       report('Starting Turbo CPU/WASM',97);
       await startBackbone(device,await loadBackbone(report));
      }
     }
    }
    if(${earlyGen ? 'false' : 'true'}&&gpuDecoderPromise){
     gpuDecoder=await gpuDecoderPromise;
    }
    if(device==='cpu'||(!gpuDecoderPromise&&!gpuDecoder)){
     // Lazy serialized CPU fallback only if GPU path or GPU decoder failed.
     globalThis.__v75meta.cpuSessionsCreatedAtInit=true;
     await ensureCPUAudio();
    }
    globalThis.__v75meta.peakSessionCreations=coordinator.peak;
   }else{
    await initBackbone();
    globalThis.__v75meta.cpuSessionsCreatedAtInit=true;
    await ensureCPUAudio();
    globalThis.__v75meta.peakSessionCreations=coordinator.peak;
   }
   const ensureDecoderReady=async()=>{
    if(!gpuDecoder&&gpuDecoderPromise){gpuDecoder=await gpuDecoderPromise;gpuDecoderPromise=null;}
    if(!gpuDecoder&&!decoder){await ensureCPUAudio();}
   };
`;

  let patched = source.slice(0, startIdx) + replacement + source.slice(endIdx);
  // Ensure Arm D awaits gpuDecoderPromise before decoding frames.
  const decodeStart = 'async function decodeFrames(';
  const idxDecode = patched.indexOf(decodeStart);
  if (idxDecode >= 0 && earlyGen) {
    const bodyStart = patched.indexOf('{', idxDecode) + 1;
    patched = patched.slice(0, bodyStart) + ' if(!gpuDecoder&&!decoder&&globalThis.__v75ensureDecoder)await globalThis.__v75ensureDecoder();' + patched.slice(bodyStart);
  }
  patched = patched.replace(
    'const ensureDecoderReady=async()=>{',
    'const ensureDecoderReady=globalThis.__v75ensureDecoder=async()=>{'
  );
  return patched;
}

function median(vals) {
  if (!vals.length) return null;
  const s = vals.slice().sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

async function runArm(baseUrl, card, arm, trials) {
  const luid = LUIDS[card];
  const rawEngine = fs.readFileSync(path.join(READER_PUBLIC, 'vieneu-turbo/engine.js'), 'utf8');
  const patchedEngine = patchEngineForArm(rawEngine, arm);
  const runs = [];

  for (let i = 0; i < trials; i++) {
    const browser = await chromium.launch({
      headless: true,
      executablePath: CHROME,
      args: [
        '--enable-unsafe-webgpu',
        '--disable-background-timer-throttling',
        '--disable-renderer-backgrounding',
        '--disable-backgrounding-occluded-windows',
        `--use-adapter-luid=${luid}`,
      ],
    });
    const run = { trial: i + 1, arm, card, ok: false };
    try {
      const page = await browser.newPage();
      const errors = [];
      page.on('pageerror', (e) => errors.push(e.message));
      if (arm !== 'A' && arm !== 'cpu') {
        await page.route('**/vieneu-turbo/engine.js', (route) =>
          route.fulfill({ status: 200, contentType: 'text/javascript', body: patchedEngine })
        );
      }
      await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
      const evalPromise = page.evaluate(
        async ({ sentence, voice, cpuOnly }) => {
          const mod = await import('/vieneu-turbo/engine.js');
          const t0 = performance.now();
          let lastDetails = null;
          const model = await mod.loadVieneuModel((_m, _p, _b, d) => { if (d) lastDetails = d; }, cpuOnly);
          const readyMS = performance.now() - t0;
          const ctrl = new AbortController();
          const t1 = performance.now();
          const pcm1 = await model.synthesize(sentence, voice, ctrl.signal, () => {});
          const coldSynthMS = performance.now() - t1;
          const t2 = performance.now();
          const pcm2 = await model.synthesize(sentence, voice, ctrl.signal, () => {});
          const warmSynthMS = performance.now() - t2;
          await model.dispose();
          return {
            readyMS,
            coldSynthMS,
            warmSynthMS,
            coldFirstCompleteMS: readyMS + coldSynthMS,
            samples1: pcm1.length,
            samples2: pcm2.length,
            details: lastDetails,
            meta: globalThis.__v75meta || null,
          };
        },
        { sentence: SENTENCE, voice: VOICE, cpuOnly: arm === 'cpu' }
      );
      const timeoutPromise = new Promise((_, reject) =>
        setTimeout(() => reject(new Error('Benchmark trial timed out after 45s')), 45000)
      );
      const res = await Promise.race([evalPromise, timeoutPromise]);
      Object.assign(run, res, { ok: true, errors });
    } catch (err) {
      run.error = err.message;
    } finally {
      await browser.close();
    }
    runs.push(run);
    const label = run.ok
      ? `ready=${run.readyMS.toFixed(0)}ms coldPCM=${run.coldFirstCompleteMS.toFixed(0)}ms warm=${run.warmSynthMS.toFixed(0)}ms`
      : `FAIL: ${run.error}`;
    console.log(`[${card}] Arm ${arm} #${i + 1}/${trials}: ${label}`);
  }

  const okRuns = runs.filter((r) => r.ok);
  return {
    arm,
    card,
    trials,
    successes: okRuns.length,
    failures: trials - okRuns.length,
    readyMedianMS: median(okRuns.map((r) => r.readyMS)),
    coldSynthMedianMS: median(okRuns.map((r) => r.coldSynthMS)),
    coldFirstCompleteMedianMS: median(okRuns.map((r) => r.coldFirstCompleteMS)),
    warmSynthMedianMS: median(okRuns.map((r) => r.warmSynthMS)),
    runs,
  };
}

async function main() {
  const card = process.argv[2] || 'nvidia';
  const trials = Number(process.argv[3] || 3);
  const arms = (process.argv[4] || 'A,B,C,D,cpu').split(',');
  const outPath = process.argv[5] || path.join(__dirname, `V7.5-Bench-${card}.json`);

  const { server, baseUrl } = await startServer(READER_PUBLIC);
  try {
    const summary = [];
    for (const arm of arms) {
      summary.push(await runArm(baseUrl, card, arm, trials));
    }
    const output = {
      format: 'v75-gpu-first-bench-v1',
      card,
      luid: LUIDS[card],
      sentence: SENTENCE,
      voice: VOICE,
      trials,
      timestamp: new Date().toISOString(),
      summary: summary.map(({ runs, ...rest }) => rest),
      arms: summary,
    };
    fs.writeFileSync(outPath, JSON.stringify(output, null, 2));
    console.log(`\nSaved ${outPath}`);
    console.table(output.summary);
  } finally {
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
