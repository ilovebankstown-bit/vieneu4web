'use strict';

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const ADB = 'C:/Users/one/AppData/Local/Microsoft/WinGet/Packages/Google.PlatformTools_Microsoft.Winget.Source_8wekyb3d8bbwe/platform-tools/adb.exe';
const READER_PUBLIC = 'F:/temp/user/opencode/vieneu-v75-reader/public';
const PHONE_ADDR = process.argv[2] || '192.168.1.19:40465';
const PORT = Number(process.argv[3] || 8787);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.bin': 'application/octet-stream',
};

function patchEngineForAdreno(source) {
  // Enable TurboGPU + AcousticGPU on Qualcomm Adreno in addition to AMD/NVIDIA
  const oldVal = "const validated=(info?.vendor==='amd'&&info?.architecture==='gcn-4')||(info?.vendor==='nvidia'&&info?.architecture==='pascal');";
  const newVal = "const validated=(info?.vendor==='amd'&&info?.architecture==='gcn-4')||(info?.vendor==='nvidia'&&info?.architecture==='pascal')||(info?.vendor==='qualcomm');";
  if (!source.includes(oldVal)) throw new Error('validated check not found');
  let patched = source.replace(oldVal, newVal);

  // Also enable the GPU-first Arm B init block for Qualcomm Adreno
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
    }catch{return undefined;}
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
  patched = patched.slice(0, s) + replacement + patched.slice(e);
  return patched;
}

const APP_HTML = `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VieNeu V7.5 Phone Test</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 16px; background: #0f1714; color: #ebf4ef; font: 16px/1.45 system-ui; }
  h2 { margin: 0 0 8px; font-size: 20px; }
  textarea, select { width: 100%; padding: 12px; border-radius: 12px; border: 1px solid #2b4239; background: #16231e; color: inherit; font: 16px/1.4 system-ui; margin: 8px 0; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 8px 0; }
  button { padding: 14px 10px; border: 0; border-radius: 12px; font: 700 15px system-ui; background: #c8f57b; color: #0f1714; cursor: pointer; }
  button.alt { background: #263d34; color: #e8f4ee; }
  button:disabled { opacity: 0.45; }
  #status { margin: 12px 0; padding: 10px 12px; border-radius: 10px; background: #16231e; font-size: 14px; }
  audio { width: 100%; margin: 10px 0; }
  pre { background: #16231e; padding: 10px 12px; border-radius: 10px; font-size: 12px; white-space: pre-wrap; word-break: break-word; }
</style>
<h2>VieNeu V7.5 · Phone Speech Test</h2>
<textarea id="text" rows="3" lang="vi">Xin chào, hôm nay trời đẹp quá. Tôi đang chạy VieNeu trực tiếp trên điện thoại.</textarea>
<select id="voice"><option value="Adam">Adam</option></select>
<div class="row">
  <button id="btnOpt">GPU Opt (V7.5 B)</button>
  <button id="btnStd" class="alt">GPU Standard</button>
</div>
<button id="btnCpu" class="alt" style="width:100%">CPU (WASM)</button>
<div id="status">Tap a button to generate and play Vietnamese speech.</div>
<audio id="player" controls playsinline></audio>
<pre id="log"></pre>
<script type="module">
const $=id=>document.getElementById(id);
let current=null, currentMode=null;

function makeWav(y){
  const b=new ArrayBuffer(44+2*y.length),d=new DataView(b);
  const w=(o,s)=>{for(let i=0;i<s.length;i++)d.setUint8(o+i,s.charCodeAt(i));};
  w(0,'RIFF');w(8,'WAVEfmt ');w(36,'data');
  d.setUint32(4,b.byteLength-8,true);d.setUint32(16,16,true);
  d.setUint32(24,48000,true);d.setUint32(28,96000,true);d.setUint32(40,2*y.length,true);
  d.setUint16(20,1,true);d.setUint16(22,1,true);d.setUint16(32,2,true);d.setUint16(34,16,true);
  for(let i=0;i<y.length;i++){const v=Math.max(-1,Math.min(1,y[i]));d.setInt16(44+2*i,Math.round(v*32767),true);}
  return new Blob([b],{type:'audio/wav'});
}

function setBusy(busy){ $('btnOpt').disabled=$('btnStd').disabled=$('btnCpu').disabled=busy; }

async function run(mode){
  setBusy(true);
  const status=m=>{$('status').textContent=m;};
  try{
    let readyMS=0, details=null;
    const cpuOnly=mode==='cpu';
    const engineUrl=mode==='opt'?'/vieneu-turbo/engine-opt.js':'/vieneu-turbo/engine.js';
    if(currentMode!==mode||!current){
      if(current){ await current.dispose().catch(()=>{}); current=null; }
      status('Loading '+mode+' engine…');
      const mod=await import(engineUrl);
      const t0=performance.now();
      current=await mod.loadVieneuModel((m,p,_b,d)=>{ if(d)details=d; status(m+' ('+p+'%)'); }, cpuOnly);
      readyMS=Math.round(performance.now()-t0);
      currentMode=mode;
    }
    const text=$('text').value.trim();
    const voice=$('voice').value;
    status('Generating speech…');
    const t1=performance.now();
    const pcm=await current.synthesize(text, voice, new AbortController().signal, (m)=>status(m));
    const synthMS=Math.round(performance.now()-t1);
    const dur=+(pcm.length/48000).toFixed(2);
    const rtf=+(synthMS/(dur*1000)).toFixed(2);
    const url=URL.createObjectURL(makeWav(pcm));
    $('player').src=url;
    $('player').play().catch(()=>{});
    const entry={mode,textLen:text.length,readyMS,synthMS,durationSec:dur,rtf,details};
    $('log').textContent=JSON.stringify(entry,null,2)+'\\n\\n'+$('log').textContent;
    status('Done: '+dur+'s audio in '+synthMS+'ms (RTF '+rtf+'×)');
    fetch('/__log',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(entry)}).catch(()=>{});
  }catch(e){
    const msg=e?.message||String(e);
    status('Error: '+msg);
    $('log').textContent='ERROR ('+mode+'): '+(e?.stack||msg)+'\\n\\n'+$('log').textContent;
    fetch('/__log',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode,error:msg})}).catch(()=>{});
  }finally{
    setBusy(false);
  }
}

$('btnOpt').onclick=()=>run('opt');
$('btnStd').onclick=()=>run('std');
$('btnCpu').onclick=()=>run('cpu');

// Populate voices from voices.json
fetch('/vieneu-turbo/voices.json').then(r=>r.json()).then(d=>{
  const sel=$('voice'); sel.innerHTML='';
  for(const v of Object.keys(d.voices)) sel.add(new Option(v,v));
  sel.value='Adam';
}).catch(()=>{});
</script>
</html>`;

function adb(...args) {
  const r = spawnSync(ADB, args, { encoding: 'utf8' });
  if (r.stdout?.trim()) console.log('[adb]', r.stdout.trim());
  if (r.stderr?.trim()) console.error('[adb]', r.stderr.trim());
  return r;
}

const rawEngine = fs.readFileSync(path.join(READER_PUBLIC, 'vieneu-turbo/engine.js'), 'utf8');
const optEngine = patchEngineForAdreno(rawEngine);

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  if (urlPath === '/' || urlPath === '/__phone_app') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(APP_HTML);
    return;
  }
  if (urlPath === '/vieneu-turbo/engine-opt.js') {
    res.writeHead(200, { 'Content-Type': 'text/javascript; charset=utf-8' });
    res.end(optEngine);
    return;
  }
  if (urlPath === '/__log' && req.method === 'POST') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      console.log('[phone]', Buffer.concat(chunks).toString('utf8'));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{"ok":true}');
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

server.listen(PORT, '127.0.0.1', () => {
  console.log(`Phone app server listening on http://127.0.0.1:${PORT}/__phone_app`);
  adb('start-server');
  adb('connect', PHONE_ADDR);
  adb('reverse', `tcp:${PORT}`, `tcp:${PORT}`);
  adb('shell', 'am', 'start', '-a', 'android.intent.action.VIEW', '-d', `http://localhost:${PORT}/__phone_app`, 'com.android.chrome');
  console.log('Ready! Tap a Generate button on your phone to test real Vietnamese speech.');
});
