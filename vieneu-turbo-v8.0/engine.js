let profile=null;
let cpuRuntime80=null;
let cpuPool85=null;
let cpuLayout86={flags:0,extraBytes:0,prepareMS:0};
const adaptiveSettings89=globalThis.V89AdaptiveSettings||null;
let adaptiveChoice89=null;
// Thread globals are an override only when something other than init() set them.
// init() writes its own choice back, and a pool failure then resets them to 1.
let appliedThreads89=null;
function threadOverride89(){
 const backboneThreads=globalThis.V85_BACKBONE_THREADS,onnxThreads=globalThis.V80_CPU_THREADS;
 if(backboneThreads==null&&onnxThreads==null)return null;
 if(appliedThreads89&&appliedThreads89.backboneThreads===backboneThreads&&appliedThreads89.onnxThreads===onnxThreads)return null;
 return {backboneThreads:Number(backboneThreads)||1,onnxThreads:Number(onnxThreads)||1};
}
function requestedThreads89(device=document.getElementById('device').value){
 return threadOverride89()??adaptiveSettings89?.defaultSettings({device})??{backboneThreads:1,onnxThreads:1};
}
// Opt-in (V88_PRODUCTION_WORKER) bridge to one isolated CPU sentence worker. It
// lives for a single Generate: studio.js closes it in its finally block.
let sentenceWorker88=null,sentenceWorkerFailure88=null;
globalThis.__v88CloseProductionWorker=(reason='Generation stopped.')=>{
 const owner=sentenceWorker88;sentenceWorker88=null;sentenceWorkerFailure88=null;
 owner?.fail(Error(reason));
};
function openSentenceWorker88(name){
 const voice=voices[name],opened=performance.now(),urls=[],jobs=new Map();
 const worker=new Worker(new URL('sentence-worker88.js',location.href));
 const owner={voice,worker,jobs,failed:null,initMS:null};
 const makeURL=(data,type='application/octet-stream')=>{const url=URL.createObjectURL(new Blob([data],{type}));urls.push(url);return url;};
 const revoke=()=>{for(const url of urls.splice(0))URL.revokeObjectURL(url);};
 let readyResolve,readyReject;
 const ready=new Promise((resolve,reject)=>{readyResolve=resolve;readyReject=reject;});
 const timer=setTimeout(()=>owner.fail(Error('Sentence worker initialization timed out')),120000);
 // Single exit for init failure, crash, Stop and normal close.
 owner.fail=error=>{
  if(owner.failed)return;
  owner.failed=error;clearTimeout(timer);worker.terminate();revoke();readyReject(error);
  for(const job of jobs.values())job.reject(error);
  jobs.clear();
 };
 worker.onerror=event=>{event.preventDefault?.();owner.fail(Error('Sentence worker crashed: '+(event.message||'script failed to load')));};
 worker.onmessageerror=()=>owner.fail(Error('Sentence worker sent an unreadable message'));
 worker.onmessage=({data:message={}})=>{
  if(message.type==='READY'){clearTimeout(timer);revoke();owner.initMS??=performance.now()-opened;readyResolve();return;}
  if(message.type==='ERROR'&&message.phase==='init'){owner.fail(Error(message.error));return;}
  const job=jobs.get(message.jobId);if(!job)return;
  if(message.type==='START'){job.onStart();return;}
  jobs.delete(message.jobId);
  if(message.type==='RESULT')job.resolve(message);
  else job.reject(Error(message.type==='CANCELLED'?'Generation stopped.':message.error||'Sentence worker failed'));
 };
 owner.ready=ready;ready.catch(()=>{});
 (async()=>{
  const [heads,mixed,acoustic,decoder,ortSource,mjsSource,wasm]=await Promise.all(['heads','mixed','acoustic','decoder','ort','mjs','wasm'].map(asset=>bytes(asset)));
  if(owner.failed)return;
  const assets={'backbone.wasm':makeURL(Uint8Array.from(atob(SIMD_BINARY),c=>c.charCodeAt(0))),'heads.bin':makeURL(heads[1]),'mixed.bin':makeURL(mixed[1]),'acoustic.onnx':makeURL(acoustic[1]),'decoder.onnx':makeURL(decoder[1]),'ort.wasm':makeURL(wasm[1])};
  const config={ortModuleUrl:makeURL(ortSource[1],'text/javascript'),ortMjsUrl:makeURL(mjsSource[1],'text/javascript'),ortWasm:assets['ort.wasm'],bits:4,vocab:tokenizer.vocab,merges:tokenizer.merges,voiceAnchor:Float32Array.from(voice[0]),voiceCodes:voice[1].map(row=>Array.from(row)),mixedMetadata:mixed[0]};
  worker.postMessage({type:'INIT',moduleUrl:new URL('sentence-state-worker88.mjs',location.href).href,assets,config});
 })().catch(owner.fail);
 return owner;
}
globalThis.__v88RunProductionWorkerSentence=async(ph,name,seed,temp,abort=()=>false,progress=()=>{})=>{
 if(!globalThis.V88_PRODUCTION_WORKER)throw Error('production sentence worker is not enabled');
 if(abort())throw Error('Generation stopped.');
 // One failure is final for this Generate; later sentences go straight to serial.
 if(sentenceWorkerFailure88)throw sentenceWorkerFailure88;
 if(sentenceWorker88&&sentenceWorker88.voice!==voices[name])globalThis.__v88CloseProductionWorker('Voice changed');
 const reused=Boolean(sentenceWorker88);
 let owner=null;
 // Stop terminates the worker at once, during initialization as well as a run.
 const poll=setInterval(()=>{if(abort())owner?.fail(Error('Generation stopped.'));},10);
 try{
  owner=sentenceWorker88??=openSentenceWorker88(name);
  if(!reused)progress('Starting isolated CPU worker');
  await owner.ready;
  if(owner.failed)throw owner.failed;
  const jobId='ui-'+Date.now()+'-'+Math.random().toString(36).slice(2),started=performance.now();
  const result=await new Promise((resolve,reject)=>{
   owner.jobs.set(jobId,{resolve,reject,onStart:()=>progress('Generating in isolated CPU worker')});
   owner.worker.postMessage({type:'RUN',jobId,index:0,job:{phonemes:ph,seed:seed>>>0,temperature:temp}});
  });
  if(abort())throw Error('Generation stopped.');
  const flat=Array.from(result.codes),frames=[];
  for(let i=0;i<flat.length;i+=16)frames.push(flat.slice(i,i+16));
  return {y:result.pcm,ended:result.ended,frames,resources:result.resources,initMS:reused?0:owner.initMS,runMS:performance.now()-started};
 }catch(error){
  if(!abort())sentenceWorkerFailure88=error;
  owner?.fail(error);if(sentenceWorker88===owner)sentenceWorker88=null;
  throw error;
 }finally{clearInterval(poll);}
};
function adaptiveStorage89(){try{return globalThis.localStorage||null;}catch{return null;}}
globalThis.__v80RuntimeSnapshot=()=>({
 wasmMemoryBytes:api?.memory?.buffer?.byteLength??0,
 cpuRuntime:cpuRuntime80?JSON.parse(JSON.stringify(cpuRuntime80)):null,
 cpuLayout86:{...cpuLayout86},
 adaptiveSettings89:adaptiveChoice89?JSON.parse(JSON.stringify(adaptiveChoice89)):null,
 poolOpen:Boolean(cpuPool85&&!cpuPool85.failed),
});
globalThis.__v85CancelPool=()=>cpuPool85?.close();
function cpuPhase80(name,ms,details){
 if(!profile)return;
 profile.cpu??={phases:{},wasm:{}};
 const phase=profile.cpu.phases[name]??={calls:0,totalMS:0,maxMS:0};
 phase.calls++;phase.totalMS+=ms;phase.maxMS=Math.max(phase.maxMS,ms);
 if(details)Object.assign(phase,details);
}
function cpuStats80(){
 if(!profile||!api?.stats)return;
 profile.cpuRuntime??=cpuRuntime80;
 profile.cpuLayout86={...cpuLayout86};
 const bytes=api.memory.buffer.byteLength;
 if(cpuRuntime80){cpuRuntime80.wasmMemoryBytes=bytes;cpuRuntime80.maxWasmMemoryBytes=Math.max(cpuRuntime80.maxWasmMemoryBytes||0,bytes);}
 const ptr=api.stats(),values=new Uint32Array(api.memory.buffer,ptr,8);
 profile.cpu.wasm={forwardCalls:values[0],forwardRows:values[1],matrixCalls:values[2],packedDots:values[3],attentionDots:values[4],embeddingRows:values[5]};
}
let acousticPayload71;
const H=768,txt=419,step=3072;
let ort,ac,decoder,api,heads,weightsBase,backbone,modelKey,outPtr;
const sessionCoordinator75=new SessionCoordinator({
 defaultTimeoutMs:30000,
 onEvent(event){if(profile){(profile.sessionEvents75??=[]).push(event);}},
 onStall(info){console.warn('[V7.5 SessionCoordinator] Stall detected:',info);}
});
function getStartupArm75(){
 return document.getElementById('initArm75')?.value||'B';
}
const alphabet=Array(256);let extra=256;
for(let i=0;i<256;i++)alphabet[i]=String.fromCodePoint((i>=33&&i<=126)||(i>=161&&i<=172)||i>=174?i:extra++);
const ranks=new Map(tokenizer.merges.map(([a,b],i)=>[a+' '+b,i]));
function tokenize(ph){
 const started=performance.now();
 const ids=[];
 for(const part of ph.normalize('NFC').match(/'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu)||[]){
  const a=Array.from(utf8.encode(part),c=>alphabet[c]);
  for(;;){
   let j=-1,best=Infinity;
   for(let i=1;i<a.length;i++){const rank=ranks.get(a[i-1]+' '+a[i]);if(rank<best){best=rank;j=i}}
   if(j<0)break;
   a.splice(j-1,2,a[j-1]+a[j]);
  }
  for(const t of a)ids.push(tokenizer.vocab[t]??43)
 }
  cpuPhase80('textNormalizationAndTokenization',performance.now()-started,{tokens:ids.length});
  return ids
}
 async function moduleURL(name){return URL.createObjectURL(new Blob([(await bytes(name))[1]],{type:'text/javascript'}))}
 let runtime70,wasmSessionJobs70={};
  function openRuntime70(requestedOverride){
  return runtime70??=Promise.all([moduleURL('ort'),moduleURL('mjs'),bytes('wasm')]).then(async ([url,mjs,[,wasm]])=>{
   try{
    const mod=await import(url);
       const requested=Math.max(1,Math.floor(Number(requestedOverride??requestedThreads89().onnxThreads)||1));
      const requestedBackbone=Math.max(1,Math.floor(Number(requestedThreads89().backboneThreads)||1));
      const unsafe=globalThis.V80_ALLOW_UNVALIDATED_THREADS===true;
      const validatedMax=2;
      const threaded=requested>1&&globalThis.crossOriginIsolated&&typeof SharedArrayBuffer!=='undefined';
      const selectedThreads=threaded?(unsafe?requested:Math.min(requested,validatedMax)):1;
      mod.env.wasm.numThreads=selectedThreads;
      mod.env.wasm.wasmPaths={mjs};mod.env.wasm.wasmBinary=wasm;
      cpuRuntime80={requestedThreads:requested,threads:selectedThreads,configuredThreads:selectedThreads,threaded:threaded&&selectedThreads>1,sharedMemory:threaded,validatedMaxThreads:validatedMax,unsafeOverride:unsafe,wasmMemoryBytes:0,maxWasmMemoryBytes:0,
       workerCounts:{requested:{onnx:requested,backbone:requestedBackbone},configured:{onnx:selectedThreads,backbone:1},observed:{onnx:null,backbone:0}},
       backbone:{requestedThreads:requestedBackbone,configuredThreads:1,observedWorkers:0,active:false,mode:'serial',failures:0}};
    return ort=mod;
   }finally{URL.revokeObjectURL(url);}
  }).catch(error=>{runtime70=null;throw error;});
 }
const V85_STACK_SLICE=131072,V85_MEMORY_MAX=8192;
const V85_WORKER_SOURCE=`let api=null,memory=null,H=768,slot=0;
onmessage=({data})=>{
 if(!data||typeof data!=='object')return;
 if(data.type==='init'){
  try{
   const env={memory:data.memory,powf:Math.pow,expf:Math.exp,cosf:Math.cos,sinf:Math.sin,
    v85Wait(addr,expected){return Atomics.wait(new Int32Array(data.memory.buffer),addr>>2,expected|0);},
    v85Notify(addr,count){return Atomics.notify(new Int32Array(data.memory.buffer),addr>>2,count|0);}};
   const instance=new WebAssembly.Instance(data.module,{env});
   api=instance.exports;memory=data.memory;H=data.H;slot=data.slot;
   api.__stack_pointer.value=data.stackTop;
   if(data.testFail&&slot===1)throw Error('V8.5 injected worker startup failure');
   postMessage({type:'ready',slot});
   if(slot>0){
    if(data.testCrash){self.close();return;}
    api.workerLoop(slot,data.threads);
    postMessage({type:'stopped',slot});
   }
  }catch(error){postMessage({type:'error',slot:data.slot,error:error.stack||String(error)});}
  return;
 }
 if(data.type==='forward'&&slot===0){
  try{
   const ptr=api.forward(data.rows,data.start);
   const y=new Float32Array(memory.buffer,ptr,H).slice();
   postMessage({type:'result',id:data.id,output:y},[y.buffer]);
  }catch(error){postMessage({type:'error',slot:0,id:data.id,error:error.stack||String(error)});}
 }
};`;
async function createCpuPool85(module,memory,requested,threads,dataEnd,H){
 const stackBase=(dataEnd+65535)&~65535,stackNeed=stackBase+threads*V85_STACK_SLICE;
 if(stackNeed>memory.buffer.byteLength)memory.grow(Math.ceil((stackNeed-memory.buffer.byteLength)/65536));
 const url=URL.createObjectURL(new Blob([V85_WORKER_SOURCE],{type:'text/javascript'}));
 const workers=[],pending=new Map();
 let readyCount=0,nextId=0,failed=null,closing=false,shutdownPromise=null,activeForwardId=null,resolveForward=null,pool=null;
 const timeoutMS=Math.max(1000,Number(globalThis.V85_TASK_TIMEOUT_MS)||60000);
 const testFail=globalThis.V85_TEST_FAIL_WORKER===true;
 const testCrash=globalThis.V85_TEST_CRASH_WORKER===true;
 const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
 const markFailed=error=>{
  if(!failed)failed=error instanceof Error?error:Error(String(error));
  if(cpuRuntime80?.backbone&&cpuRuntime80.backbone.mode!=='serial-fallback'){
   cpuRuntime80.backbone.failures++;
   cpuRuntime80.backbone.active=false;
   cpuRuntime80.backbone.mode='serial-fallback';
  }
 };
 const shutdown=reason=>{
  if(shutdownPromise)return shutdownPromise;
  closing=true;
  const error=failed??reason??Error('V8.5 backbone pool closed');
  if(!failed)failed=error;
  for(const job of pending.values()){clearTimeout(job.timer);job.reject(error);}
  pending.clear();
  shutdownPromise=(async()=>{
   try{api?.cancelTasks?.();}catch{}
   if(activeForwardId!=null)await Promise.race([new Promise(resolve=>{resolveForward=resolve;}),delay(1000)]);
   const helpers=workers.filter(entry=>entry.slot>0);
   if(helpers.length)await Promise.race([Promise.all(helpers.map(entry=>entry.stopped)),delay(800)]);
   for(const entry of workers)entry.worker.terminate();
   try{URL.revokeObjectURL(url)}catch{}
   try{api?.clearCancel?.();}catch{}
   api?.setThreads?.(1);
   if(cpuRuntime80?.backbone){cpuRuntime80.backbone.active=false;if(cpuRuntime80.backbone.mode==='threaded')cpuRuntime80.backbone.mode='closed';}
  })();
  return shutdownPromise;
 };
 const fail=error=>{
  if(failed){if(pool&&!closing)shutdown(failed);return;}
  markFailed(error);
  if(pool)shutdown(failed);
 };
 for(let slot=0;slot<threads;slot++){
  let resolveReady,rejectReady,resolveStopped;
  let readyDone=false,stoppedDone=false;
  const ready=new Promise((resolve,reject)=>{resolveReady=resolve;rejectReady=reject;});
  const stopped=new Promise(resolve=>{resolveStopped=resolve;});
  const worker=new Worker(url);
  const entry={worker,slot,ready,stopped,markStopped(){if(!stoppedDone){stoppedDone=true;resolveStopped(slot);}}};
  workers.push(entry);
  worker.onmessage=({data})=>{
   if(!data||typeof data!=='object')return;
   if(data.type==='ready'&&data.slot===slot){readyDone=true;readyCount++;resolveReady(slot);return;}
   if(data.type==='stopped'&&data.slot===slot){entry.markStopped();return;}
   if(data.type==='result'){
    if(activeForwardId===data.id){activeForwardId=null;const done=resolveForward;resolveForward=null;done?.();}
    const job=pending.get(data.id);
    if(job){pending.delete(data.id);clearTimeout(job.timer);job.resolve(data.output);}
    return;
   }
   if(data.type==='error'){
    const error=Error(data.error);
    if(data.id!=null){
     if(activeForwardId===data.id){activeForwardId=null;const done=resolveForward;resolveForward=null;done?.();}
     const job=pending.get(data.id);
     if(job){pending.delete(data.id);clearTimeout(job.timer);job.reject(error);}
    }else if(slot>0)entry.markStopped();
    if(!readyDone)rejectReady(error);
    fail(error);
    return;
   }
  };
  const workerFailure=message=>{
   const error=Error(message||'V8.5 backbone worker failed');
   if(!readyDone)rejectReady(error);
   fail(error);
   entry.markStopped();
  };
  worker.onerror=event=>workerFailure(event.message);
  worker.onmessageerror=()=>workerFailure('V8.5 backbone worker message failed');
  const stackTop=stackBase+(slot+1)*V85_STACK_SLICE-16;
  worker.postMessage({type:'init',module,memory,slot,threads,stackTop,H,testFail,testCrash});
 }
 try{
  await Promise.race([Promise.all(workers.map(entry=>entry.ready)),new Promise((_,reject)=>setTimeout(()=>reject(Error('V8.5 backbone workers timed out')),20000))]);
  URL.revokeObjectURL(url);
 }catch(error){
  markFailed(error);
  for(const entry of workers){entry.worker.terminate();entry.markStopped();}
  URL.revokeObjectURL(url);
  try{api?.clearCancel?.();}catch{}
  api?.setThreads?.(1);
  throw error;
 }
 pool={requested,threads,observedWorkers:readyCount,
  async runPool(input,rows,pos){
   if(closing||failed)throw failed??Error('V8.5 backbone pool closed');
   new Float32Array(memory.buffer,api.input(),input.length).set(input);
   return new Promise((resolve,reject)=>{
    const id=++nextId;
    const timer=setTimeout(()=>{
     if(!pending.has(id))return;
     fail(Error('V8.5 backbone task timed out'));
    },timeoutMS);
    pending.set(id,{resolve,reject,timer});
    try{
     api.clearCancel?.();
     activeForwardId=id;
     workers[0].worker.postMessage({type:'forward',id,rows,start:pos});
     if(globalThis.V85_TEST_CANCEL_ON_DISPATCH===true)setTimeout(()=>pool.close(),0);
    }catch(error){
     pending.delete(id);clearTimeout(timer);
     if(activeForwardId===id)activeForwardId=null;
     reject(error);
    }
   });
  },
  close(){return shutdown(failed??Error('V8.5 backbone pool closed'));},
  get failed(){return failed;}
 };
 if(cpuRuntime80?.backbone){cpuRuntime80.backbone.configuredThreads=threads;cpuRuntime80.backbone.observedWorkers=readyCount;cpuRuntime80.backbone.active=true;cpuRuntime80.backbone.mode='threaded';if(cpuRuntime80.workerCounts){cpuRuntime80.workerCounts.configured.backbone=threads;cpuRuntime80.workerCounts.observed.backbone=readyCount;}}
 return pool;
}
  function wasmSession70(name){
   const key='wasm:'+name;
   return wasmSessionJobs70[name]??=Promise.all([openRuntime70(),bytes(name)]).then(([mod,[,data]])=>
    sessionCoordinator75.acquire(key,()=>mod.InferenceSession.create(data,{executionProviders:['wasm'],...(name==='decoder'&&globalThis.V87_DECODER_PARALLEL_GRAPH===true?{executionMode:'parallel',intraOpNumThreads:2}:{}),...(name==='decoder'&&Number.isInteger(globalThis.V87_DECODER_INTRAOP_THREADS)&&globalThis.V87_DECODER_INTRAOP_THREADS>=2?{intraOpNumThreads:globalThis.V87_DECODER_INTRAOP_THREADS}:{}),...(name==='acoustic'&&globalThis.V87_ACOUSTIC_PARALLEL_GRAPH===true?{executionMode:'parallel',intraOpNumThreads:2}:{}),...(name==='acoustic'&&globalThis.V87_ACOUSTIC_INTRAOP_TWO===true?{intraOpNumThreads:2}:{}),...(name==='acoustic'&&globalThis.V87_ACOUSTIC_MEM_PATTERN_OFF===true?{enableMemPattern:false}:{}),...(name==='acoustic'&&globalThis.V87_ACOUSTIC_MEM_ARENA_OFF===true?{enableCpuMemArena:false}:{})}))
   ).catch(error=>{delete wasmSessionJobs70[name];throw error;});
  }
 async function init(bits,device,log,trace){
 const arm=getStartupArm75();
 const classic=device==='classic';
 if(api&&Boolean(api.prepare)===classic){
  backbone?.close?.();backbone=null;api=null;modelKey=null;
 }
  const gpu=arm!=='cpu'&&['v2','gpu','original'].includes(device),key=bits+device+arm;
   setAssetWorkers73(Math.max(1,+document.getElementById('workers73').value||1));
  if(key===modelKey&&!backbone.failed)return;
  backbone?.close?.();backbone=null;modelKey=null;
  const next=gpu?(device==='original'?new OriginalGPU():new TurboGPU()):null;
  const timed=(label,promise)=>promise.then(value=>{if(trace)trace[label]=performance.now()-started;return value;});
  const started=performance.now();
  const mixed=timed('mixedReadyMS',bytes('mixed',next instanceof TurboGPU));
  const gpuSetup=next instanceof TurboGPU?timed('gpuDeviceReadyMS',next.openDevice70()):null;
    const override=threadOverride89(),requestedRaw={...requestedThreads89(device),layoutFlags:Number(globalThis.V86_LAYOUT_FLAGS)||0};
   const settingsCaps={hardwareConcurrency:navigator.hardwareConcurrency||1,deviceMemory:navigator.deviceMemory||0,crossOriginIsolated:globalThis.crossOriginIsolated,sharedMemory:typeof SharedArrayBuffer!=='undefined',userAgent:navigator.userAgent,modelVersion:String(bits)+'-'+device,runtimeVersion:'ORT-Web-1.31.1',wasmSimd:true};
    const cacheEnabled=globalThis.V89_CACHE_REQUESTED!==false;
    const settingsStorage=cacheEnabled&&!override?adaptiveStorage89():null; // an override is never masked by a saved choice
    const choice=adaptiveSettings89?.chooseSettings({capabilities:settingsCaps,requested:requestedRaw,storage:settingsStorage,persist:cacheEnabled,validated:true})||requestedRaw;
   adaptiveChoice89={...choice};
   globalThis.V85_BACKBONE_THREADS=choice.backboneThreads;
    globalThis.V80_CPU_THREADS=choice.onnxThreads;
    if(!override)appliedThreads89={backboneThreads:choice.backboneThreads,onnxThreads:choice.onnxThreads};
    globalThis.V86_LAYOUT_FLAGS=choice.layoutFlags;
    const runtime=timed('runtimeReadyMS',openRuntime70(choice.onnxThreads));
   const requestedBackbone=Math.max(1,Math.floor(Number(globalThis.V85_BACKBONE_THREADS)||1));
   const layoutFlagsRaw=Number(globalThis.V86_LAYOUT_FLAGS)||0;
   const layoutFlags=Number.isInteger(layoutFlagsRaw)&&layoutFlagsRaw>=0&&layoutFlagsRaw<=0x3ff?layoutFlagsRaw:0;
   cpuLayout86={flags:layoutFlags,extraBytes:0,prepareMS:0};
   const useSharedBackbone=device==='cpu'&&requestedBackbone>1&&globalThis.crossOriginIsolated&&typeof SharedArrayBuffer!=='undefined'&&typeof Worker!=='undefined'&&typeof THREAD_BINARY==='string'&&typeof THREAD_MEMORY_INITIAL==='number';
  const backboneThreads=useSharedBackbone?requestedBackbone:1;
  let sharedBackboneModule=null,sharedBackboneMemory=null;
  // The pool needs an instance created here on shared memory. One left over from
  // GPU mode or an earlier CPU setup would silently keep the backbone serial.
  if(useSharedBackbone)api=null;
  const embeddings=(async()=>{
   if(api)return;
   log('Loading shared voice embeddings');
   let wasm,data;
   if(useSharedBackbone){
    sharedBackboneModule=new WebAssembly.Module(Uint8Array.from(atob(THREAD_BINARY),c=>c.charCodeAt(0)));
    sharedBackboneMemory=new WebAssembly.Memory({initial:THREAD_MEMORY_INITIAL,maximum:V85_MEMORY_MAX,shared:true});
    const env={memory:sharedBackboneMemory,powf:Math.pow,expf:Math.exp,cosf:Math.cos,sinf:Math.sin,
     v85Wait(addr,expected){return Atomics.wait(new Int32Array(sharedBackboneMemory.buffer),addr>>2,expected|0);},
     v85Notify(addr,count){return Atomics.notify(new Int32Array(sharedBackboneMemory.buffer),addr>>2,count|0);}};
    wasm=new WebAssembly.Instance(sharedBackboneModule,{env}).exports;
    [,data]=await bytes('heads');
   }else{
    const code=Uint8Array.from(atob(classic?ORIGINAL_CPU:SIMD_BINARY),c=>c.charCodeAt(0));
    const [{instance:{exports:instanceExports}},[,headData]]=await Promise.all([
     WebAssembly.instantiate(code,{env:{powf:Math.pow,expf:Math.exp,cosf:Math.cos,sinf:Math.sin}}),bytes('heads')
    ]);
    wasm=instanceExports;data=headData;
   }
  heads=wasm.__heap_base.value;outPtr=heads+data.length;weightsBase=outPtr+4096;
  wasm.memory.grow(Math.ceil((weightsBase-wasm.memory.buffer.byteLength)/65536));
   new Uint8Array(wasm.memory.buffer,heads,data.length).set(data);api=wasm;api.resetStats?.()
  })();
  let meta,data;
  try{[[meta,data]]=await Promise.all([mixed,timed('embeddingsReadyMS',embeddings),runtime,gpuSetup]);}
  catch(error){await Promise.allSettled([embeddings,gpuSetup]);next?.close?.();throw error;}
  if(gpu){
  const need=weightsBase+82944+524288-api.memory.buffer.byteLength;
  if(need>0)api.memory.grow(Math.ceil(need/65536));
  new Uint8Array(api.memory.buffer,weightsBase+82944,524288).set(data.subarray(82944,82944+524288));
  api.setup(weightsBase,bits);api.prepare(0);
   try{
    await next.init(meta,data,bits);
    if(device==='v2'){
     const result=window.forceTest?await next.tune(log,()=>window.v2Stopped,true):await next.select70();
     document.getElementById('resultsV2').textContent=result+'\nActive · '+next.choice.label;
    }else if(next instanceof TurboGPU)await next.compile70(['project3x1','project4x1']);
    backbone=next;
   }catch(error){next.close?.();throw error;}
 }else{
   const layoutBase=(weightsBase+data.length+15)&~15;
   const diff=weightsBase+data.length-api.memory.buffer.byteLength;
   if(diff>0)api.memory.grow(Math.ceil(diff/65536));
   new Uint8Array(api.memory.buffer,weightsBase,data.length).set(data);
   const addr=api.setup(weightsBase,bits);
   new Uint32Array(api.memory.buffer,addr,336).set(meta.flat());
   const extraBytes=layoutFlags&&api.extraBytes&&api.prepare86?api.extraBytes(layoutFlags):0;
   const layoutGrow=layoutBase+extraBytes-api.memory.buffer.byteLength;
   if(layoutGrow>0)api.memory.grow(Math.ceil(layoutGrow/65536));
   api.prepare?.(1);
   const layoutStart=performance.now();
   if(api.prepare86)api.prepare86(layoutBase,layoutFlags);
   cpuLayout86={flags:layoutFlags,extraBytes,prepareMS:performance.now()-layoutStart};
  if(cpuRuntime80){cpuRuntime80.wasmMemoryBytes=api.memory.buffer.byteLength;cpuRuntime80.maxWasmMemoryBytes=Math.max(cpuRuntime80.maxWasmMemoryBytes||0,api.memory.buffer.byteLength);}
   const serialRun=(input,pos)=>{
    if(input.length>512*H||pos+input.length/H>1024)throw Error('Try a shorter sentence.');
    new Float32Array(api.memory.buffer,api.input(),input.length).set(input);
    return new Float32Array(api.memory.buffer,api.forward(input.length/H,pos),H).slice()
   };
   // Experimental per-sentence backbone state. Each call owns a distinct
   // WebAssembly instance/memory and copies immutable model weights into it.
   // Acoustic and decoder state are deliberately not claimed to be isolated.
   globalThis.__v88CreateCpuBackboneState=async()=>{
    const code=Uint8Array.from(atob(classic?ORIGINAL_CPU:SIMD_BINARY),c=>c.charCodeAt(0));
    const [{instance:{exports:laneApi}},[,laneHeads], [laneMeta,laneMixed]]=await Promise.all([
     WebAssembly.instantiate(code,{env:{powf:Math.pow,expf:Math.exp,cosf:Math.cos,sinf:Math.sin}}),bytes('heads'),bytes('mixed')
    ]);
    const laneHeadsPtr=laneApi.__heap_base.value,laneOut=laneHeadsPtr+laneHeads.length,laneWeights=laneOut+4096;
    const required=laneWeights+laneMixed.length-laneApi.memory.buffer.byteLength;
    if(required>0)laneApi.memory.grow(Math.ceil(required/65536));
    new Uint8Array(laneApi.memory.buffer,laneHeadsPtr,laneHeads.length).set(laneHeads);
    new Uint8Array(laneApi.memory.buffer,laneWeights,laneMixed.length).set(laneMixed);
    const metaPtr=laneApi.setup(laneWeights,bits);new Uint32Array(laneApi.memory.buffer,metaPtr,336).set(laneMeta.flat());laneApi.prepare?.(1);
    return {stateOwner:{memory:laneApi.memory,instance:laneApi},headsPtr:laneHeadsPtr,outPtr:laneOut,async run(input,position){
      if(input.length>512*H||position+input.length/H>1024)throw Error('Try a shorter sentence.');
      new Float32Array(laneApi.memory.buffer,laneApi.input(),input.length).set(input);
      return new Float32Array(laneApi.memory.buffer,laneApi.forward(input.length/H,position),H).slice();
    },close(){laneApi.cancelTasks?.();}};
   };
  if(useSharedBackbone&&sharedBackboneModule&&sharedBackboneMemory&&backboneThreads>1){
   api.setThreads(backboneThreads);
   try{
     const pool=await createCpuPool85(sharedBackboneModule,sharedBackboneMemory,requestedBackbone,backboneThreads,layoutBase+extraBytes,H);
    cpuPool85=pool;
    backbone={async run(input,pos){
     if(input.length>512*H||pos+input.length/H>1024)throw Error('Try a shorter sentence.');
     if(cpuPool85&&!cpuPool85.failed&&cpuRuntime80?.backbone.active){
      try{return await cpuPool85.runPool(input,input.length/H,pos);}
      catch(error){
        adaptiveSettings89?.recordFailure?.(adaptiveStorage89(),adaptiveChoice89?.key);
        globalThis.V85_BACKBONE_THREADS=1;globalThis.V80_CPU_THREADS=1;globalThis.V86_LAYOUT_FLAGS=0;
        adaptiveChoice89={...(adaptiveSettings89?.conservative||{backboneThreads:1,onnxThreads:1,layoutFlags:0,source:'conservative'}),reason:'runtime worker failure'};
        if(cpuRuntime80?.backbone&&cpuRuntime80.backbone.mode!=='serial-fallback'){cpuRuntime80.backbone.failures++;cpuRuntime80.backbone.mode='serial-fallback';}
       await cpuPool85?.close();api.setThreads(1);
      }
     }
     return serialRun(input,pos);
    },close(){cpuPool85?.close();cpuPool85=null;},get failed(){return cpuPool85?.failed??null;}};
    }catch(error){
     adaptiveSettings89?.recordFailure?.(adaptiveStorage89(),adaptiveChoice89?.key);
     globalThis.V85_BACKBONE_THREADS=1;globalThis.V80_CPU_THREADS=1;globalThis.V86_LAYOUT_FLAGS=0;
     adaptiveChoice89={...(adaptiveSettings89?.conservative||{backboneThreads:1,onnxThreads:1,layoutFlags:0,source:'conservative'}),reason:'runtime pool failure'};
     if(cpuRuntime80?.backbone&&cpuRuntime80.backbone.mode!=='serial-fallback'){cpuRuntime80.backbone.failures++;cpuRuntime80.backbone.mode='serial-fallback';}
    if(cpuRuntime80?.backbone){cpuRuntime80.backbone.active=false;}
    api.setThreads(1);cpuPool85=null;
    backbone={run(input,pos){return serialRun(input,pos)},close(){},failed:error};
   }
  }else backbone={run(input,pos){return serialRun(input,pos)},close(){api.setThreads?.(1);},failed:null};
 }
 modelKey=key
}
function block(ch){return ch<0?heads:heads+1024+txt*432+ch*(1024+1024*432)}
function embedding(t){
 const started=performance.now();
 const ch=t<txt?-1:Math.floor((t-txt)/1024);
 api.row(block(ch),ch<0?txt:1024,ch<0?t:(t-txt)%1024,outPtr);
 const result=new Float32Array(api.memory.buffer,outPtr,H);
 cpuPhase80('embeddingWasmBridge',performance.now()-started);
 return result
}
function embed(id,codes,anchor){
 const a=embedding(id).slice();
 if(codes)for(let ch=0;ch<16;ch++){
  if(codes[ch]===1024)continue;
  const b=embedding(txt+1024*ch+codes[ch]);
  for(let j=0;j<H;j++)a[j]+=b[j]
 }
 for(let j=0;j<H;j++)a[j]+=anchor[j];
 return a
}
function prompt(ph,name,tokens=[16,3,...tokenize(ph),4]){
 const started=performance.now();
  const [anchor,ref]=voices[name];
 const a=new Float32Array((tokens.length+ref.length)*H);
 tokens.forEach((t,i)=>a.set(embed(t,null,anchor),i*H));
 ref.forEach((c,i)=>a.set(embed(7,c,anchor),(tokens.length+i)*H));
  cpuPhase80('promptConstruction',performance.now()-started,{rows:a.length/H});
  return a
}
function project(x,ch){
 const started=performance.now();
 const n=ch<0?txt:1024;
 new Float32Array(api.memory.buffer,api.input(),H).set(x);
 api.packedScores(api.input(),block(ch),outPtr,n);
 const result=new Float32Array(api.memory.buffer,outPtr,n);
 cpuPhase80('outputProjectionWasmBridge',performance.now()-started,{outputs:n});
 return result
}
let acoustic87Module=null,acoustic87Promise=null;
const acousticInputCache87=new WeakMap();
const acousticShapeCache87=new WeakMap();
const acousticRunQueues87=new WeakMap();
const acousticPositions87=Object.freeze([Object.freeze([0n,1n]),...Array.from({length:15},(_,i)=>Object.freeze([BigInt(i+2)]))]);
async function loadAcoustic87(){
 if(!acoustic87Promise){acoustic87Promise=fetch(new URL('acoustic87.wasm',location.href)).then(response=>{if(!response.ok)throw Error(`acoustic87 HTTP ${response.status}`);return response.arrayBuffer()}).then(data=>WebAssembly.instantiate(data,{})).then(({instance})=>instance.exports).catch(error=>{acoustic87Promise=null;throw error;});}
 acoustic87Module=await acoustic87Promise;
 return acoustic87Module;
}
function acoustic87StableTopK(scores,k){
 const n=scores.length,ptr=acoustic87Module.__heap_base.value;
 const required=ptr+n*4+k*4-acoustic87Module.memory.buffer.byteLength;
 if(required>0)acoustic87Module.memory.grow(Math.ceil(required/65536));
 const values=new Float32Array(acoustic87Module.memory.buffer,ptr,n);values.set(scores);
 const ids=new Uint32Array(acoustic87Module.memory.buffer,ptr+n*4,k);
 const count=acoustic87Module.stableTopK(ptr,n,k,ptr+n*4);
 return count===k?Array.from(ids):null;
}
function runAcoustic87(session,reusable,x,n,ch,positions,k,v){
 const prior=acousticRunQueues87.get(session)||Promise.resolve();
 let release;
 const current=new Promise(resolve=>{release=resolve;});
 acousticRunQueues87.set(session,prior.then(()=>current));
  return prior.then(()=>{
    let tokenEmb,positionIds;
    tokenEmb=n===2?reusable.two:reusable.one;tokenEmb.data.set(x);
   positionIds=reusable.posTwo?(n===2?reusable.posTwo:reusable.posOne[ch]):tensor('int64',BigInt64Array.from(positions),[1,n]);
    return session.run({token_emb:tokenEmb,position_ids:positionIds,past_k_0:k,past_v_0:v}).finally(release);
  });
 }
function stableTopHeap87(scores,k){
 const ids=new Array(k),worse=(a,b)=>scores[a]<scores[b]||(scores[a]===scores[b]&&a>b);
 let size=0;
 for(let id=0;id<scores.length;id++){
  if(size===k&&!worse(ids[0],id))continue;
  let at;
  if(size<k){at=size++;ids[at]=id;while(at>0){const parent=(at-1)>>1;if(!worse(ids[at],ids[parent]))break;[ids[at],ids[parent]]=[ids[parent],ids[at]];at=parent;}}
  else{ids[0]=id;at=0;for(;;){let child=at*2+1;if(child>=size)break;if(child+1<size&&worse(ids[child+1],ids[child]))child++;if(!worse(ids[child],ids[at]))break;[ids[at],ids[child]]=[ids[child],ids[at]];at=child;}}
 }
 ids.sort((a,b)=>scores[b]-scores[a]||a-b);return ids;
}
function stableTopSort87(scores,k){
 return Array.from(scores.keys()).sort((a,b)=>scores[b]-scores[a]||a-b).slice(0,k);
}
function stopArgmax87(scores){
 let max=-Infinity;
 for(let i=0;i<scores.length;i++)if(scores[i]>max)max=scores[i];
 return max;
}
let historyMarks87=new Uint32Array(0),historyMarkStamp87=0;
const samplingProbs87=new Float64Array(25);
function penalizeHistoryMarks87(scores,hist){
 if(historyMarks87.length<scores.length)historyMarks87=new Uint32Array(scores.length);
 if(++historyMarkStamp87===0){historyMarks87.fill(0);historyMarkStamp87=1;}
 const stamp=historyMarkStamp87;
 for(let j=0;j<hist.length;j++){
  const id=hist[j];
  if(id>=0&&id<scores.length&&historyMarks87[id]!==stamp){
   historyMarks87[id]=stamp;scores[id]=scores[id]<0?scores[id]*1.2:scores[id]/1.2;
  }
 }
}
 function pick(scores,hist,rng,temp){
  if(globalThis.V87_HISTORY_MARKS===true)penalizeHistoryMarks87(scores,hist);
  else for(const i of new Set(hist))scores[i]=scores[i]<0?scores[i]*1.2:scores[i]/1.2;
 // Stable top 25, with equal scores ordered by token ID.
   const candidateIds=globalThis.V87_STABLE_TOPK===true&&modelKey!=='4classic'?acoustic87StableTopK(scores,25):
    globalThis.V87_HEAP_TOPK===true&&modelKey!=='4classic'?stableTopHeap87(scores,25):
    globalThis.V87_NATIVE_SORT_TOPK===true&&modelKey!=='4classic'?stableTopSort87(scores,25):null;
  const ids=modelKey==='4classic'?Array.from(scores.keys()).sort((i,j)=>scores[j]-scores[i]).slice(0,25):(candidateIds||[]);
  if(modelKey!=='4classic'&&!candidateIds)for(let i=0;i<scores.length;i++){
  if(ids.length===25 && scores[i]<=scores[ids[24]])continue;
  let j=Math.min(24,ids.length);
  while(j>0&&scores[i]>scores[ids[j-1]]){if(j<25)ids[j]=ids[j-1];j--}
  ids[j]=i
 }
 if(!temp)return ids[0];
  let probs,total=0;
  if(globalThis.V87_SAMPLING_PROB_BUFFER===true){
   probs=samplingProbs87;
   for(let i=0;i<ids.length;i++){const p=Math.exp((scores[ids[i]]-scores[ids[0]])/temp);probs[i]=p;total+=p;}
  }else probs=ids.map(i=>Math.exp((scores[i]-scores[ids[0]])/temp)),total=probs.reduce((a,b)=>a+b,0);
 let sum=0,k=0;
 while(k<25&&sum<total*.95)sum+=probs[k++];
 let r=rng()*sum;
 for(let i=0;i<k;i++)if((r-=probs[i])<=0)return ids[i];
 return ids[k-1]
}
function acousticInputTensor87(session,x,n){
 let cache=acousticShapeCache87.get(session);
 if(!cache){cache={two:new ort.Tensor('float32',new Float32Array(2*H),[1,2,H]),one:new ort.Tensor('float32',new Float32Array(H),[1,1,H])};acousticShapeCache87.set(session,cache);}
 const input=n===2?cache.two:cache.one;input.data.set(x);return input;
}
const tensor=(type,data,dims)=>new ort.Tensor(type,data,dims);
async function acoustic(h,hist,rng,temp){
 const started=performance.now();
  ac??=await wasmSession70('acoustic');
   const reuseInputs=globalThis.V87_REUSE_ACOUSTIC_INPUTS===true;
   const reusePositionIds=globalThis.V87_REUSE_POSITION_IDS===true;
   let cached=acousticInputCache87.get(ac);
   if((reuseInputs||reusePositionIds)&&!cached){
    cached={posTwo:new ort.Tensor('int64',BigInt64Array.of(0n,1n),[1,2]),posOne:Array.from({length:16},(_,i)=>new ort.Tensor('int64',BigInt64Array.of(BigInt(i+1)),[1,1]))};
    if(reuseInputs){cached.two=new ort.Tensor('float32',new Float32Array(2*H),[1,2,H]);cached.one=new ort.Tensor('float32',new Float32Array(H),[1,1,H]);}
    acousticInputCache87.set(ac,cached);
   }
   let reusable=reuseInputs?cached:null;
   if(!reusable&&globalThis.V87_REUSE_INPUT_SHAPES===true){
    let shapes=acousticShapeCache87.get(ac);
    if(!shapes){shapes={two:new ort.Tensor('float32',new Float32Array(2*H),[1,2,H]),one:new ort.Tensor('float32',new Float32Array(H),[1,1,H])};acousticShapeCache87.set(ac,shapes);}
    reusable=shapes;
   }
   const reusePositions=reusePositionIds?cached:null;
 let x=new Float32Array(2*H);x.set(h);x.set(embedding(5),H);
  let k=tensor('float32',new Float32Array(0),[1,8,0,96]),v=k;
  const reuseFeedObject=globalThis.V87_REUSE_FEED_OBJECT===true;
  const feed=reuseFeedObject?{token_emb:null,position_ids:null,past_k_0:null,past_v_0:null}:null;
  const codes=[];let end=false;
  for(let ch=0;ch<16;ch++){
   const positions=globalThis.V87_REUSE_POSITION_ARRAYS===true?acousticPositions87[ch]:(ch?[BigInt(ch+1)]:[0n,1n]),n=positions.length;
      const tick=performance.now();
      let res;
      if(reusable)res=await runAcoustic87(ac,reusable,x,n,ch,positions,k,v);
      else{
       const tokenEmb=globalThis.V87_REUSE_INPUT_SHAPES===true?acousticInputTensor87(ac,x,n):tensor('float32',x,[1,n,H]);
       const positionIds=reusePositions?(n===2?reusePositions.posTwo:reusePositions.posOne[ch]):tensor('int64',BigInt64Array.from(positions),[1,n]);
       if(feed){feed.token_emb=tokenEmb;feed.position_ids=positionIds;feed.past_k_0=k;feed.past_v_0=v;res=await ac.run(feed);}
       else res=await ac.run({token_emb:tokenEmb,position_ids:positionIds,past_k_0:k,past_v_0:v});
      }
  const mid=performance.now();if(profile)profile.acoustic+=mid-tick;
  k=res.present_k_0;v=res.present_v_0;
   const y=res.hidden.data;
   const trace=globalThis.__v88ProductionAcousticTrace;
   if(trace){trace.steps??=[];trace.steps.push({input:Array.from(x),positions:positions.map(Number),hidden:Array.from(y)});}
  if(!ch){
     const s=project(y.subarray(0,H),-1);if(trace)trace.steps[trace.steps.length-1].stopScores=Array.from(s);end=s[6]===(globalThis.V87_STOP_MAX_LOOP===true?stopArgmax87(s):Math.max(...s))
  }
  // Experimental complete mutable-state bundle for one sentence lane. Model
  // weights may be duplicated initially; all KV/session/sampling state is
  // private. This is intentionally a factory, not yet a production scheduler.
   globalThis.__v88CreateSentenceState=async(bits,device)=>{
    const runtime=await openRuntime70(),[acousticBytes,decoderBytes]=await Promise.all([bytes('acoustic'),bytes('decoder')]);
    let acousticSession=null,decoderSession=null,backboneState=null;
    try{
     const created=await Promise.allSettled([
      runtime.InferenceSession.create(acousticBytes[1],{executionProviders:['wasm'],intraOpNumThreads:1}),
      runtime.InferenceSession.create(decoderBytes[1],{executionProviders:['wasm'],intraOpNumThreads:1})
     ]);
     acousticSession=created[0].status==='fulfilled'?created[0].value:null;
     decoderSession=created[1].status==='fulfilled'?created[1].value:null;
     const failed=created.find(x=>x.status==='rejected');
     if(failed)throw failed.reason;
     backboneState=await globalThis.__v88CreateCpuBackboneState();
    }catch(error){
     await Promise.allSettled([acousticSession?.release?.(),decoderSession?.release?.(),backboneState?.close?.()]);
     throw error;
    }
   let seed=1,closed=false;
   const stateOwner={id:Symbol('sentence-lane-state'),backbone:backboneState.stateOwner,acoustic:acousticSession,decoder:decoderSession};
   const histories=Array.from({length:16},()=>[]);
   const laneApi=backboneState.stateOwner.instance,laneHeads=backboneState.headsPtr,laneOut=backboneState.outPtr;
   function laneBlock(ch){return ch<0?laneHeads:laneHeads+1024+txt*432+ch*(1024+1024*432)}
   function laneEmbedding(token){const ch=token<txt?-1:Math.floor((token-txt)/1024),id=ch<0?token:(token-txt)%1024;laneApi.row(laneBlock(ch),ch<0?txt:1024,id,laneOut);return new Float32Array(laneApi.memory.buffer,laneOut,H).slice()}
   function laneEmbed(id,codes,anchor){const out=laneEmbedding(id);if(codes)for(let ch=0;ch<16;ch++){if(codes[ch]===1024)continue;const row=laneEmbedding(txt+1024*ch+codes[ch]);for(let i=0;i<H;i++)out[i]+=row[i]}for(let i=0;i<H;i++)out[i]+=anchor[i];return out}
   function laneProject(hidden,ch){const n=ch<0?txt:1024;new Float32Array(laneApi.memory.buffer,laneApi.input(),H).set(hidden);laneApi.packedScores(laneApi.input(),laneBlock(ch),laneOut,n);return new Float32Array(laneApi.memory.buffer,laneOut,n).slice()}
   function lanePick(scores,hist,rng,temp){for(const id of new Set(hist))scores[id]=scores[id]<0?scores[id]*1.2:scores[id]/1.2;const ids=[];for(let i=0;i<scores.length;i++){if(ids.length===25&&scores[i]<=scores[ids[24]])continue;let j=Math.min(ids.length,24);while(j>0&&scores[i]>scores[ids[j-1]]){if(j<25)ids[j]=ids[j-1];j--}ids[j]=i}if(!temp)return ids[0];const probs=ids.map(i=>Math.exp((scores[i]-scores[ids[0]])/temp)),total=probs.reduce((a,b)=>a+b,0);let sum=0,k=0;while(k<25&&sum<total*.95)sum+=probs[k++];let r=rng()*sum;for(let i=0;i<k;i++)if((r-=probs[i])<=0)return ids[i];return ids[k-1]}
   return {stateOwner,backbone:backboneState,acoustic:acousticSession,decoder:decoderSession,histories,
    resetSampling(nextSeed){seed=nextSeed>>>0;for(const h of histories)h.length=0;},
    random(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return(seed+.5)/4294967296;},
    async acousticStep(hidden,positions,kv){
     if(closed)throw Error('sentence state closed');
     const input=new runtime.Tensor('float32',hidden,[1,positions.length,H]);
     const result=await acousticSession.run({token_emb:input,position_ids:new runtime.Tensor('int64',BigInt64Array.from(positions,x=>BigInt(x)),[1,positions.length]),past_k_0:kv?.k||new runtime.Tensor('float32',new Float32Array(0),[1,8,0,96]),past_v_0:kv?.v||new runtime.Tensor('float32',new Float32Array(0),[1,8,0,96])});
     return {hidden:result.hidden,kv:{k:result.present_k_0,v:result.present_v_0}};
    },
     async frame(input,position,temp){
         // frameStep provides one pre-drawn random value per channel to the
         // acoustic sampler (profile-mode consumes this same first block).
         const rand=Array.from({length:16},()=>this.random());
        const h=await backboneState.run(input,position);let x=new Float32Array(2*H);x.set(h);x.set(laneEmbedding(5),H);let kv=null,end=false;const codes=[];
       const trace=globalThis.__v88CandidateAcousticTrace;
      for(let ch=0;ch<16;ch++){
         const pos=ch?[BigInt(ch+1)]:[0n,1n],n=pos.length;
         const result=await this.acousticStep(x,pos,kv);kv=result.kv;const hidden=result.hidden.data;
         if(trace){trace.steps??=[];trace.steps.push({input:Array.from(x),positions:pos.map(Number),hidden:Array.from(hidden)});}
         if(!ch){const scores=laneProject(hidden.subarray(0,H),-1);if(trace)trace.steps[trace.steps.length-1].stopScores=Array.from(scores);end=scores[6]===Math.max(...scores)}
          const scores=laneProject(hidden.subarray((n-1)*H),ch);if(trace)trace.steps[trace.steps.length-1].scores=Array.from(scores);
            const draw=rand[ch];if(trace)trace.steps[trace.steps.length-1].draw=draw;
          const id=lanePick(scores,histories[ch],()=>draw,temp);if(trace)trace.steps[trace.steps.length-1].code=id;
        histories[ch].push(id);if(histories[ch].length>64)histories[ch].shift();codes.push(id);x=laneEmbedding(txt+1024*ch+id);
      }
      return {codes,end};
    },
    async synthesize(ph,name,initialSeed,temp,abort=()=>false){
      this.resetSampling(initialSeed);const [anchor,voiceCodes]=voices[name];const tokens=[16,3,...tokenize(ph),4];
      const promptRows=new Float32Array((tokens.length+voiceCodes.length)*H);tokens.forEach((t,i)=>promptRows.set(laneEmbed(t,null,anchor),i*H));voiceCodes.forEach((codes,i)=>promptRows.set(laneEmbed(7,codes,anchor),(tokens.length+i)*H));
      const frames=[];let x=promptRows,pos=0,ended=false;
      for(let t=0;t<sentenceCap(ph);t++){if(abort())throw Error('Generation stopped.');const r=await this.frame(x,pos,temp);pos+=x.length/H;frames.push(r.codes);if(r.end){ended=true;break}x=laneEmbed(5,r.codes,anchor)}
      const feed={audio_codes:new runtime.Tensor('int32',Int32Array.from(frames.flat()),[1,frames.length,16]),audio_code_lengths:new runtime.Tensor('int32',Int32Array.of(frames.length),[1])};
      const decoded=await this.decode(feed),data=decoded.audio.data,len=decoded.audio.dims.at(-1),channels=data.length/len,y=channels===1?data:new Float32Array(len);
      if(channels!==1)for(let c=0;c<channels;c++)for(let i=0;i<len;i++)y[i]+=data[c*len+i]/channels;
      return {frames,ended,y,feed};
    },
    async decode(feed){if(closed)throw Error('sentence state closed');return decoderSession.run(feed);},
    async close(){if(closed)return;closed=true;await Promise.allSettled([acousticSession.release?.(),decoderSession.release?.()]);await backboneState.close?.();}
   };
  };
   const values=project(y.subarray((n-1)*H),ch),cut=performance.now();
   if(trace)trace.steps[trace.steps.length-1].scores=Array.from(values);
    const drawTrace=globalThis.__v88ProductionDrawTrace;
    const tracedRng=()=>{const value=rng();if(drawTrace)drawTrace.values.push(value);return value};
    const id=pick(values,hist[ch],tracedRng,temp);
   if(trace)trace.steps[trace.steps.length-1].code=id;
  if(profile){profile.projections+=cut-mid;profile.sampling+=performance.now()-cut}
  hist[ch].push(id);if(hist[ch].length>64)hist[ch].shift();
  codes.push(id);x=embedding(txt+1024*ch+id)
 }
  cpuPhase80('acousticInferenceAndScoring',performance.now()-started,{frames:1});
  cpuStats80();
  return [codes,end]
}
 function sentenceRNG(seed){
  return ()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return (seed+.5)/4294967296};
 }
 function sentenceCap(ph){return Math.min(240,24+2*ph.length);}
   async function speak(ph,name,seed,temp,log,abort,decoderPreparation,stream){
   // Generate on CPU only: GPU selections and the page's own comparisons keep
   // their existing path, and only Generate closes the worker afterwards.
   if(globalThis.V88_PRODUCTION_WORKER===true&&globalThis.__v88ActiveGeneration70&&modelKey?.startsWith('4cpu')&&audioMode().value!=='gpu'&&document.getElementById('acMode').value!=='gpu'&&!stream){
    try{
     const {frames,resources,initMS,runMS,...result}=await globalThis.__v88RunProductionWorkerSentence(ph,name,seed,temp,abort,log);
     lastCodes=codecFeed71(frames);
     if(profile){
      profile.acousticCodes??=[];profile.stopFlags??=[];profile.segmentTrace??=[];
      for(const frame of frames)for(const code of frame)profile.acousticCodes.push(code);
      profile.stopFlags.push(result.ended);profile.frames+=frames.length;
      profile.segmentTrace.push({generatedFrames:frames.length,streaming:false,ended:result.ended,worker:true,initMS,runMS,workerResources:resources});
      cpuStats80();
     }
     return {...result,published:0};
    }catch(error){
     if(abort())throw Error('Generation stopped.');
     if(profile)profile.sentenceWorkerFallback=String(error?.message??error);
     log('CPU worker unavailable; using serial CPU generation');
    }
   }
   let rng=sentenceRNG(seed);
 const hist=Array.from({length:16},()=>[]),frames=[];
 const prep=performance.now();let x=prompt(ph,name),pos=0,ended=false;
 if(profile)profile.embeddings+=performance.now()-prep;
   const arm=getStartupArm75();
   const early=decoderPreparation??(!stream&&profile&&arm!=='cpu'&&audioMode().value==='gpu'&&!audioGPU?openGPUDecoder(log).then(()=>({ok:true}),error=>({error})):null);
  const cap=sentenceCap(ph);
 if(profile&&window.canBatch59()){
  try{
    const r=await window.batch59(x,voices[name][0],rng,temp,cap,abort,log,stream?.accept);
   frames.push(...r.frames);ended=r.ended
    }catch(e){
     if(stream?.submitted){await stream.cancel();throw e;}
     if(abort())throw e;
     rng=sentenceRNG(seed);profile.batchFallback=e.message;document.getElementById('batch59').value='0';log('Using single frames');
    }
 }
 if(!frames.length)for(let t=0;t<cap;t++){
   if(abort())throw Error('Generation stopped.');
   log(t?'Generating · '+t+' frames':'Reading the voice prompt');
   if(modelKey!=='4classic'&&globalThis.scheduler?.yield)await scheduler.yield();else await new Promise(r=>setTimeout(r,1));
   const [codes,end]=await frameStep(x,pos,hist,rng,temp,log);
   // Inference itself may not be interruptible, but Stop must be honored as
   // soon as the in-flight frame returns, before embedding or scheduling more.
   if(abort())throw Error('Generation stopped.');
   pos+=x.length/H;
  frames.push(codes);if(end){ended=true;break}
  x=embed(5,codes,voices[name][0])
 }
   if(abort()){await stream?.cancel();throw Error('Generation stopped.');}
    if(profile){profile.acousticCodes??=[];profile.stopFlags??=[];profile.segmentTrace??=[];profile.decoderFrameTrace??=[];for(const frame of frames)for(const code of frame)profile.acousticCodes.push(code);profile.stopFlags.push(ended);profile.segmentTrace.push({generatedFrames:frames.length,streaming:Boolean(stream),ended});}
   if(stream){
    const y=await stream.complete(frames);
    if(abort())throw Error('Generation stopped.');
     if(y){profile?.decoderFrameTrace?.push({inputFrames:frames.length,stateful:true,decodedFrames:stream.scheduled,chunkFrames:stream.timings.map(x=>x.frames),publishedSamples:stream.published});return {y,ended,published:stream.published};}
   }
   const y=await decodeFrames(frames,log,early);
   stream?.finishFull?.(y);
   return {y,ended,published:stream?.published??0};
  }
   function codecFeed71(frames){
    const n=frames.length;
    let codes;
    if(globalThis.V87_DIRECT_CODEC_PACK===true){
     codes=new Int32Array(n*16);let at=0;
     for(let t=0;t<n;t++)for(let ch=0;ch<16;ch++)codes[at++]=frames[t][ch];
    }else codes=Int32Array.from(frames.flat());
    return {audio_codes:tensor('int32',codes,[1,n,16]),audio_code_lengths:tensor('int32',Int32Array.of(n),[1])};
   }
  async function decodeFrames(frames,log,early=null){
  log('Decoding '+frames.length+' frames at 48 kHz');
 const n=frames.length;
  const feed=codecFeed71(frames);
 let useGPU=!!profile&&getStartupArm75()!=='cpu'&&audioMode().value==='gpu';
 let decoded;
  const decStart=performance.now();
  try{
   if(!useGPU&&early){const r=await early;if(r?.error)throw r.error;}
  if(useGPU){const reused=!!audioGPU;try{if(early){const r=await early;if(r?.error)throw r.error}else await openGPUDecoder(log)}finally{profile.decoderSetup.push({reused:!early&&reused,overlapped:!!early,setupMS:early?decoderSetupDuration:0,ms:performance.now()-decStart})}}
  decoded=await decodeAudio(feed,useGPU);
 }catch(e){
  if(!useGPU)throw e;
  // Lazy CPU fallback: release failed GPU decoder through coordinator before creating CPU decoder.
  await releaseGPUDecoder75?.();
  useGPU=false;audioMode().value='cpu';profile.decoderFallback=e.message;
  document.getElementById('audioStats').textContent='CPU fallback · '+e.message;
  decoder??=await wasmSession70('decoder');
  decoded=await decodeAudio(feed,false)
 }
 if(profile){
   lastCodes=feed;
   profile.decoderFrameTrace??=[];profile.decoderFrameTrace.push({inputFrames:n,stateful:false,decodedFrames:n,samples:decoded.y.length});
  profile.decoder+=performance.now()-decStart;profile.frames+=n;
  profile.decoderRuns.push({provider:useGPU?'WebGPU + WASM':'WASM',frames:n,ms:decoded.ms,adapter:useGPU?decoderAdapter:null,arm:getStartupArm75(),peakSessionCreations75:sessionCoordinator75.peakCreations})
 }
   cpuPhase80('audioDecoder',performance.now()-decStart,{samples:decoded.y.length});
   cpuStats80();
   return decoded.y;
}
