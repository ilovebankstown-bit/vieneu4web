let profile=null;
let cpuRuntime80=null;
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
 function openRuntime70(){
  return runtime70??=Promise.all([moduleURL('ort'),moduleURL('mjs'),bytes('wasm')]).then(async ([url,mjs,[,wasm]])=>{
   try{
    const mod=await import(url);
      const requested=Math.max(1,Math.floor(Number(globalThis.V80_CPU_THREADS)||1));
      const unsafe=globalThis.V80_ALLOW_UNVALIDATED_THREADS===true;
      const validatedMax=2;
      const threaded=requested>1&&globalThis.crossOriginIsolated&&typeof SharedArrayBuffer!=='undefined';
      const selectedThreads=threaded?(unsafe?requested:Math.min(requested,validatedMax)):1;
      mod.env.wasm.numThreads=selectedThreads;
      mod.env.wasm.wasmPaths={mjs};mod.env.wasm.wasmBinary=wasm;
      cpuRuntime80={requestedThreads:requested,threads:selectedThreads,threaded:threaded&&selectedThreads>1,sharedMemory:threaded,validatedMaxThreads:validatedMax,unsafeOverride:unsafe};
    return ort=mod;
   }finally{URL.revokeObjectURL(url);}
  }).catch(error=>{runtime70=null;throw error;});
 }
 function wasmSession70(name){
  const key='wasm:'+name;
  return wasmSessionJobs70[name]??=Promise.all([openRuntime70(),bytes(name)]).then(([mod,[,data]])=>
   sessionCoordinator75.acquire(key,()=>mod.InferenceSession.create(data,{executionProviders:['wasm']}))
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
  const runtime=timed('runtimeReadyMS',openRuntime70());
  const embeddings=(async()=>{
   if(api)return;
   log('Loading shared voice embeddings');
   const code=Uint8Array.from(atob(classic?ORIGINAL_CPU:SIMD_BINARY),c=>c.charCodeAt(0));
   const [{instance:{exports:wasm}},[,data]]=await Promise.all([
    WebAssembly.instantiate(code,{env:{powf:Math.pow,expf:Math.exp,cosf:Math.cos,sinf:Math.sin}}),bytes('heads')
   ]);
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
  const diff=weightsBase+data.length-api.memory.buffer.byteLength;
  if(diff>0)api.memory.grow(Math.ceil(diff/65536));
  new Uint8Array(api.memory.buffer,weightsBase,data.length).set(data);
  const addr=api.setup(weightsBase,bits);
  new Uint32Array(api.memory.buffer,addr,336).set(meta.flat());api.prepare?.(1);
  backbone={run(input,pos){
   if(input.length>512*H||pos+input.length/H>1024)throw Error('Try a shorter sentence.');
   new Float32Array(api.memory.buffer,api.input(),input.length).set(input);
   return new Float32Array(api.memory.buffer,api.forward(input.length/H,pos),H).slice()
  }}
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
function pick(scores,hist,rng,temp){
 for(const i of new Set(hist))scores[i]=scores[i]<0?scores[i]*1.2:scores[i]/1.2;
 // Stable top 25, with equal scores ordered by token ID.
 const ids=modelKey==='4classic'?Array.from(scores.keys()).sort((i,j)=>scores[j]-scores[i]).slice(0,25):[];
 if(modelKey!=='4classic')for(let i=0;i<scores.length;i++){
  if(ids.length===25 && scores[i]<=scores[ids[24]])continue;
  let j=Math.min(24,ids.length);
  while(j>0&&scores[i]>scores[ids[j-1]]){if(j<25)ids[j]=ids[j-1];j--}
  ids[j]=i
 }
 if(!temp)return ids[0];
 const probs=ids.map(i=>Math.exp((scores[i]-scores[ids[0]])/temp)),total=probs.reduce((a,b)=>a+b,0);
 let sum=0,k=0;
 while(k<25&&sum<total*.95)sum+=probs[k++];
 let r=rng()*sum;
 for(let i=0;i<k;i++)if((r-=probs[i])<=0)return ids[i];
 return ids[k-1]
}
const tensor=(type,data,dims)=>new ort.Tensor(type,data,dims);
async function acoustic(h,hist,rng,temp){
 const started=performance.now();
  ac??=await wasmSession70('acoustic');
 let x=new Float32Array(2*H);x.set(h);x.set(embedding(5),H);
 let k=tensor('float32',new Float32Array(0),[1,8,0,96]),v=k;
 const codes=[];let end=false;
 for(let ch=0;ch<16;ch++){
  const positions=ch?[BigInt(ch+1)]:[0n,1n],n=positions.length;
  const tick=performance.now();const res=await ac.run({token_emb:tensor('float32',x,[1,n,H]),position_ids:tensor('int64',BigInt64Array.from(positions),[1,n]),past_k_0:k,past_v_0:v});
  const mid=performance.now();if(profile)profile.acoustic+=mid-tick;
  k=res.present_k_0;v=res.present_v_0;
  const y=res.hidden.data;
  if(!ch){
   const s=project(y.subarray(0,H),-1);end=s[6]===Math.max(...s)
  }
  const values=project(y.subarray((n-1)*H),ch),cut=performance.now();
  const id=pick(values,hist[ch],rng,temp);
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
  pos+=x.length/H;
  frames.push(codes);if(end){ended=true;break}
  x=embed(5,codes,voices[name][0])
 }
   if(abort()){await stream?.cancel();throw Error('Generation stopped.');}
   if(stream){
    const y=await stream.complete(frames);
    if(abort())throw Error('Generation stopped.');
    if(y)return {y,ended,published:stream.published};
   }
   const y=await decodeFrames(frames,log,early);
   stream?.finishFull?.(y);
   return {y,ended,published:stream?.published??0};
  }
  function codecFeed71(frames){
   const n=frames.length;
   return {audio_codes:tensor('int32',Int32Array.from(frames.flat()),[1,n,16]),audio_code_lengths:tensor('int32',Int32Array.of(n),[1])};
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
  profile.decoder+=performance.now()-decStart;profile.frames+=n;
  profile.decoderRuns.push({provider:useGPU?'WebGPU + WASM':'WASM',frames:n,ms:decoded.ms,adapter:useGPU?decoderAdapter:null,arm:getStartupArm75(),peakSessionCreations75:sessionCoordinator75.peakCreations})
 }
   cpuPhase80('audioDecoder',performance.now()-decStart,{samples:decoded.y.length});
   cpuStats80();
   return decoded.y;
}
