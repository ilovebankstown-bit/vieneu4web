// The generated graph contains no model weights. Reuse the original ONNX initializers.
const streamGraphs73=new Map();
const samplesPerFrame72=3840;
function streamingModel72(shared=false){
 if(streamGraphs73.has(shared))return streamGraphs73.get(shared);
 const graphPayload=shared==='wgsl'?streamMaskedGraph73:shared?streamGraph73:streamGraph72;
 const job=Promise.all([bytes('decoder'),unpackAsset70(graphPayload)]).then(([[,original],stream])=>{
  const graphField=fields=>fields.find(field=>field.id===7);
  const originalGraph=graphField(protoFields(original));
  const fields=protoFields(stream),graph=graphField(fields);
  const weights=protoFields(originalGraph.data).filter(field=>field.id===5);
  if(weights.length!==290)throw Error('Unexpected decoder initializers');
  const merged=fields.flatMap(field=>field===graph?message60(7,[graph.data,...weights.map(weight=>weight.all)]):[field.all]);
  const result=new Uint8Array(merged.reduce((n,part)=>n+part.byteLength,0));
  let offset=0;
  for(const part of merged){result.set(part,offset);offset+=part.byteLength;}
  return result;
 }).catch(error=>{if(streamGraphs73.get(shared)===job)streamGraphs73.delete(shared);throw error;});
 streamGraphs73.set(shared,job);
 return job;
}

const streamSessions72=new Map();
const stateOutput73=name=>name.endsWith('_next_k')||name.endsWith('_next_v');
function streamKey73(useGPU,resident,shared){return `${useGPU}/${resident}/${shared}`;}
async function releaseStreamDecoders73(keep){
 for(const [key,job] of streamSessions72){
  if(key===keep)continue;
  streamSessions72.delete(key);
  if(typeof sessionCoordinator75!=='undefined'){
   await sessionCoordinator75.release('stream:'+key);
  }else{
   const prepared=await job.catch(()=>null);
   if(prepared)await prepared.session.release();
  }
 }
 // The merged protobuf contains a second copy of the model initializers.
 for(const shared of streamGraphs73.keys())if(!keep?.endsWith(`/${shared}`))streamGraphs73.delete(shared);
}
function openStreamDecoder72(useGPU,log,resident=false,shared=false){
 const key=streamKey73(useGPU,resident,shared);
 if(!streamSessions72.has(key)){
  const started=performance.now();
  const job=Promise.all([openRuntime70(),streamingModel72(shared)]).then(async([ort,model])=>{
   if(useGPU&&!ort.env.webgpu.adapter){
    const pref=document.getElementById('power').value;
    const adapter=await navigator.gpu?.requestAdapter(pref?{powerPreference:pref}:{});
    if(!adapter)throw Error('WebGPU unavailable for streaming decoder');
    ort.env.webgpu.adapter=adapter;
   }
   log('Preparing stateful decoder…');
   const options={executionProviders:useGPU?['webgpu','wasm']:['wasm']};
   if(resident){
    // Stage/layer names are shared by both graph variants.
    options.preferredOutputLocation={};
    for(const [stage,layers] of [[1,4],[3,2],[5,2],[7,4]])for(let layer=0;layer<layers;layer++){
     for(const kind of ['k','v'])options.preferredOutputLocation[`chunk_${stage}_${layer}_next_${kind}`]='gpu-buffer';
    }
   }
   const create=()=>ort.InferenceSession.create(model,options);
   const session=typeof sessionCoordinator75!=='undefined'
    ?await sessionCoordinator75.acquire('stream:'+key,create)
    :await create();
   const info=useGPU&&ort.env.webgpu.adapter?.info;
   return {session,resident,shared,setupMS:performance.now()-started,adapter:info?{vendor:info.vendor,architecture:info.architecture,fallback:info.isFallbackAdapter}:null};
  }).catch(error=>{if(streamSessions72.get(key)===job)streamSessions72.delete(key);throw error;});
  streamSessions72.set(key,job);
  }
 return streamSessions72.get(key);
}

class ChunkDecoder72{
 constructor(session,resident=false){
  this.session=session;this.resident=resident;this.offset=0;this.state={};
   if(session.inputNames.includes('decoder_mask_1'))this.masks=new DecoderMasks73(ort.env.webgpu.device);
  for(const name of session.inputNames){
   if(!name.endsWith('_past_k')&&!name.endsWith('_past_v'))continue;
   const dims=name.endsWith('_k')?[1,4,64,0]:[1,4,0,64];
   this.state[name]=tensor('float32',new Float32Array(0),dims);
  }
 }
 async decode(frames,final=false){
  const count=frames.length;
  if(!count||(!final&&count===1))throw Error('Invalid decoder chunk length');
  // Avoid the singleton kernel shape used by some CPU providers. The graph is
  // causal, so a copied trailing frame cannot change any valid output samples.
  const input=count===1?[frames[0],frames[0]]:frames;
  const feed={...codecFeed71(input),...this.state,frame_offset:tensor('int32',Int32Array.of(this.offset),[])};
  const started=performance.now();
   let masks,result;
   try{
    if(this.masks)masks=await this.masks.feed(this.offset,input.length);
    result=final?await this.session.run({...feed,...masks},['audio']):await this.session.run({...feed,...masks});
   const {audio}=result,span=audio.dims.at(-1),data=audio.data;
   if(span!==input.length*samplesPerFrame72||data.length!==2*span)throw Error('Unexpected decoder chunk shape');
   const pcm=new Float32Array(count*samplesPerFrame72);
   for(let i=0;i<pcm.length;i++)pcm[i]=data[i]/2+data[span+i]/2;
   if(!pcm.every(Number.isFinite))throw Error('Invalid streaming PCM');
   if(!final){
     const next=Object.fromEntries(Object.keys(this.state).map(name=>[name,result[name.replace('_past_','_next_')]]));
     if(Object.values(next).some(value=>!value))throw Error('Missing decoder state');
     if(this.resident&&Object.values(next).some(value=>value.location!=='gpu-buffer'))throw Error('Decoder KV was not returned on WebGPU');
     for(const value of Object.values(this.state))value.dispose?.();
     this.state=next;
   }
   this.offset+=count;
   return {pcm,ms:performance.now()-started};
  }finally{
    for(const value of Object.values(masks??{}))value.dispose();
    for(const [name,value] of Object.entries(result??{})){
     if(final||!stateOutput73(name)||this.state[name.replace('_next_','_past_')]!==value)value.dispose?.();
   }
  }
 }
 close(){for(const value of Object.values(this.state))value.dispose?.();this.state={};this.masks?.close();}
}

class FirstSentenceStream72{
 constructor({step,preparation,useGPU,playback,ready,requestedAt,abort,enqueue,start}){
  Object.assign(this,{step,preparation,useGPU,playback,ready,requestedAt,abort,enqueue,start});
  this.scheduled=0;this.published=0;this.chunks=[];this.timings=[];
  this.tail=Promise.resolve();
  this.accept=frames=>{
   // When behind, coalesce whole chunks into a single decoder invocation.
   this.available=frames;
   if(!this.busy&&frames.length-this.scheduled>=this.step)this.pump();
  };
 }
 get submitted(){return !!this.scheduled;}
 pump(){
  if(this.abort()||this.error)return;
  const count=this.step*Math.floor((this.available.length-this.scheduled)/this.step);
  if(count<=0)return;
  this.busy=true;
  this.add(this.available.slice(this.scheduled,this.scheduled+count),false);
  this.tail=this.tail.then(()=>{this.busy=false;this.pump();});
 }
 add(frames,final){
  this.scheduled+=frames.length;
  this.tail=this.tail.then(async()=>{
   if(this.abort()||this.error)return;
   if(!this.decoder){
    if(!await this.ready)throw Error(this.playback.error||'AudioWorklet unavailable');
     const {session,setupMS,adapter,resident,shared}=await this.preparation;
     this.decoder=new ChunkDecoder72(session,resident);
     this.resident=resident;this.shared=shared;
    this.setupMS=setupMS;
    this.adapter=adapter;
   }
   if(this.abort())return;
    const {pcm,ms}=await this.decoder.decode(frames,final);
   const now=performance.now();
   this.timings.push({frames:frames.length,ms,availableMS:now-this.requestedAt});
   this.chunks.push(pcm);
   if(this.abort()||!this.playback.node)return;
   this.enqueue(pcm,0);this.published+=pcm.length;
   const previous=this.timings.at(-2);
    if(previous&&!final&&!this.playback.started){
     const target=Math.max(2*this.step*samplesPerFrame72,Math.ceil((now-this.requestedAt-previous.availableMS)*48*1.5));
    if(this.published>=target){this.initialSamples=this.published;this.start(target);}
   }
  }).catch(error=>{this.error=error.message;});
 }
 async complete(frames){
  // Freeze the producer before waiting, then decode the final pending frames.
  this.available=[];
  await this.tail;
  try{
   if(!this.abort()&&!this.error&&this.scheduled<frames.length){this.add(frames.slice(this.scheduled),true);await this.tail;}
    profile.streaming={step:this.step,setupMS:this.setupMS,resident:this.resident,shared:this.shared,initialSamples:this.initialSamples??null,
    chunks:this.timings,error:this.error??null,published:this.published};
   if(this.abort()||this.error){
    if(this.error&&this.playback.resetPending())this.published=0;
    return null;
   }
   const pcm=new Float32Array(frames.length*samplesPerFrame72);
   let offset=0;
   for(const chunk of this.chunks){pcm.set(chunk,offset);offset+=chunk.length;}
   if(offset!==pcm.length)throw Error('Incomplete stateful decoder output');
   const ms=this.timings.reduce((sum,chunk)=>sum+chunk.ms,0);
   profile.frames+=frames.length;profile.decoder+=ms;
   profile.decoderRuns.push({provider:this.useGPU?'WebGPU + WASM':'WASM',frames:frames.length,ms,stateful:true,adapter:this.adapter});
   lastCodes=codecFeed71(frames);
   return pcm;
  }finally{this.decoder?.close();}
 }
 async cancel(){this.available=[];await this.tail;this.decoder?.close();}
}
