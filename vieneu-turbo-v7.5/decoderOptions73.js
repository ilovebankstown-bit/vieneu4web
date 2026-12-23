const speechWindow73=480,speechThreshold73=0.003,speechWindows73=3,trimLimit73=7200;

function speechOnset73(samples){
 let streak=0;
 for(let start=0;start+speechWindow73<=samples.length;start+=speechWindow73){
  let energy=0;
  for(let i=start;i<start+speechWindow73;i++)energy+=samples[i]*samples[i];
  streak=energy/speechWindow73>=speechThreshold73**2?streak+1:0;
  if(streak===speechWindows73)return start-(streak-1)*speechWindow73;
 }
 return null;
}

// Only drop a contiguous quiet prefix. A short impulse alone never establishes
// speech onset, but is still retained by the live trimmer.
function quietPrefix73(samples){
 for(let i=0;i<Math.min(samples.length,trimLimit73);i++){
  if(Math.abs(samples[i])>=speechThreshold73)return i;
 }
 return Math.min(samples.length,trimLimit73);
}

async function prepareFullDecoder73(gpu,warm,log,stats){
 const arm=typeof getStartupArm75==='function'?getStartupArm75():'B';
 const effectiveGPU=gpu&&arm!=='cpu';
 const shouldWarm=effectiveGPU&&(warm||arm==='C');
 stats.arm=arm;
 const started=performance.now();
 try{
  await openRuntime70();
  if(effectiveGPU)await openGPUDecoder(log);
  else decoder??=await wasmSession70('decoder');
  stats.readyMS=performance.now()-started;
 }catch(error){
  if(effectiveGPU&&arm!=='A'){
   // Lazy CPU fallback on GPU decoder setup error.
   await releaseGPUDecoder75?.();
   try{
    decoder??=await wasmSession70('decoder');
    stats.fallbackReason=error.message;
    stats.readyMS=performance.now()-started;
    return {ok:true,fallback:true};
   }catch(cpuError){return {error:cpuError};}
  }
  return {error};
 }
 if(shouldWarm&&!warmedDecoder73.has(audioGPU)){
  const session=audioGPU,begin=performance.now();
  try{
   const feed=codecFeed71(Array.from({length:24},()=>Array(16).fill(0)));
   const output=await session.run(feed);
   for(const value of Object.values(output))value.dispose?.();
   warmedDecoder73.add(session);
   stats.syntheticMS=performance.now()-begin;
  }catch(error){stats.error=error.message;}
 }
 return {ok:true};
}

const warmedDecoder73=new WeakSet();
const hybridTail73=new WeakMap();

class HybridPreview73{
 constructor({preparation,playback,ready,requestedAt,abort,enqueue,start,trim}){
  Object.assign(this,{preparation,playback,ready,requestedAt,abort,enqueue,start,trim});
  this.published=0;
  this.accept=frames=>{
   if(this.job||frames.length<4||this.abort())return;
   const prefix=frames.slice(0,4);
   this.job=this.preview(prefix).catch(error=>{this.error=error.message;});
  };
 }
 get submitted(){return !!this.job;}
 async preview(prefix){
  if(!await this.ready||this.abort())return;
  const ready=await this.preparation;
  if(ready?.error)throw ready.error;
  if(this.abort())return;
  this.session=audioGPU;
  const started=performance.now();
  const {audio}=await this.session.run(codecFeed71(prefix),['audio']);
  try{
   const length=prefix.length*samplesPerFrame72;
   if(audio.dims.at(-1)!==length||audio.data.length!==2*length)throw Error('Unexpected hybrid decoder shape');
   const pcm=new Float32Array(length);
   for(let i=0;i<length;i++)pcm[i]=audio.data[i]/2+audio.data[length+i]/2;
   if(!pcm.every(Number.isFinite))throw Error('Invalid hybrid decoder PCM');
   this.pcm=pcm;
  }finally{audio.dispose();}
  this.available=performance.now();
  this.previewMS=this.available-started;
  if(this.abort()||!this.playback.node)return;
  const history=hybridTail73.get(this.session);
  const previewSamples=this.pcm.length-(this.trim?quietPrefix73(this.pcm):0);
  if(history?.length>=2&&Math.max(...history)+40<previewSamples/48){
   this.enqueue(this.pcm,0);
   this.published=this.pcm.length;
   this.start(0);
  }
 }
 async complete(){await this.job;return null;}
 finishFull(y){
  const elapsed=this.available==null?null:performance.now()-this.available;
  const matches=this.pcm?.every((value,i)=>i<y.length&&value===y[i])??null;
  if(matches){
   const history=hybridTail73.get(this.session)??[];
   history.push(elapsed);
   hybridTail73.set(this.session,history.slice(-6));
  }else if(matches===false){
   hybridTail73.delete(this.session);
   this.error='Hybrid preview did not match full decoding';
   if(this.playback.resetPending())this.published=0;
  }
  profile.streaming={mode:'hybrid',previewMS:this.previewMS??null,availableMS:this.available==null?null:this.available-this.requestedAt,
   tailMS:elapsed,exactPrefix:matches,published:this.published,error:this.error??null};
 }
 async cancel(){await this.job;}
}
