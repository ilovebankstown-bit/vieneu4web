let audioGPU,lastCodes,decoderTest,decoderAdapter;
const audioMode=()=>document.getElementById('audioMode');
let decoderPending=null,decoderSetupDuration=0;
async function releaseGPUDecoder75(){
 audioGPU=null;
 decoderPending=null;
 if(typeof sessionCoordinator75!=='undefined'){
  await sessionCoordinator75.release('gpu-decoder');
 }
}
async function openGPUDecoder(log){
 if(audioGPU)return;
 if(!decoderPending){
  const t=performance.now();
  decoderPending=createGPUDecoder(log).finally(()=>{decoderSetupDuration=performance.now()-t;decoderPending=null})
 }
 return decoderPending
}
async function createGPUDecoder(log){
 if(audioGPU)return;
 if(!navigator.gpu)throw Error('WebGPU unavailable');
 log('Preparing WebGPU decoder…');
 const pref=document.getElementById('power').value;
 const adapter=await navigator.gpu.requestAdapter(pref?{powerPreference:pref}:{});
 if(!adapter)throw Error('No WebGPU adapter');
 const info=adapter.info||{};
 decoderAdapter={vendor:info.vendor,architecture:info.architecture,description:info.description,preference:pref||'default',fallback:info.isFallbackAdapter};
 ort.env.webgpu.adapter=adapter;
 const runCreate=async()=>{
  const session=await ort.InferenceSession.create((await bytes('decoder'))[1],{executionProviders:['webgpu','wasm']});
  if(ort.env.webgpu.device?.lost){
   ort.env.webgpu.device.lost.then(loss=>{
    console.warn('[V7.5] WebGPU device lost in decoder:',loss?.message||loss?.reason||'unknown');
    releaseGPUDecoder75();
   });
  }
  return session;
 };
 audioGPU=typeof sessionCoordinator75!=='undefined'
  ?await sessionCoordinator75.acquire('gpu-decoder',runCreate)
  :await runCreate();
}
async function decodeAudio(feed,gpu){
 const t=performance.now();
 const res=await (gpu?audioGPU:decoder).run(feed);
 const a=res.audio.data,len=res.audio.dims.at(-1),channels=a.length/len;
 const y=channels===1?a:new Float32Array(len);
 if(channels!==1)for(let c=0;c<channels;c++)for(let i=0;i<len;i++)y[i]+=a[c*len+i]/channels;
 if(!y.every(Number.isFinite)||!y.some(z=>Math.abs(z)>.001))throw Error('Invalid audio output');
 return {y,ms:performance.now()-t}
}
async function measureAudio(feed,log,stop){
 const n=feed.audio_codes.dims[1],start=performance.now();
 await openGPUDecoder(log);
 const setup=performance.now()-start;
 let calls=0,monitored=false;
 const hooks=[];
 try{
  const proto=GPUComputePassEncoder.prototype;
  for(const key of ['dispatchWorkgroups','dispatchWorkgroupsIndirect']){
   const old=proto[key];if(!old)continue;
   try{proto[key]=function(...a){calls++;return old.apply(this,a)};hooks.push(()=>proto[key]=old);monitored=true}catch{}
  }
  const times=[[],[]];let ref,peak=0,error=0,energy=0,max=0;
  for(let i=0;i<4;i++)for(const id of (i%2?[1,0]:[0,1])){
   if(stop())throw Error('Comparison stopped');
   log((id?'GPU':'CPU')+' decoder · '+(i?'trial '+i+' / 3':'warm-up'));
   const {y,ms}=await decodeAudio(feed,id);
   times[id].push(ms);
   if(!id)ref=y;
   if(id){
    if(y.length!==ref.length)throw Error('Audio lengths differ');
    for(let j=0;j<y.length;j++){
     const diff=y[j]-ref[j];error+=diff*diff;energy+=ref[j]*ref[j];
     max=Math.max(max,Math.abs(diff));peak=Math.max(peak,Math.abs(y[j]))
    }
   }
  }
  const [cpu,gpu]=times.map(t=>t.slice(1).sort((a,b)=>a-b)[1]);
  const db=error?10*Math.log10(energy/error):null;
  const valid=monitored&&calls>0&&(db===null||db>=35)&&peak<1.05;
  return {adapter:decoderAdapter,frames:n,setup,cpuTimes:times[0],gpuTimes:times[1],cpuMedian:cpu,gpuMedian:gpu,ratio:cpu/gpu,dispatchesPerPass:calls/4,identical:error===0,snrDB:db,maxError:max,peak,valid,selected:valid&&gpu<cpu*.95?'gpu':'cpu'}
 }finally{for(const restore of hooks)restore()}
}
