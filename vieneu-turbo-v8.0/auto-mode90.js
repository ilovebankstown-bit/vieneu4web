/* V9.0 automatic speed mode.
 * Devices with a hardware WebGPU adapter run every heavy stage on the GPU, phones
 * included; others use the CPU path. A GPU that fails, or is measured slower than
 * the same device's CPU, is remembered and CPU is used.
 */
(function(global){
  // Raise this when a GPU change makes saved speeds and failures out of date.
  // 2: faster prompt kernel on ARM.
  const VERSION='V90AutoMode/2',DAY=86400000;
  const SETTINGS=Object.freeze({
    gpu:Object.freeze({device:'v2',audioMode:'gpu',acMode:'gpu',acKernel:'tile8-merge-int',gpuSchedule:'joint',batch59:'2'}),
    cpu:Object.freeze({device:'cpu',audioMode:'cpu',acMode:'cpu',gpuSchedule:'separate',batch59:'0'}),
  });
  async function probe({gpu=global.navigator?.gpu,nav=global.navigator||{},power='',timeoutMS=3000}={}){
    if(!gpu)return {mode:'cpu',reason:'WebGPU is not available'};
    let timer,adapter;
    try{
      adapter=await Promise.race([gpu.requestAdapter(power?{powerPreference:power}:{}),new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error('The graphics card did not respond')),timeoutMS);})]);
    }catch(error){return {mode:'cpu',reason:String(error?.message||error)};}
    finally{clearTimeout(timer);}
    if(!adapter)return {mode:'cpu',reason:'No graphics adapter found'};
    const info=adapter.info||{};
    if(info.isFallbackAdapter||adapter.isFallbackAdapter||/swiftshader|llvmpipe|basic render/i.test([info.vendor,info.architecture,info.device,info.description].join(' ')))
      return {mode:'cpu',reason:'Only software graphics are available'};
    const key=VERSION+'/'+JSON.stringify([info.vendor||'',info.architecture||'',nav.userAgent||'',power]);
    return {mode:'gpu',reason:'Graphics card detected',key};
  }
  function read(storage,key,now=Date.now()){
    try{
      const value=JSON.parse(storage.getItem(key))||{};
      const recent=list=>(Array.isArray(list)?list:[]).filter(run=>run?.speed>0&&now-run.at<7*DAY).slice(-3);
      return {failedAt:now-value.failedAt<DAY?value.failedAt:null,error:value.error,gpu:recent(value.gpu),cpu:recent(value.cpu)};
    }catch{return {failedAt:null,gpu:[],cpu:[]};}
  }
  function write(storage,key,value){try{storage.setItem(key,JSON.stringify(value));}catch{}}
  const best=runs=>Math.max(0,...runs.map(run=>run.speed));
  // Speeds are seconds of audio per second of work. CPU is only tried when the
  // GPU cannot keep up with playback in two warm runs; then the faster one wins.
  function choose(found,record){
    if(!found.key||found.mode==='cpu')return {mode:'cpu',reason:found.reason};
    if(record.failedAt)return {mode:'cpu',reason:'The graphics card failed recently'};
    if(record.gpu.length>=2&&best(record.gpu)<1&&(!record.cpu.length||best(record.cpu)>best(record.gpu)))
      return {mode:'cpu',reason:'Graphics card is slower than real time'};
    return {mode:'gpu',reason:found.reason};
  }
  function recordFailure(storage,found,error,now=Date.now()){
    if(found?.key)write(storage,found.key,{...read(storage,found.key,now),failedAt:now,error:String(error).slice(0,200)});
  }
  function recordSpeed(storage,found,mode,speed,now=Date.now()){
    if(!found?.key||(mode!=='gpu'&&mode!=='cpu')||!(speed>0))return;
    const record=read(storage,found.key,now);
    record[mode]=[...record[mode],{speed:+speed.toFixed(3),at:now}].slice(-3);
    write(storage,found.key,record);
  }
  global.V90AutoMode={SETTINGS,probe,read,choose,recordFailure,recordSpeed};
})(globalThis);
