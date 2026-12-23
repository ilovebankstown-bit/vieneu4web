// Direct-loader reproduction only. Each launch is a fresh Chrome process/context;
// Nano and Turbo run sequentially in the same page, matching the supplied profile.
const {chromium}=require('playwright-core');
const fs=require('node:fs');
const crypto=require('node:crypto');
const card=process.argv[2]||'nvidia';
const count=Number(process.argv[3]||1);
const output=process.argv[4]||`${__dirname}/direct-${card}.json`;
const mode=process.argv[5]||'reader-nano-first';
if(!['reader-nano-first','blank-nano-first','blank-turbo-first','blank-interleaved','blank-trace','blank-warmup-ab','blank-parallel-ab'].includes(mode))throw Error(`Unknown mode: ${mode}`);
const luid=card==='nvidia'?'0,59893':'0,62775';
const sentences=['Kéo dây qua vòng.','Xin chào, hôm nay trời đẹp quá.','Hãy giữ chắc hai đầu dây rồi kéo đều để thắt nút.'];
const result={format:'v75-direct-baseline-v1',commit:'3fb9ed56',card,luid,source:'direct loadVieneuModel; no reader worker or playback',mode,order:mode==='blank-interleaved'?'alternating':mode==='blank-warmup-ab'||mode==='blank-parallel-ab'?['turbo']:mode==='blank-turbo-first'||mode==='blank-trace'?['turbo','nano']:['nano','turbo'],freshContextPerLaunch:true,cacheCaveat:'fresh browser context; OS and driver caches not cleared',sentences,runs:[]};
function parallelDecoder(source){
 const start=source.indexOf('       const decode=async()=>{');
 const end=source.indexOf('       const results=await Promise.allSettled([projection(),audio(),decode()]);',start);
 if(start<0||end<0)throw Error('Decoder source mismatch');
 const decoder=source.slice(start,end);
 source=source.slice(0,start)+source.slice(end).replace('[projection(),audio(),decode()]','[projection(),audio(),earlyDecoder]');
 const marker="report('Starting Turbo backbone and audio runtime',95);";
 if(source.split(marker).length!==2)throw Error('Initialization source mismatch');
 source=source.replace(marker,decoder+'    const earlyDecoder=device===\'gpu\'?decode():Promise.resolve(undefined);\n'+marker);
 const rejection="for(const result of initialized)if(result.status==='rejected')throw result.reason;";
 if(source.split(rejection).length!==2)throw Error('Initialization failure source mismatch');
 source=source.replace(rejection,"     for(const result of initialized)if(result.status==='rejected'){const session=await earlyDecoder;await session?.release().catch(()=>{});throw result.reason;}");
 const report="const details=()=>({synthesis:";
 if(source.split(report).length!==2)throw Error('Cleanup source mismatch');
 source=source.replace(report,"    if(!gpuDecoder){const session=await earlyDecoder;await session?.release().catch(()=>{});}\n"+report);
 source=source.replace("session=await ort.InferenceSession.create(decoderGraph,{executionProviders:['webgpu','wasm']});","console.log('[v75-progress] decoder session start');session=await ort.InferenceSession.create(decoderGraph,{executionProviders:['webgpu','wasm']});console.log('[v75-progress] decoder session end');");
 source=source.replace('const outputs=await session.run(feed);',"console.log('[v75-progress] decoder warmup start');const outputs=await session.run(feed);console.log('[v75-progress] decoder warmup end');");
 source=source.replace('Promise.allSettled([initBackbone(),initAudio()])',"Promise.allSettled([initBackbone().then(x=>(console.log('[v75-progress] backbone end'),x)),initAudio().then(x=>(console.log('[v75-progress] CPU audio end'),x))])");
 return source;
}
function instrument(source){
 const replace=(before,after)=>{if(source.split(before).length!==2)throw Error(`Trace source mismatch: ${before}`);source=source.replace(before,after);};
 for(const [expr,name] of [
  ['loadSeaPronunciation(loadSeaBytes)','pronunciation'],["asset('voices.json').then(response=>response.json())",'voice-bank-fetch-parse'],
  ["asset('turbo-simd.wasm').then(response=>response.arrayBuffer())",'wasm-module-fetch'],["bytes('heads')",'heads-fetch-decompress'],
  ['loadWasmRuntime()','ort-runtime'],["graph('acoustic')",'acoustic-graph-fetch-decompress'],["graph('decoder')",'decoder-graph-fetch-decompress'],
  ['initBackbone()','backbone-init'],['initAudio()','cpu-audio-init'],
  ['session(acousticGraph)','cpu-acoustic-session'],['session(decoderGraph)','cpu-decoder-session'],
  ['projection()','projection-setup'],['audio()','gpu-acoustic-setup'],['decode()','gpu-decoder-setup'],
  ["ort.InferenceSession.create(decoderGraph,{executionProviders:['webgpu','wasm']})",'gpu-decoder-session'],
  ["acoustic.init('tile8-merge-int',selected,false,{api,weightsBase,heads,acousticGraph})",'gpu-acoustic-init'],
  ['acoustic.prepare64(settings)','gpu-acoustic-prepare'],['selected.candidate(nvidia?512:64,nvidia?32:16,false)','projection-candidate'],
  ['selected.preparePrefill64(...(nvidia?[8,64,64]:[8,256,32]))','projection-prefill']])
  replace(expr,`globalThis.__v75span(${JSON.stringify(name)},()=>${expr})`);
 replace('    loadBackbone(report),','    globalThis.__v75span("backbone-assets",()=>loadBackbone(report)),');
 replace('const outputs=await session.run(feed);','const outputs=await globalThis.__v75span("gpu-decoder-warmup",()=>session.run(feed));');
 return source;
}
async function main(){
 for(let launch=0;launch<count;launch++){
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--enable-unsafe-webgpu','--disable-background-timer-throttling','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows',`--use-adapter-luid=${luid}`]});
  try{
   const page=await browser.newPage();
   page.on('pageerror',error=>console.error('page error:',error.message));
   page.on('console',message=>{if(message.text().startsWith('[v75-progress]'))console.error(message.text());});
   if(mode.startsWith('blank-'))await page.route('http://127.0.0.1:5178/',route=>route.fulfill({status:200,contentType:'text/html',body:'<!doctype html><title>V7.5 direct loader</title>'}));
   const arm=mode==='blank-warmup-ab'?(launch%2?'disabled':'existing'):mode==='blank-parallel-ab'?(launch%4===0||launch%4===3?'existing':'parallel'):null;
   let sourceHash;
   if(mode==='blank-trace'||mode==='blank-warmup-ab'||mode==='blank-parallel-ab'){
    let source=fs.readFileSync('public/vieneu-turbo/engine.js','utf8');
    if(mode==='blank-trace')source=instrument(source);
    if(arm==='parallel')source=parallelDecoder(source);
    if(arm==='disabled'){
     const before='const outputs=await session.run(feed);';
     if(source.split(before).length!==2)throw Error('Warmup source mismatch');
     source=source.replace(before,'const outputs={}; // Diagnostic arm: no synthetic warmup.');
    }
    sourceHash=crypto.createHash('sha256').update(source).digest('hex');
    await page.route('**/vieneu-turbo/engine.js',route=>route.fulfill({status:200,contentType:'text/javascript',body:source}));
    if(mode==='blank-trace')await page.addInitScript(()=>{globalThis.__v75trace=[];globalThis.__v75span=async(name,fn)=>{const start=performance.now();try{const value=await fn();globalThis.__v75trace.push({name,start,end:performance.now(),ok:true});return value;}catch(error){globalThis.__v75trace.push({name,start,end:performance.now(),ok:false,error:String(error)});throw error;}};});
   }
   await page.goto('http://127.0.0.1:5178/',{waitUntil:'domcontentloaded'});
   const version=browser.version();
   const order=mode==='blank-interleaved'?(launch%2?['turbo','nano']:['nano','turbo']):result.order;
   let timer;
   const evaluation=page.evaluate(async ({sentences,order})=>{
    const rows=[];
    const models={nano:['/vieneu-vector3-sea/engine.js','Minh Quân'],turbo:['/vieneu-turbo/engine.js','Quốc Tuấn']};
    for(const name of order){
     const [url,voice]=models[name];
     const progress=[];let stage='module-import';const begin=performance.now();let engine;
     try{
      const module=await import(url);const imported=performance.now();stage='model-load';
       engine=await module.loadVieneuModel((message,percent,backend,details)=>{progress.push({at:performance.now()-begin,message,percent,backend,details});console.log('[v75-progress]',name,percent,message);},false);
      const ready=performance.now();stage='synthesis';const clips=[];
      for(const text of sentences){const start=performance.now();const audio=await engine.synthesize(text,voice,new AbortController().signal,()=>{});clips.push({text,ms:performance.now()-start,samples:audio.length});}
      rows.push({name,voice,importMS:imported-begin,modelReadyMS:ready-imported,importToReadyMS:ready-begin,clips,progress});
     }catch(error){rows.push({name,voice,stage,error:String(error),progress});}
     finally{await engine?.dispose();}
    }
    const adapter=await navigator.gpu?.requestAdapter();
    return {timeOrigin:performance.timeOrigin,trace:globalThis.__v75trace||null,adapter:adapter?{vendor:adapter.info.vendor,architecture:adapter.info.architecture,description:adapter.info.description,isFallbackAdapter:adapter.info.isFallbackAdapter}:null,rows};
   },{sentences,order});
   let run;
   try{run=await Promise.race([evaluation,new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error(`Page evaluation timed out: launch ${launch}, arm ${arm}`)),90000);})]);}
   finally{clearTimeout(timer);}
   result.runs.push({launch,version,order,arm,sourceHash,...run});
   console.log(JSON.stringify(result.runs.at(-1)));
   fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n');
  }finally{await browser.close();}
 }
 result.complete=true;fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
