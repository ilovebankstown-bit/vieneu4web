// Experimental operation isolation. The engine response is extended in memory;
// production files are never changed. Run against the local Vite server.
const {chromium}=require('playwright-core');
const fs=require('node:fs');
const crypto=require('node:crypto');
const card=process.argv[2]||'nvidia', arm=process.argv[3]||'A';
const output=process.argv[4]||`${__dirname}/isolate-${card}-${arm}.json`;
if(!['nvidia','amd'].includes(card)||!['A','B','C','D','E','F','G','H','I'].includes(arm))throw Error('Usage: isolate-init.cjs nvidia|amd A|B|C|D|E|F|G|H|I [output]');
const luid=card==='nvidia'?'0,59893':'0,62775';
const extension=`
export async function v75Isolate(arm,emit){
 const run=async(name,deps,fn)=>{emit({type:'start',name,deps});try{const result=await fn();emit({type:'end',name});return result}catch(error){emit({type:'error',name,error:String(error)});throw error}};
 let runtime,acousticGraph,decoderGraph,weights,device,adapter;const sessions=[];
 const assets=await Promise.all([
  run('runtime',[],()=>loadWasmRuntime()),
  run('acoustic-graph',[],()=>brotliBytes(new URL('acoustic.brotli.bin',import.meta.url))),
  run('decoder-graph',[],()=>brotliBytes(new URL('decoder.brotli.bin',import.meta.url))),
  run('backbone-assets',[],()=>loadBackbone(()=>{})),
  run('wasm',[],()=>asset('turbo-simd.wasm').then(r=>r.arrayBuffer())),
  run('heads',[],()=>bytes('heads'))]);
 [runtime,acousticGraph,decoderGraph,weights]=assets;ort=runtime;
 await run('embeddings',['wasm','heads'],async()=>{({instance:{exports:api}}=await WebAssembly.instantiate(assets[4],{env:{powf:Math.pow,expf:Math.exp,cosf:Math.cos,sinf:Math.sin}}));heads=api.__heap_base.value;outPtr=heads+assets[5].length;weightsBase=outPtr+4096;growMemory(weightsBase);new Uint8Array(api.memory.buffer,heads,assets[5].length).set(assets[5]);});
 adapter=await run('adapter',[],()=>navigator.gpu.requestAdapter());
 if(!adapter)throw Error('No WebGPU adapter');
 emit({type:'adapter',vendor:adapter.info.vendor,architecture:adapter.info.architecture,fallback:adapter.info.isFallbackAdapter,deviceIdentifier:'not exposed by WebGPU'});
 const bb=()=>run('backbone',['backbone-assets','embeddings','adapter'],()=>startBackbone('gpu',weights));
 const decoder=()=>run('gpu-decoder',['runtime','decoder-graph'],async()=>{const s=await ort.InferenceSession.create(decoderGraph,{executionProviders:['webgpu','wasm']});sessions.push(s)});
 const cpu=()=>run('cpu-sessions',['runtime','acoustic-graph','decoder-graph'],async()=>{const create=(name,graph)=>run(name,['runtime'],async()=>{const s=await ort.InferenceSession.create(graph,{executionProviders:['wasm']});sessions.push(s)});await Promise.all([create('cpu-acoustic',acousticGraph),create('cpu-decoder',decoderGraph)]);});
 try{
  if(arm==='A')await bb();if(arm==='B')await decoder();
  if(arm==='C')await Promise.all([bb(),decoder()]);
  if(arm==='D')await Promise.all([decoder(),cpu()]);
  if(arm==='E')await Promise.all([bb(),decoder(),cpu()]);
  if(arm==='F'){await bb();await decoder()}
  if(arm==='G'){await decoder();await bb()}
  if(arm==='H'){await cpu();await decoder()}
  if(arm==='I'){await decoder();await cpu()}
 }finally{await run('release',[],async()=>{await Promise.allSettled(sessions.map(s=>s.release()));backbone?.close?.();});}
}
`;
async function main(){
 const events=[],pending=new Map(), started=Date.now();
 const artifact={format:'v75-init-isolation-v1',card,arm,luid,warmup:false,events,started,limitations:['experimental isolated operations, not production engine','worker-local event-loop heartbeat; external host watchdog','no audio or fallback parity'],status:'starting'};
 const save=()=>fs.writeFileSync(output,JSON.stringify({...artifact,pending:[...pending.entries()].map(([name,value])=>({name,...value})),elapsedMS:Date.now()-started},null,2)+'\n');
 const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--enable-unsafe-webgpu','--disable-background-timer-throttling','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows',`--use-adapter-luid=${luid}`]});
 try{
  const page=await browser.newPage();
  await page.exposeBinding('__isolateEvent',(_,e)=>{e.hostTime=Date.now();events.push(e);if(e.type==='start')pending.set(e.name,{deps:e.deps,start:e.hostTime});if(e.type==='end'||e.type==='error')pending.delete(e.name);save();});
  const source=fs.readFileSync('public/vieneu-turbo/engine.js','utf8')+extension;artifact.sourceHash=crypto.createHash('sha256').update(source).digest('hex');
  await page.route('**/vieneu-turbo/engine.js',r=>r.fulfill({status:200,contentType:'text/javascript',body:source}));
  await page.route('http://127.0.0.1:5178/',r=>r.fulfill({status:200,contentType:'text/html',body:'<!doctype html><title>V7.5 isolation</title>'}));
  await page.goto('http://127.0.0.1:5178/');artifact.browser=browser.version();artifact.status='running';save();
  let timer;
  try{
   const work=page.evaluate(async arm=>{
    const engineURL=new URL('/vieneu-turbo/engine.js',location.href).href;
    const text=`let beat;const emit=e=>postMessage({...e,worker:'isolation-worker',time:performance.now(),timeOrigin:performance.timeOrigin});onmessage=async({data})=>{beat=setInterval(()=>emit({type:'heartbeat'}),1000);try{const m=await import(${JSON.stringify(engineURL)});await m.v75Isolate(data,emit);emit({type:'done'})}catch(error){emit({type:'fatal',error:String(error),stack:error.stack})}finally{clearInterval(beat)}};`;
    const url=URL.createObjectURL(new Blob([text],{type:'text/javascript'}));const worker=new Worker(url,{type:'module'});URL.revokeObjectURL(url);
    return await new Promise(resolve=>{worker.onmessage=({data})=>{window.__isolateEvent(data);if(data.type==='done'||data.type==='fatal'){worker.terminate();resolve(data)}};worker.onerror=e=>{window.__isolateEvent({type:'worker-error',error:e.message});worker.terminate();resolve({type:'fatal',error:e.message})};worker.postMessage(arm)});
   },arm);
   const result=await Promise.race([work,new Promise(resolve=>{timer=setTimeout(()=>resolve({type:'timeout'}),60000)})]);
   artifact.status=result.type;artifact.result=result;
  }finally{clearTimeout(timer);save();}
 }catch(error){artifact.status='harness-error';artifact.error=String(error);save();}
 finally{await browser.close();save();}
 console.log(JSON.stringify({status:artifact.status,output,pending:[...pending.keys()]}));
 if(artifact.status!=='done')process.exitCode=1;
}
main().catch(error=>{console.error(error);process.exitCode=1});
