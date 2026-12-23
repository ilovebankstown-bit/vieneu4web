// Versioned by payload/layout. The document URL keeps different extracted builds isolated.
const assetCache70='Turbo B Compact assets / 7.0 / V6.9 payloads';
const assetJobs70=new Map();
let assetDatabase70;
let assetWorkers73=[],assetWorkerIndex73=0,assetWorkerCount73=1;

function setAssetWorkers73(count){
 if(count===assetWorkerCount73)return;
 for(const worker of assetWorkers73)worker.terminate?.();
 assetWorkers73=[];assetWorkerIndex73=0;assetWorkerCount73=count;
}

function openAssets70(){
 if(!globalThis.indexedDB)return Promise.resolve(null);
 return assetDatabase70??=new Promise(resolve=>{
  const request=indexedDB.open(assetCache70,1);
  request.onupgradeneeded=()=>request.result.createObjectStore('assets');
  request.onsuccess=()=>resolve(request.result);
  request.onerror=request.onblocked=()=>resolve(null);
 }).catch(()=>null);
}

function assetStore70(db,mode,key,value){
 return new Promise((resolve,reject)=>{
  const transaction=db.transaction('assets',mode);
  const store=transaction.objectStore('assets');
  const request=value===undefined?store.get(key):store.put(value,key);
  transaction.oncomplete=()=>resolve(request.result);
  transaction.onabort=transaction.onerror=()=>reject(transaction.error);
 });
}

function loadPayload70(name){
 return new Promise((resolve,reject)=>{
  const script=document.createElement('script');
  script.src=name+'.js';
  script.onerror=()=>{script.remove();reject(Error('Missing '+script.src+' • extract the complete ZIP first.'));};
  script.onload=()=>{
   const payload=globalThis.PAYLOAD;
   globalThis.PAYLOAD=null;
   script.remove();
   if(!Array.isArray(payload)||typeof payload[1]!=='string')reject(Error('Invalid payload: '+name));
   else resolve(payload);
  };
  document.head.append(script);
 });
}

async function unpackAsset70(encoded,brotliURL,brotliBlob){
 const decode=text=>Uint8Array.fromBase64?Uint8Array.fromBase64(text):Uint8Array.from(atob(text),c=>c.charCodeAt(0));
 const packed=decode(encoded);
 if(packed[0]===31&&packed[1]===139){
  const stream=new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
 }
 globalThis.brotli70??=import(brotliURL).then(async module=>{
  await module.default({module_or_path:decode(brotliBlob)});
  return module;
 }).catch(error=>{globalThis.brotli70=null;throw error;});
 return (await globalThis.brotli70).decompress(packed);
}

function openAssetWorker70(){
 const pending=new Map();
 const source=`${unpackAsset70}\n${tileForGPU}\nconst brotliURL=${JSON.stringify(brURL)},brotliBlob=${JSON.stringify(brBlob)};
 onmessage=async ({data:{id,encoded,meta,tiled}})=>{
  try{
   const bytes=await unpackAsset70(encoded,brotliURL,brotliBlob);
   if(tiled)tileForGPU(meta,bytes);
   postMessage({id,bytes},[bytes.buffer]);
  }
  catch(error){postMessage({id,error:error.message});}
 };`;
 const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
 let worker;
 try{worker=new Worker(url);}finally{URL.revokeObjectURL(url);}
 let next=0;
 worker.onmessage=({data:{id,bytes,error}})=>{
  const job=pending.get(id);
  pending.delete(id);
  if(error)job.reject(Error(error));else job.resolve(bytes);
 };
  const fail=()=>{
   worker.terminate();
   submit.failed=true;
  for(const job of pending.values())job.reject(Error('Asset worker unavailable'));
  pending.clear();
 };
 worker.onerror=worker.onmessageerror=fail;
 const submit=(encoded,meta,tiled)=>new Promise((resolve,reject)=>{
  const id=++next;
  pending.set(id,{resolve,reject});
  try{worker.postMessage({id,encoded,meta,tiled});}catch{fail();}
 });
 submit.close=fail;
 return submit;
}

async function readPayload70(name,tiled){
 const [meta,encoded]=await loadPayload70(name);
 try{
  const index=assetWorkerIndex73++%assetWorkerCount73;
  const worker=assetWorkers73[index];
  if(!worker||worker.failed)assetWorkers73[index]=openAssetWorker70();
  return [meta,await assetWorkers73[index](encoded,meta,tiled)];
 }
 catch{
  const bytes=await unpackAsset70(encoded,brURL,brBlob);
  if(tiled)tileForGPU(meta,bytes);
  return [meta,bytes];
 }
}

const assetSources70={};
function bytes(name,tiled=false){
 const asset=tiled?name+'/gpu-tiles':name;
 const selected=name==='mixed'?document.getElementById('mixedFile73')?.files[0]:null;
 if(selected)return mixedBinary73(selected).then(container=>cachedAsset73(asset,container.kind===3&&!tiled?null:container,tiled,name));
 return cachedAsset73(asset,null,tiled,name);
}

function cachedAsset73(asset,container,tiled,name){
 const key=location.href.split(/[?#]/,1)[0]+'#'+asset+(container?'#binary73/'+container.key:'');
 if(!assetJobs70.has(key)){
  const load=(async()=>{
   const db=await openAssets70();
   const cached=db&&await assetStore70(db,'readonly',key).catch(()=>null);
   assetSources70[asset]=cached?'indexedDB':'package';
   if(cached)return cached;
   const value=container?await readMixedBinary73(container,tiled):await readPayload70(name,tiled);
   if(container)assetSources70[asset]='binary';
   // IndexedDB clones the data before callers can modify or transfer it.
   if(db)assetStore70(db,'readwrite',key,value).catch(()=>{});
   return value;
  })();
  assetJobs70.set(key,load);
  const remove=()=>assetJobs70.delete(key);
  load.then(remove,remove);
 }
 return assetJobs70.get(key);
}
