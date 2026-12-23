// Local sea-g2p 0.13.0. The dictionary is passed once into the WASM heap.
let seaApi;
const utf8=new TextEncoder(),readUtf8=new TextDecoder();
async function startSea(){
 const {instance}=await WebAssembly.instantiate((await bytes('seacore'))[1],{});
 const api=instance.exports,dict=(await bytes('seadict'))[1],d=new DataView(dict.buffer);
 if(d.getUint32(0,true)!==0x50414553)throw Error('Missing SEAP header');
 for(let j=0;j<3;j++){
  let k=d.getUint32(20+4*j,true),n=d.getUint32(8+4*j,true)*(j+1),sum=0;
  for(let i=0;i<n;i++,k+=4){sum=(sum+d.getUint32(k,true))>>>0;d.setUint32(k,sum,true)}
 }
 const ptr=api.alloc(dict.length);
 new Uint8Array(api.memory.buffer,ptr,dict.length).set(dict);
 api.setdict(ptr,dict.length);
 seaApi=api;
}
function sea(s,mode){
 const a=utf8.encode(s),p=seaApi.alloc(a.length);
 new Uint8Array(seaApi.memory.buffer,p,a.length).set(a);
 const q=seaApi.process(p,a.length,mode);
 return readUtf8.decode(new Uint8Array(seaApi.memory.buffer,q,seaApi.size()))
}
function sentences(s,aware=true){
 const result=[];let pos=0,depth=0,quoted=false;
 for(let i=0;i<s.length;i++){
  const c=s[i];
  if(aware&&c==='"')quoted=!quoted;
  else if(aware&&'([{“‘«‹「『'.includes(c))depth++;
  else if(aware&&')]}”’»›」』'.includes(c))depth=Math.max(0,depth-1);
  else if(!depth&&!quoted&&'.!?…'.includes(c)){
   while(i+1<s.length&&'.!?…'.includes(s[i+1]))i++;
   while(i+1<s.length&&`)]}”’»›」』"'`.includes(s[i+1]))i++;
   if(!s[i+1]||/\s/u.test(s[i+1])){result.push(s.slice(pos,i+1).trim());pos=i+1}
  }
 }
 if(quoted||depth)return sentences(s,false);
 result.push(s.slice(pos).trim());return result.filter(Boolean)
}
function originalReading(input,overrides=''){
 if(!seaApi)throw Error('Loading Vietnamese pronunciation data…');
 let s=input.normalize('NFC'),notes=[],mapping=new Map();
 for(const line of overrides.normalize('NFC').split('\n')){
  if(!line.trim())continue;
  const i=line.indexOf('='),k=line.slice(0,i).trim(),v=line.slice(i+1).trim();
  if(i<1||!k||!v){notes.push('Check dictionary entry “'+line+'”');continue}
  mapping.set(k,v)
 }
 if(mapping.size){
  const keys=[...mapping.keys()].sort((a,b)=>b.length-a.length).map(k=>k.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'));
  s=s.replace(new RegExp('(?<![\\p{L}\\d_])(?:'+keys.join('|')+')(?![\\p{L}\\d_])','gu'),v=>mapping.get(v))
 }
 const groups=[];
 for(const para of s.split(/[\r\n]+/)){
  let buffer='';
  const flush=()=>{if(buffer)groups.push(sea(buffer,2));buffer=''};
  for(const raw of sentences(para)){
   const line=sea(raw,0).trim();
   if(!line)continue;
   const parts=line.length<=140?[line]:line.match(/<en>.*?<\/en>[.,!?]?|\S+/gu)||[];
   for(const part of parts){
    if(buffer&&buffer.length+1+part.length>(part.length<=15?155:140))flush();
    buffer+=(buffer?' ':'')+part
   }
  }
  flush()
 }
 const chunks=[],missing=new Set();
 for(const part of groups){
  const ph=sea(sea(part,3),1);
  const filtered=ph;
  if(/[\p{L}]/u.test(filtered))chunks.push(filtered);
 }
 if(missing.size)notes.push('Nano skipped unsupported sounds '+[...missing].join(' '));
 const text=groups.join(' ').replace(/<\/?en>/gi,'');
 return {text,chunks,notes:notes.join(' · ')}
}
