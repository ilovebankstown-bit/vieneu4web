// Read protobuf field boundaries without duplicating the decoder weights on disk.
function protoFields(b){
 let i=0;const read=()=>{let n=0,m=1;for(let k=0;k<10&&i<b.length;k++){const v=b[i++];n+=(v&127)*m;if(v<128)return n;m*=128}throw Error('Invalid protobuf')};
 const fields=[];
 while(i<b.length){
  const start=i,key=read(),kind=key%8;let body=i;
  if(kind===2){const n=read();body=i;i+=n}else if(kind===0)read();else if(kind===1)i+=8;else if(kind===5)i+=4;else throw Error('Unsupported model field');
  if(i>b.length)throw Error('Truncated decoder');
  fields.push({id:Math.floor(key/8),all:b.subarray(start,i),data:b.subarray(body,i)})
 }
 return fields
}
function message60(id,parts){
 const len=parts.reduce((a,b)=>a+b.length,0),prefix=[8*id+2];let n=len;
 while(n>=128){prefix.push((n%128)+128);n=Math.floor(n/128)}prefix.push(n);
 return [Uint8Array.from(prefix),...parts]
}
function prefix60(raw,last,name){
 const model=protoFields(raw),graph=protoFields(model.find(x=>x.id===7).data);
 let i=-1;const parts=[];
 for(const f of graph){
  if(f.id===1){
   if(++i>last)continue;
   if(i===last&&new TextDecoder().decode(protoFields(f.data).find(x=>x.id===2).data)!==name)throw Error('Decoder layout mismatch')
  }
  if(f.id!==12&&f.id!==13)parts.push(f.all)
 }
 parts.push(...message60(12,[...message60(1,[new TextEncoder().encode(name)]),...message60(2,[...message60(1,[Uint8Array.of(8,1)])])]));
 const chunks=model.flatMap(x=>x.id===7?message60(7,parts):[x.all]);
 const out=new Uint8Array(chunks.reduce((n,x)=>n+x.length,0));let j=0;
 for(const x of chunks){out.set(x,j);j+=x.length}return out
}
let decoderProfile60=null;
async function measure60(feed,stop,update,deep){
 const raw=(await bytes('decoder'))[1],cuts=[[339,'Projection bank','/output_proj/Conv_output_0']];
 for(const [stage,ends] of [[1,[628,874,1120,1366]],[3,[1655,1901]],[5,[2190,2436]],[7,[2725,2971,3217,3463]]]){
  ends.forEach((end,i)=>{if(deep||i===ends.length-1)cuts.push([end,'Stage '+stage+' · layer '+(i+1),'/decoder.'+stage+'/transformer/layers.'+i+'/Add_1_output_0'])})
 }
 await openGPUDecoder(update);
 const rows=[],result={frames:feed.audio_codes.dims[1],adapter:decoderAdapter,deep,rows,completed:false};
 const bench=async(session,label,end)=>{
  const times=[];let size=0;
  for(let k=0;k<5;k++){
   if(stop()||document.hidden)throw Error('Profiling interrupted');
   update(label+' · '+(k+1)+' / 5');
   const t=performance.now(),outputs=await session.run(feed);
   const data=outputs[session.outputNames[0]].data;
   const ms=performance.now()-t;size=data.byteLength;
   if(!data.length||!Number.isFinite(data[0]))throw Error('Invalid decoder output');
   if(k>=2)times.push(ms);
   for(const v of Object.values(outputs))v.dispose?.()
  }
  const median=times.slice().sort((a,b)=>a-b)[1];
  return {label,end,times,median,outputBytes:size}
 };
 result.before=await bench(audioGPU,'Full decoder before',3534);
 for(const [end,label,name] of cuts){
  if(stop())throw Error('Stopped');
  update('Preparing '+label);
  const session=await ort.InferenceSession.create(prefix60(raw,end,name),{executionProviders:['webgpu','wasm'],logSeverityLevel:3});
  try{rows.push(await bench(session,label,end))}finally{await session.release()}
 }
 rows.push(await bench(audioGPU,'Full decoder',3534));
 rows.forEach((r,i)=>r.delta=r.median-(rows[i-1]?.median||0));
 result.completed=true;return result
}
