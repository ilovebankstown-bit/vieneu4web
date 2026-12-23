// Each resident sequence owns its KV, draws, history and acoustic scratch.
// Parameters 40..47 map dispatch rows to occupied slots; 48..55 hold KV positions.
const stateWords69=65536, packedWords69=1536, workWords69=15*768;

async function pipelines69(device,layout,code,entries){
 const module=device.createShaderModule({code});
 const errors=(await module.getCompilationInfo()).messages.filter(message=>message.type==='error');
 if(errors.length)throw Error(errors.map(error=>`${error.lineNum}: ${error.message}`).join('\n'));
 return Object.fromEntries(await Promise.all(entries.map(async entryPoint=>[entryPoint,
  await device.createComputePipelineAsync({layout,compute:{module,entryPoint}})])));
}

function backboneRows69(){
 const start=shaderText.indexOf('var<workgroup> sharedSum');
 return shaderText.slice(0,shaderText.indexOf('@compute'))+shaderText.slice(start)
  .replace('let pos=p[1]+row;', 'let pos=p[48u+g.y];')
  .replace('let pos=row+p[1];', 'let pos=p[48u+g.y];')
  .replace(/fn (norm|rotate|attention|swish)\(([^\n]+)\)\{/g,
   'fn $1($2){\n  let state=p[1]*p[40u+g.y];let cache=p[39]*p[40u+g.y];')
  .replace(/a\[p\[5\]\+pos/g,'a[cache+p[5]+pos')
  .replace(/a\[p\[6\]\+pos/g,'a[cache+p[6]+pos')
  .replace('let k=p[4]+256u*t+off;', 'let k=cache+p[4]+256u*t+off;')
  .replace('a[p[5]+t*256u', 'a[cache+p[5]+t*256u')
  .replace('let x=p[2]+g.x*768u;let y=p[3]+g.x*768u;',
   'let x=state+p[2]+g.x*768u;let y=state+p[3]+g.x*768u;')
  .replace('let b=select(', 'let b=state+select(')
  .replace('=a[p[7]+row*256u', '=a[state+p[7]+row*256u')
  .replace('let q=p[2]+g.x*64u;', 'let q=state+p[2]+g.x*64u;')
  .replace('a[p[3]+g.x*64u', 'a[state+p[3]+g.x*64u')
  .replaceAll('a[p[2]+g.x]', 'a[state+p[2]+g.x]')
  .replaceAll('a[p[3]+g.x]', 'a[state+p[3]+g.x]');
}

async function backbonePipelines69(backbone,width){
 const key=JSON.stringify([width,backbone.choice.tag,backbone.hybrid]);
 const cache=backbone.sentencePipelines69??=new Map();
 if(cache.has(key))return cache.get(key);
 const d=backbone.d,layout=backbone.pl;
 backbone.sentenceRows69??=await pipelines69(d,layout,backboneRows69(),['norm','rotate','attention','swish']);
 const packed=/^(?:bench|r)(\d+)w(\d+)/.exec(backbone.choice.tag);
 if(backbone.choice.tag&&!packed&&!Object.keys(projectionKinds63).every(kind=>backbone.hybrid?.[kind])){
  throw Error('Sentence batching requires a packed reduction or a complete hybrid.');
 }
 const size=packed?+packed[1]:64,columns=packed?+packed[2]:64;
 const tag=`seq${width}`;
 const baseEntries=[3,4].map(bits=>`project${bits}x${width}${tag}`);
 const hybrid=backbone.hybrid||{};
 const defaults=Object.keys(projectionKinds63).filter(kind=>!hybrid[kind]);
 const projections={};
 if(defaults.length){
  const headers=shaderText.slice(0,shaderText.indexOf('@compute'));
  const pipes=await pipelines69(d,layout,headers+`var<workgroup> partial:array<f32,${size*width}>;`+
   [3,4].map(bits=>projectionSource(bits,width,size,columns,tag,false,true)).join('\n'),baseEntries);
  for(const kind of defaults)projections[kind]={columns,pipe:pipes[`project${projectionKinds63[kind].bits}x${width}${tag}`]};
 }
 await Promise.all(Object.entries(hybrid).map(async ([kind,{config}])=>{
  const pipes=await pipelines69(d,layout,specializedProjection63(kind,backbone.projectionShape63(kind),config,width),[kind]);
  projections[kind]={columns:config.width,pipe:pipes[kind]};
 }));
 const result={...backbone.sentenceRows69,projections};
 cache.set(key,result);
 return result;
}

function acousticMatrix69(width){
 const emit=fn=>Array.from({length:width},(_,i)=>fn(i)).join('\n');
 return `
 var<workgroup> batchDot69:array<i32,${64*width}>;
 var<workgroup> batchUp69:array<i32,${64*width}>;
 fn batchMatrix69(i:u32,g:vec3u,paired:bool){
  let c=g.x*8u+i%8u;let n=p[1];let k=p[0]/4u;
  ${emit(row=>`let slot${row}=p[40u+${row}u];var acc${row}=0i;var up${row}=0i;`)}
  for(var j=i/8u;j<k;j+=8u){
   let index=c+j*n;let main=w[p[2]+index];
   var upWeight=0u;if(paired){upWeight=w[p[6]+index];}
   ${emit(row=>`if(${row}u<p[38]){
    let x=packedX[slot${row}*${packedWords69}u+g.y*k+j];
    acc${row}+=dot4I8Packed(x,main);if(paired){up${row}+=dot4I8Packed(x,upWeight);}
   }`)}
  }
  ${emit(row=>`batchDot69[${row*64}u+i]=acc${row};if(paired){batchUp69[${row*64}u+i]=up${row};}`)}
  workgroupBarrier();
  for(var stride=32u;stride>=8u;stride>>=1u){
   if(i<stride){${emit(row=>`let index${row}=${row*64}u+i;
    batchDot69[index${row}]+=batchDot69[index${row}+stride];
    if(paired){batchUp69[index${row}]+=batchUp69[index${row}+stride];}`)}}
   workgroupBarrier();
  }
  if(i<8u){${emit(row=>`if(${row}u<p[38]){
   let state=slot${row}*${stateWords69}u;let scale=a[state+59998u];let zero=i32(a[state+59999u]);
   let y=f32(batchDot69[${row*64}u+i]+zero*bitcast<i32>(w[p[3]+n+c]))*(scale*wt(p[3]+c));
   let dst=state+p[4]+g.y*p[5]+c;
   if(paired){
    let up=f32(batchUp69[${row*64}u+i]+zero*bitcast<i32>(w[p[7]+n+c]))*(scale*wt(p[7]+c));
    a[dst]=y*(1.f/(1.f+exp(-y)))*up;
   }else if(p[6]!=0u){a[dst]+=y;}else{a[dst]=y;}
  }`)}}
 }
 @compute @workgroup_size(64)
 fn batchMat69(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){batchMatrix69(i,g,false);}
 @compute @workgroup_size(64)
 fn batchGate69(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){batchMatrix69(i,g,true);}`;
}

function acousticRows69(source){
 // Workgroup scratch remains local to each sequence. Only storage arrays are rebased.
 return `var<private> state69:u32;var<private> packed69:u32;\n`+source
  .replace(/\ba\[/g,'a[state69+')
  .replace(/\bpackedX\[/g,'packedX[packed69+')
  .replace(/(@compute @workgroup_size\(\d+\)\s+fn \w+\()([^{]*?)\)\s*\{/g,(_match,start,args)=>{
   const builtin=/@builtin\((?:workgroup_id|global_invocation_id)\) (\w+):vec3u/.exec(args);
   const coordinate=builtin?.[1]||'group69';
   const signature=builtin?args:`${args}${args.trim()?',':''}@builtin(workgroup_id) group69:vec3u`;
   return `${start}${signature}){\n let slot69=p[40u+${coordinate}.z];state69=slot69*${stateWords69}u;packed69=slot69*${packedWords69}u;`;
  });
}

async function acousticPipelines69(engine,width,sampling){
 const rowCache=engine.sentenceAcousticRows69??=new Map();
 const matrixCache=engine.sentenceAcousticMatrices69??=new Map();
 const [source,sampler,score]={
  '':['','sampleMerge'],rank:[acousticRank64(),'sampleRank'],
  bitonic:[acousticBitonic64,'sampleBitonic'],fused:[acousticFused64,'sampleRank','scoreLocal']
 }[sampling];
 if(!rowCache.has(sampling)){
  const entries=[...new Set(engine.ops.map(([name])=>name))].filter(name=>!['att','mat8','gate8','sampleMerge'].includes(name));
  const rows=await pipelines69(engine.d,engine.feedbackLayout,acousticRows69(engine.shader69+source),
   [...entries,'attShared','feedback',sampler,...(score?[score]:[])]);
  rowCache.set(sampling,rows);
 }
 if(!matrixCache.has(width)){
  const matrices=await pipelines69(engine.d,engine.feedbackLayout,acousticBindings+acousticMatrix69(width),['batchMat69','batchGate69']);
  matrixCache.set(width,matrices);
 }
 return {...rowCache.get(sampling),...matrixCache.get(width),sampler,score};
}

class SentenceBatch69{
 constructor(engine,width,batch,requests,anchor,options){
  this.engine=engine;this.backbone=engine.shared;this.d=engine.d;
  this.width=width;this.batch=batch;this.requests=requests;this.anchor=anchor;this.options=options;
  this.buffers=[];this.timings=[];
  this.promptRows=requests.reduce((max,request)=>Math.max(max,request.rows),0);
  this.kvRows=requests.reduce((max,request)=>Math.max(max,request.rows+request.cap-1),0);
  if(this.promptRows>512||this.kvRows>1024)throw Error('Shorten the sentence');
  this.kvWords=this.kvRows*256;
  this.cacheStride=24*this.kvWords;
  this.scratch=width*(workWords69+this.cacheStride);
 }
 buffer(size,usage){
  const buffer=this.d.createBuffer({size,usage});
  this.buffers.push(buffer);
  return buffer;
 }
  group(layout,buffers){
  return this.d.createBindGroup({layout,entries:buffers.map((buffer,binding)=>({binding,resource:{buffer,size:binding===2?256:buffer.size}}))});
  }
  scratchRows(){return this.promptRows;}
  async init(){
  const {d,backbone:b,engine:g,width,batch,options}=this;
   const stateBytes=(this.scratch+this.scratchRows()*workWords69)*4;
  if(stateBytes>Math.min(d.limits.maxStorageBufferBindingSize,d.limits.maxBufferSize))throw Error('Sentence batch exceeds the GPU storage limit');
  [this.backbonePipes,this.acousticPipes,this.prefill]=await Promise.all([
   backbonePipelines69(b,width),acousticPipelines69(g,width,options.sampling),
   options.prefill?b.preparePrefill64(...options.prefill.split('/').map(Number)):null
  ]);
  const storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST;
  const state=storage|GPUBufferUsage.COPY_SRC;
  this.state=this.buffer(stateBytes,state);
  this.acoustic=this.buffer(width*stateWords69*4,state);
  this.packed=this.buffer(width*packedWords69*4,state);
  this.backboneParams=this.buffer((width+batch)*32768,storage);
  this.acousticParams=this.buffer(g.ops.length*256,storage);
  this.backboneGroup=this.group(b.layout69,[b.weights69,this.state,this.backboneParams,b.weights69]);
  const [weights,,,heads,book]=g.bindings69;
  this.acousticGroup=this.group(g.layout69,[weights,this.acoustic,this.acousticParams,heads,book,this.packed]);
  this.readBytes=width*batch*68;
  this.read=this.buffer(this.readBytes+(options.measure?batch*32+16:0),GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
  this.draws=new Float32Array(width*batch*18);
  this.drawBuffer=this.buffer(this.draws.byteLength,GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC);
  this.acousticWords=g.params69.slice(0,g.ops.length*64);
  this.backboneWords=new Uint32Array(128*64);
  if(options.measure){
   this.query=d.createQuerySet({type:'timestamp',count:batch*4+2});
   this.resolve=this.buffer(256,GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC);
  }
 }
 clock(index){
  return this.query?{timestampWrites:{querySet:this.query,beginningOfPassWriteIndex:index,endOfPassWriteIndex:index+1}}:{};
 }
 cacheOffset(slot){return this.width*workWords69+slot*this.cacheStride;}
  prefillState(encoder,lane,input,paramSlot){
  const b=this.backbone;
  const saved=b.prefill64;
  b.prefill64=this.prefill;
  try{
   const hidden=b.encode(input,0,encoder,true,paramSlot,{}, {group:this.backboneGroup,params:this.backboneParams,
    scratch:this.scratch,promptRows:this.promptRows,cache:this.cacheOffset(lane.slot),kvRows:this.kvRows});
   encoder.copyBufferToBuffer(this.state,hidden,this.acoustic,lane.slot*stateWords69*4,3072);
   }finally{b.prefill64=saved;}
  }
  prefillAdded(encoder,added,uploads){
   const d=this.d;
   for(const [i,lane] of added.entries()){
    const input=lane.input(),bytes=input.byteLength;
    const upload=d.createBuffer({size:bytes,usage:GPUBufferUsage.COPY_SRC,mappedAtCreation:true});
    uploads.push(upload);
    this.buffers.push(upload);
    new Float32Array(upload.getMappedRange()).set(input);
    upload.unmap();
    encoder.copyBufferToBuffer(upload,0,this.state,this.scratch*4,bytes);
    this.prefillState(encoder,lane,input,i);
   }
  }
  decodeRows(encoder,lanes,paramSlot,frame){
  const {backbone:b,backbonePipes:pipes,backboneWords:params}=this;
  const pass=encoder.beginComputePass(this.clock(frame*4));
  let jobIndex=0;
  const job=(pipe,x,y,...args)=>{
   const offset=jobIndex++*64;
   params.set([lanes.length,workWords69,...args],offset);
   params[offset+39]=this.cacheStride;
   for(const [index,lane] of lanes.entries()){
    params[offset+40+index]=lane.slot;
    params[offset+48+index]=lane.rows+lane.submitted-1;
   }
   pass.setPipeline(pipe);
   pass.setBindGroup(0,this.backboneGroup,[32768*paramSlot+offset*4]);
   pass.dispatchWorkgroups(x,y);
  };
  if(lanes.length){
   const x=0,z=H,q=2*H,k=3*H,v=4*H,o=5*H,g=7*H,up=11*H;
   const mat=(kind,id,src,add,...dst)=>{
    const {columns,pipe}=pipes.projections[kind];
    const {end,args}=b.projectionParams(id,src,add,dst);
    job(pipe,end/columns,1,...args);
   };
   for(let l=0;l<12;l++){
    const m=l*7,w=l*1664,ck=this.cacheOffset(0)+l*2*this.kvWords,cv=ck+this.kvWords;
    job(pipes.norm,1,lanes.length,x,z,w+128);mat('qkv',m,z,0,q,k,v);
    job(pipes.rotate,16,lanes.length,q,k,w,ck,cv,v);job(pipes.attention,12,lanes.length,q,o,ck,cv);
    mat('attentionOut',m+3,o,1,x);job(pipes.norm,1,lanes.length,x,z,w+896);
    mat('gateUp',m+4,z,0,g,up);job(pipes.swish,48,lanes.length,g,up);mat('down',m+6,g,1,x);
   }
   job(pipes.norm,1,lanes.length,x,z,19968);
  }
   pass.end();
  if(jobIndex)this.d.queue.writeBuffer(this.backboneParams,32768*paramSlot,params,0,jobIndex*64);
  for(const lane of lanes)encoder.copyBufferToBuffer(this.state,(lane.slot*workWords69+H)*4,this.acoustic,lane.slot*stateWords69*4,3072);
 }
 acousticRows(encoder,lanes,frame){
  const pipes=this.acousticPipes;
  const pass=encoder.beginComputePass(this.clock(frame*4+2));
  for(const [i,[name,x,y]] of this.engine.ops.entries()){
   const matrix=name==='mat8'||name==='gate8';
   const score=pipes.score&&name==='score16'&&x===64;
   const entry=name==='mat8'?'batchMat69':name==='gate8'?'batchGate69':name==='att'?'attShared':
    name==='sampleMerge'?pipes.sampler:score?pipes.score:name;
   pass.setPipeline(pipes[entry]);
   pass.setBindGroup(0,this.acousticGroup,[i*256]);
   pass.dispatchWorkgroups(score?32:x,y,matrix?1:lanes.length);
  }
   pass.setPipeline(pipes.feedback);
  pass.setBindGroup(0,this.acousticGroup,[0]);
  pass.dispatchWorkgroups(3,1,lanes.length);
  pass.end();
  for(const [i,lane] of lanes.entries()){
   const offset=lane.slot*stateWords69*4;
   encoder.copyBufferToBuffer(this.acoustic,offset,this.state,lane.slot*workWords69*4,3072);
   encoder.copyBufferToBuffer(this.acoustic,offset+60000*4,this.read,(frame*this.width+i)*68,68);
  }
 }
  async run(temp,abort,log,onResults){
  const {d,width,batch,requests}=this;
  const lanes=[],results=[],anchorOffset=63000*4,zeroHistory=new Uint32Array(512);
  let next=0,completed=0;
  while(next<requests.length||lanes.length){
   if(abort())throw Error('Generation stopped.');
   const start=performance.now(),occupied=new Set(lanes.map(lane=>lane.slot));
   const added=[],uploads=[];
   for(let slot=0;slot<width&&next<requests.length;slot++){
    if(occupied.has(slot))continue;
    const request=requests[next];
    const lane={...request,index:next++,slot,frames:[],submitted:0,ended:false};
    lanes.push(lane);added.push(lane);
    d.queue.writeBuffer(this.acoustic,slot*stateWords69*4+anchorOffset,this.anchor);
    d.queue.writeBuffer(this.packed,slot*packedWords69*4+4096,zeroHistory);
   }
    const encoder=d.createCommandEncoder();
   const prefillIndex=batch*4;
   if(this.query)encoder.beginComputePass({timestampWrites:{querySet:this.query,beginningOfPassWriteIndex:prefillIndex}}).end();
    this.prefillAdded(encoder,added,uploads);
   if(this.query)encoder.beginComputePass({timestampWrites:{querySet:this.query,endOfPassWriteIndex:prefillIndex+1}}).end();
   const sampleCount=Math.min(batch,Math.min(...lanes.map(lane=>lane.cap-lane.frames.length)));
   const slotMap=lanes.map(lane=>lane.slot);
   for(let i=0;i<this.engine.ops.length;i++){
    this.acousticWords[i*64+38]=lanes.length;
    this.acousticWords.set(slotMap,i*64+40);
   }
   d.queue.writeBuffer(this.acousticParams,0,this.acousticWords);
   log(`GPU sentence batch · ${lanes.length} active · ${completed}/${requests.length} completed`);
   for(let frame=0;frame<sampleCount;frame++){
    this.decodeRows(encoder,lanes.filter(lane=>lane.submitted),width+frame,frame);
    for(const [i,lane] of lanes.entries()){
     const offset=(frame*width+i)*18;
     for(let j=0;j<16;j++)this.draws[offset+j]=lane.rng();
     this.draws[offset+16]=temp;
     this.draws[offset+17]=lane.submitted++;
     encoder.copyBufferToBuffer(this.drawBuffer,offset*4,this.acoustic,(lane.slot*stateWords69+60100)*4,72);
    }
    this.acousticRows(encoder,lanes,frame);
   }
   d.queue.writeBuffer(this.drawBuffer,0,this.draws,0,width*sampleCount*18);
   if(this.query){
    encoder.resolveQuerySet(this.query,0,batch*4+2,this.resolve,0);
    encoder.copyBufferToBuffer(this.resolve,0,this.read,this.readBytes,batch*32+16);
   }
   d.queue.submit([encoder.finish()]);
   const submitted=performance.now();
   await this.read.mapAsync(GPUMapMode.READ);
   let gpuMS=null,prefillGPU=null;
   try{
    if(this.engine.error||this.backbone.failed)throw Error(this.engine.error||this.backbone.failed);
    const range=this.read.getMappedRange(),data=new Float32Array(range,0,width*sampleCount*17);
    if(this.query){
     const stamps=new BigUint64Array(range,this.readBytes,batch*4+2);
     const ms=i=>stamps[i]>0n&&stamps[i+1]>=stamps[i]?Number(stamps[i+1]-stamps[i])/1e6:null;
     gpuMS=Array.from({length:sampleCount},(_,i)=>({backbone:ms(i*4),acousticAndFeedback:ms(i*4+2)}));
     prefillGPU=added.length?ms(prefillIndex):null;
    }
    for(const [i,lane] of lanes.entries()){
     for(let frame=0;frame<sampleCount&&!lane.ended;frame++){
      const offset=(frame*width+i)*17;
      const codes=Array.from(data.subarray(offset,offset+16)),flag=data[offset+16];
      if((flag!==0&&flag!==1)||codes.some(code=>!Number.isInteger(code)||code<0||code>=1024))throw Error('Invalid GPU frame');
      lane.frames.push(codes);lane.ended=!!flag;
     }
     if(lane.ended||lane.frames.length===lane.cap){
      results[lane.index]={promptRows:lane.rows,frames:lane.frames,submitted:lane.submitted,ended:lane.ended};
      completed++;
     }
    }
   }finally{this.read.unmap();}
   for(const upload of uploads)upload.destroy();
   this.buffers.length-=uploads.length;
    this.timings.push({active:slotMap,admitted:added.map(lane=>lane.index),submitted:sampleCount*lanes.length,
     wall:performance.now()-start,wait:performance.now()-submitted,prefillGPU,gpuMS});
    onResults?.(results);
   for(let i=lanes.length-1;i>=0;i--)if(results[lanes[i].index])lanes.splice(i,1);
  }
  return {results,timings:this.timings};
 }
 dispose(){
  this.query?.destroy();
  for(const buffer of this.buffers)buffer.destroy();
 }
}
