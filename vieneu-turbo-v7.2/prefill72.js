// Dense prompt rows share the packed projection dispatches. Only rotate and
// attention need the row's sentence-local position and KV base.
function promptRows72(){
 return shaderText.slice(0,shaderText.indexOf('@compute'))+
  '@group(0) @binding(3) var<storage,read> rowInfo:array<vec2u>;\n'+
  shaderText.slice(shaderText.indexOf('var<workgroup> sharedSum'))
   .replace('let pos=p[1]+row;', 'let pos=rowInfo[row].x;let cache=rowInfo[row].y;')
   .replace('let pos=row+p[1];', 'let pos=rowInfo[row].x;let cache=rowInfo[row].y;')
   .replaceAll('a[p[5]+pos','a[cache+p[5]+pos')
   .replaceAll('a[p[6]+pos','a[cache+p[6]+pos')
   .replace('let k=p[4]+256u*t+off;', 'let k=cache+p[4]+256u*t+off;')
   .replace('a[p[5]+t*256u', 'a[cache+p[5]+t*256u');
}

class SentenceBatch72 extends SentenceBatch69{
 scratchRows(){return this.promptRowsTotal||super.scratchRows();}
 async init(){
  const {backbone:b,d,width}=this;
  const totalRows=this.requests.map(r=>r.rows).sort((a,b)=>b-a).slice(0,width).reduce((a,b)=>a+b,0);
  const storageLimit=Math.min(d.limits.maxStorageBufferBindingSize,d.limits.maxBufferSize);
  if((this.scratch+totalRows*workWords69)*4>storageLimit||totalRows*48>d.limits.maxComputeWorkgroupsPerDimension){
   await super.init();return;
  }
  this.promptRowsTotal=totalRows;
  const ready=b.promptRows72??=pipelines69(d,b.pl,promptRows72(),['rotate','attention']).catch(error=>{b.promptRows72=null;throw error;});
  await Promise.all([super.init(),ready]);
  this.promptPipes=await ready;
  this.rowInfo=this.buffer(totalRows*8,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
  this.promptGroup=this.group(b.layout69,[b.weights69,this.state,this.backboneParams,this.rowInfo]);
  this.promptInput=new Float32Array(totalRows*H);
  this.promptInfo=new Uint32Array(totalRows*2);
 }
 prefillAdded(encoder,added,uploads){
  if(added.length<2||!this.promptPipes){super.prefillAdded(encoder,added,uploads);return;}
  const {backbone:b,d,promptRowsTotal:n,promptInput,promptInfo}=this;
  const ordered=added.slice().sort((a,b)=>a.rows-b.rows);
  let rows=0;
  for(const lane of ordered){
   promptInput.set(lane.input(),rows*H);
   for(let pos=0;pos<lane.rows;pos++){
    promptInfo[2*(rows+pos)]=pos;promptInfo[2*(rows+pos)+1]=this.cacheOffset(lane.slot);
   }
   rows+=lane.rows;
  }
  d.queue.writeBuffer(this.state,this.scratch*4,promptInput,0,rows*H);
  d.queue.writeBuffer(this.rowInfo,0,promptInfo,0,rows*2);
  const x=this.scratch,z=x+n*H,q=z+n*H,k=q+n*H,v=k+n*H,o=v+n*H,g=o+2*n*H,up=g+4*n*H;
  const params=this.backboneWords,pass=encoder.beginComputePass();
  const tile=this.prefill?.rows||4;
  let jobs=0;
  const job=(name,count,args,tiled=false)=>{
   params.set([rows,0,...args],jobs*64);
   pass.setPipeline(this.promptPipes[name]||b.pipes[name]);
   pass.setBindGroup(0,this.promptGroup,[jobs++*256]);
   pass.dispatchWorkgroups(count,tiled?Math.ceil(rows/tile):1);
  };
  const mat=(id,source,add,...dest)=>{
   const {end,args}=b.projectionParams(id,source,add,dest);
   job(b.projectionEntry(id,tile,this.prefill),end/(this.prefill?.width||64),args,true);
  };
  for(let l=0;l<12;l++){
   const m=l*7,w=l*1664,ck=l*2*this.kvWords,cv=ck+this.kvWords;
   job('norm',rows,[x,z,w+128]);mat(m,z,0,q,k,v);
   job('rotate',rows*16,[q,k,w,ck,cv,v]);job('attention',rows*12,[q,o,ck,cv]);
   mat(m+3,o,1,x);job('norm',rows,[x,z,w+896]);
   mat(m+4,z,0,g,up);job('swish',rows*48,[g,up]);mat(m+6,g,1,x);
  }
  let end=0;
  for(const lane of ordered){end+=lane.rows;job('norm',1,[x+(end-1)*H,z+(end-1)*H,19968]);}
  pass.end();
  d.queue.writeBuffer(this.backboneParams,0,params,0,jobs*64);
  end=0;
  for(const lane of ordered){
   end+=lane.rows;
   encoder.copyBufferToBuffer(this.state,(z+(end-1)*H)*4,this.acoustic,lane.slot*stateWords69*4,H*4);
  }
 }
}
