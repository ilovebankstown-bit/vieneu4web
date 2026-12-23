// The matrix boundaries are multiples of 64, so a workgroup never straddles
// two QKV or gate/up matrices. Specialize only the autoregressive row.
const projectionKinds63={qkv:{id:0,count:3,bits:4,add:0},attentionOut:{id:3,count:1,bits:4,add:1},gateUp:{id:4,count:2,bits:3,add:0},down:{id:6,count:1,bits:3,add:1}};
const projectionShader63='specialized-packed-2';
const projectionSizes63=[32,64,128,256,512];
const projectionWidths63=[8,16,32];

function specializedProjection63(entry,shape,{size,width,accum,load,reduction},sequences=0){
 const {bits,k,add,sizes}=shape;
 const emit=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('\n');
 const lanes=width/load,depth=size/lanes;
 const component=i=>load===1?'':'.'+'xyzw'[i];
 const word=off=>load===1?`w[${off}]`:`packed[(${off})/${load}u]`;
 const code=j=>{
  const shift=(bits*4*j)%32,index=Math.floor(bits*4*j/32);
  const low=`(w${index}COMP>>${shift}u)`;
  const high=shift+bits*4>32?`|(w${index+1}COMP<<${32-shift}u)`:'';
  return `((${low}${high})&${(1<<(bits*4))-1}u)`;
 };
 const tree=(span,offset)=>span===size?`partial[tid+${offset}u]`:
  `(${tree(span*2,offset)}+${tree(span*2,offset+span)})`;
 const type=load===1?'u32':`vec${load}u`;
 const sumType=load===1?'f32':`vec${load}f`;
  const partial=depth===1?'':`var<workgroup> partial:array<${sumType},${size}>;`;
  const outputs=dst=>load===1?`a[${dst}]${add?'+=':'='}sum;`:
   emit(load,c=>`a[${dst}+${c}u]${add?'+=':'='}sum.${'xyzw'[c]};`);
  const depthReduction=sequentialRows=>depth===1?'':reduction==='register'?`
   partial[tid]=sum;workgroupBarrier();
   ${sequentialRows?`if(tid<${lanes}u){sum=${tree(lanes,0)};}workgroupBarrier();`:`if(tid>=${lanes}u){return;}sum=${tree(lanes,0)};`}
 `:`
  partial[tid]=sum;workgroupBarrier();
  for(var span=${size/2}u;span>=${lanes}u;span>>=1u){
   if(tid<span){partial[tid]+=partial[tid+span];}
   workgroupBarrier();
  }
   ${sequentialRows?`if(tid<${lanes}u){sum=partial[tid];}workgroupBarrier();`:`if(tid>=${lanes}u){return;}sum=partial[tid];`}
 `;
  const boundaries=sizes.slice(0,-1).map((_,i)=>sizes.slice(0,i+1).reduce((sum,n)=>sum+n,0));
  const state=row=>`p[1]*p[40u+group.y*${sequences}u+${row}u]`;
  const sums=row=>Array.from({length:accum},(_,i)=>`sum${i}_${row}`).join('+');
   const rowWrites=emit(sequences,row=>`
    {
     var sum=${sums(row)};
     ${depthReduction(true)}
     if(tid<${lanes}u&&group.y*${sequences}u+${row}u<p[0]){
      ${outputs(`dst+offset${row}`)}
    }
   }`);
 return `
 @group(0) @binding(0) var<storage,read> w:array<u32>;
 @group(0) @binding(1) var<storage,read_write> a:array<f32>;
 @group(0) @binding(2) var<storage,read> p:array<u32>;
 ${load===1?'':`@group(0) @binding(3) var<storage,read> packed:array<${type}>;`}
 ${partial}
 @compute @workgroup_size(${size})
 fn ${entry}(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) tid:u32){
  let ch=group.x*${width}u+(tid%${lanes}u)*${load}u;
  var base=p[7];var book=p[8];var dst=p[9]+ch;
  var c=ch;var n=${sizes[0]}u;
  ${boundaries.map((boundary,i)=>`if(ch>=${boundary}u){
   c=ch-${boundary}u;n=${sizes[i+1]}u;base=p[${13+6*i}];book=p[${14+6*i}];dst=p[${15+6*i}]+c;
  }`).reverse().join(' else ')}
  let tile=c/64u;let lane=c%64u;
  let sc=base+256u+tile*${k}u+lane;
  let data=base+256u+n*${k/64}u+tile*${k*bits*2}u+lane;
  let src=p[2];
   ${sequences?emit(sequences,row=>`let offset${row}=${state(row)};${emit(accum,i=>`var sum${i}_${row}=${sumType}(0.f);`)}`):emit(accum,i=>`var sum${i}=${sumType}(0.f);`)}
  for(var i=tid/${lanes}u*32u;i<${k}u;i+=${32*depth}u){
   let scales=${word('sc+(i/64u)*64u')}>>${type}((i%64u)/2u);
   ${emit(load,c=>`let s0${c}=bitcast<f32>(w[base+(scales${component(c)}&255u)]);
   let s1${c}=bitcast<f32>(w[base+((scales${component(c)}>>8u)&255u)]);`)}
   let off=data+(i/32u)*${bits*64}u;
   ${emit(bits,j=>`let w${j}=${word(`off+${j*64}u`)};`)}
   ${emit(8,j=>`{
    let b=src+i+${j*4}u;
     ${sequences?emit(sequences,row=>`let b${row}=b+offset${row};let x${row}=vec4f(a[b${row}],a[b${row}+1u],a[b${row}+2u],a[b${row}+3u]);`):'let x=vec4f(a[b],a[b+1u],a[b+2u],a[b+3u]);'}
    ${emit(load,c=>`{
     let idx=book+2u*${code(j).replaceAll('COMP',component(c))};
     let v=vec4f(unpack2x16float(w[idx]),unpack2x16float(w[idx+1u]))*s${j>>2}${c};
      ${sequences?emit(sequences,row=>`sum${j%accum}_${row}${component(c)}+=dot(v,x${row});`):`sum${j%accum}${component(c)}+=dot(v,x);`}
    }`)}
   }`)}
  }
   ${sequences?rowWrites:`var sum=${Array.from({length:accum},(_,i)=>`sum${i}`).join('+')};
    ${depthReduction(false)}
    ${outputs('dst')}`}
 }`;
}

TurboGPU.prototype.projectionShape63=function(kind){
 const spec=projectionKinds63[kind];
 const [,,k]=this.meta[spec.id];
 const sizes=this.meta.slice(spec.id,spec.id+spec.count).map(([, , ,n])=>n);
 return {...spec,k,sizes};
};

TurboGPU.prototype.projectionCandidate63=async function(kind,config){
 const {size,width,accum,load,reduction}=config;
 if(!projectionSizes63.includes(size)||size>this.info.max||!projectionWidths63.includes(width)||width>size||
    ![1,2,4].includes(accum)||![1,2,4].includes(load)||!['tree','register'].includes(reduction))throw Error('Unsupported projection configuration');
 const entry=`v63_${kind}_${size}_${width}_${accum}_${load}_${reduction}`;
 const shape=this.projectionShape63(kind);
 if(!this.pipes[entry]){
  // This stride is a multiple of four for every shipped block; do not bind a
  // vector view to an unaligned matrix if the packed format ever changes.
  for(let layer=0;layer<12;layer++)for(let i=0;i<shape.count;i++){
   const [,base,k,n]=this.meta[layer*7+shape.id+i];
   if(k!==shape.k||n!==shape.sizes[i]||(base/4)%load||n%64||k%64)throw Error('Unsupported packed matrix layout');
  }
  const module=this.d.createShaderModule({code:specializedProjection63(entry,shape,config)});
  const error=(await module.getCompilationInfo()).messages.find(m=>m.type==='error');
  if(error)throw Error(error.message);
  this.pipes[entry]=await this.d.createComputePipelineAsync({layout:this.pl,compute:{module,entryPoint:entry}});
 }
 return {entry,width,config};
};

TurboGPU.prototype.projectionKey63=function(){
 const shapes=Object.keys(projectionKinds63).map(kind=>[kind,this.projectionShape63(kind)]);
 return 'Turbo63/'+JSON.stringify({model:'SuperLite B mixed 3/4-bit v3',shader:projectionShader63,adapter:this.info,browser:navigator.userAgent,
  preference:document.getElementById('power').value,limits:this.adapterLimits63,shapes});
};

TurboGPU.prototype.restoreHybrid63=async function(){
 const key=this.projectionKey63()+'/'+this.choice.tag;
  if(this.hybridKey63===key)return;
  this.hybridKey63=key;
  this.hybrid=null;
 try{
  const saved=JSON.parse(localStorage.getItem(key));
  if(!saved||saved.baseline!==this.choice.tag)return;
  const configs=saved.configs;
  const entries=await Promise.all(Object.keys(projectionKinds63).filter(kind=>configs[kind]).map(async kind=>[kind,await this.projectionCandidate63(kind,configs[kind])]));
  this.hybrid=Object.fromEntries(entries);
 }catch{this.hybrid=null}
};

// Dispatch all twelve real matrices (or matrix groups) at one projection
// site. Give each layer disjoint outputs, so the microbenchmark has no
// artificial residual accumulation and can check every output element.
TurboGPU.prototype.projectionTrial63=async function(kind,choice,timestamp=false){
 const d=this.d,{id,k,sizes,add}=this.projectionShape63(kind);
 const columns=sizes.reduce((sum,n)=>sum+n,0);
 const count=12*columns;
 const bytes=count*4;
 if(!this.probe63){
  this.probe63=d.createBuffer({size:12*6144*4+16,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
  this.zeros63=new Float32Array(12*6144);
  this.input63=Float32Array.from({length:3072},(_,i)=>Math.sin(i*0.37)*0.8+Math.cos(i*0.071)*0.3);
 }
 const dst=3072;
 const params=this.params;
 for(let l=0;l<12;l++){
  let offset=dst+l*columns;
  const outputs=sizes.map(n=>{const address=offset;offset+=n;return address});
  const {args}=this.projectionParams(l*7+id,0,add,outputs);
  params.set([1,1,...args],64*l);
 }
 d.queue.writeBuffer(this.a,0,this.input63,0,k);
 d.queue.writeBuffer(this.a,dst*4,this.zeros63,0,count);
 d.queue.writeBuffer(this.p,0,params,0,12*64);
 const enc=d.createCommandEncoder();
 const query=timestamp&&this.query;
 const pass=enc.beginComputePass(query?{timestampWrites:{querySet:query,beginningOfPassWriteIndex:0,endOfPassWriteIndex:1}}:{});
 pass.setPipeline(this.pipes[this.projectionEntry(id,1,choice)]);
 for(let l=0;l<12;l++){
  pass.setBindGroup(0,this.bg,[l*256]);
  pass.dispatchWorkgroups(columns/(choice?.width||64));
 }
 pass.end();
 enc.copyBufferToBuffer(this.a,dst*4,this.probe63,0,bytes);
 if(query){enc.resolveQuerySet(query,0,2,this.res,0);enc.copyBufferToBuffer(this.res,0,this.probe63,bytes,16)}
 const start=performance.now();
 d.queue.submit([enc.finish()]);
 await this.probe63.mapAsync(GPUMapMode.READ);
 const wallMS=performance.now()-start;
 try{
  const range=this.probe63.getMappedRange();
  const values=new Float32Array(range,0,count).slice();
  const ts=query?new BigUint64Array(range,bytes,2):null;
  const gpuMS=ts&&ts[1]>=ts[0]&&ts[0]>0n?Number(ts[1]-ts[0])/1e6:null;
  if(this.failed||!values.every(Number.isFinite))throw Error(this.failed||'Non-finite projection output');
  return {values,wallMS,gpuMS};
 }finally{this.probe63.unmap()}
};

function distribution63(values){
 if(!values.length)return null;
 const sorted=[...values].sort((a,b)=>a-b);
 return {min:sorted[0],median:(sorted[(sorted.length-1)>>1]+sorted[sorted.length>>1])/2,max:sorted.at(-1)};
}

async function screenProjections63(backbone,check,log){
 const reports={},selected={};
 let closest=null;
 for(const kind of Object.keys(projectionKinds63)){
  const report=reports[kind]={shape:backbone.projectionShape63(kind),stages:[],selected:null};
  const baseline=backbone.choice;
  check();log('Profiling '+kind+' · '+baseline.label);
  await backbone.projectionTrial63(kind,baseline,true);
  await backbone.projectionTrial63(kind,baseline,true);
  const diagnostic=[];
  for(let i=0;i<6;i++){
   check();
   const {gpuMS,wallMS}=await backbone.projectionTrial63(kind,baseline,true);
   diagnostic.push({gpuMS,wallMS});
  }
  report.baselineDiagnostic={trials:diagnostic,gpu:distribution63(diagnostic.map(t=>t.gpuMS).filter(x=>x!=null)),wall:distribution63(diagnostic.map(t=>t.wallMS))};
  const reference=(await backbone.projectionTrial63(kind,baseline)).values;
  const sweep=async(name,configs)=>{
   const stage={name,trials:[]};report.stages.push(stage);
   const control={choice:baseline,config:null,samples:[],maxDelta:0,ok:true};
   const entries=[control];
   stage.trials.push(control);
   for(let i=0;i<2;i++)await backbone.projectionTrial63(kind,baseline);
   for(const config of configs){
    check();
    const trial={config,samples:[],maxDelta:0,ok:true};stage.trials.push(trial);
    try{
     trial.choice=await backbone.projectionCandidate63(kind,config);
     for(let i=0;i<2;i++){
      const {values}=await backbone.projectionTrial63(kind,trial.choice);
      for(let j=0;j<values.length;j++)trial.maxDelta=Math.max(trial.maxDelta,Math.abs(values[j]-reference[j]));
     }
     trial.ok=trial.maxDelta<=0.001;
     if(trial.ok)entries.push(trial);
    }catch(e){trial.ok=false;trial.error=e.message;if(backbone.failed)throw e}
   }
   // Rotate the candidate order. Only time a warmed sweep, with timestamps off.
   stage.order=[];
   for(let r=0;r<6;r++){
    const order=entries.map((_,i)=>entries[(i+r)%entries.length]);
    if(r%2)order.reverse();
    stage.order.push(order.map(trial=>stage.trials.indexOf(trial)));
    for(const trial of order){
     check();log(kind+' · '+name+' · '+(r+1)+'/6');
     trial.samples.push((await backbone.projectionTrial63(kind,trial.choice)).wallMS);
    }
   }
   for(const trial of entries){
    trial.wall=distribution63(trial.samples);
    trial.paired=distribution63(trial.samples.map((time,i)=>time-control.samples[i]));
   }
   if(backbone.query){
    for(let r=0;r<6;r++)for(const trial of r%2?[...entries].reverse():entries){
     check();
     const {gpuMS}=await backbone.projectionTrial63(kind,trial.choice,true);
     (trial.gpuSamples??=[]).push(gpuMS);
    }
    for(const trial of entries)trial.gpu=distribution63(trial.gpuSamples.filter(x=>x!=null));
   }
   const metric=entries.every(trial=>trial.gpu?.median>0)?'gpu':'wall';
   stage.rankingMetric=metric;
   return entries.slice(1).sort((a,b)=>a[metric].median-b[metric].median);
  };
  const shapes=projectionSizes63.filter(size=>size<=backbone.info.max).flatMap(size=>projectionWidths63.map(width=>({size,width,accum:1,load:1,reduction:'tree'})));
  const ranked=await sweep('workgroup and width',shapes);
  if(!ranked.length)continue;
  const bestShape=ranked[0].config;
  const variants=[bestShape,...[2,4].map(accum=>({...bestShape,accum})),...[2,4].map(load=>({...bestShape,load})),{...bestShape,reduction:'register'}];
  const finalists=await sweep('registers and packed loads',variants);
  const stage=report.stages.at(-1),metric=stage.rankingMetric,base=stage.trials[0][metric].median;
  const winner=finalists.find(trial=>trial[metric].median<base*.97&&(metric==='gpu'||trial.paired.median<-base*.03));
  if(winner){selected[kind]=winner.choice;report.selected=winner.config}
  const best=finalists[0];
  if(best){
   const ratio=best[metric].median/base;
   if(!closest||ratio<closest.ratio)closest={kind,choice:best.choice,ratio};
  }
 }
 // If every projection screen was inconclusive, measure its best lead once
 // end to end. It still has to clear the same application-level threshold.
 if(!Object.keys(selected).length&&closest){
  selected[closest.kind]=closest.choice;
  reports[closest.kind].exploratory=closest.choice.config;
 }
 return {reports,selected};
}
