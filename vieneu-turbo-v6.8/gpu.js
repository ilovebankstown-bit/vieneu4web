// Reorder 32-bit words in blocks of 64 output channels, once per GPU upload.
// A wave then reads adjacent words. The packed indices and FP16 books are unchanged.
function tileForGPU(meta,weights){
 const data=new Uint32Array(weights.buffer,weights.byteOffset,weights.byteLength/4);
 const tile=new Uint32Array(64*384);
 function stripe(start,n,cols){
  for(let base=start;base<start+n*cols;base+=64*cols){
   for(let row=0;row<64;row++)
    for(let j=0;j<cols;j++)tile[j*64+row]=data[base+row*cols+j];
   data.set(tile.subarray(0,cols*64),base)
  }
 }
 meta.forEach(([,base,k,n],id)=>{
  const scales=base/4+256;
  stripe(scales,n,k/64);
  stripe(scales+n*k/64,n,k*(id%7>=4?3:4)/32)
 })
}
// Build fixed-width variants to avoid dynamic indexing, per-vector format
// branches and masked prompt loops during the single-row generation steps.
function projectionSource(bits,rows,groupSize=64,width=64,tag="",sub=false){
 const emit=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('\n');
 const code=j=>{
  const shift=(bits*4*j)%32,word=Math.floor(bits*4*j/32);
  let v='(w'+word+'>>'+shift+'u)';
  if(shift+bits*4>32)v='('+v+'|(w'+(word+1)+'<<'+(32-shift)+'u))';
  return '('+v+'&'+((1<<(bits*4))-1)+'u)'
 };
 return `
@compute @workgroup_size(${groupSize})
fn project${bits}x${rows}${tag}(${sub?'@builtin(subgroup_invocation_id) sid:u32,':''}@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) tid:u32){
 let r=group.y*${rows}u;
 let k=p[3];let ch=group.x*${width}u+tid%${width}u;let lane=ch%64u;
 var m=5u;
 if(ch>=p[5]){m=11u;}
 if(ch>=p[11]){m=17u;}
 let c=ch-p[m+1u];let n=p[m]-p[m+1u];
 let base=p[m+2u];let book=p[m+3u];let dst=p[m+4u]+c+r*n;
 let src=p[2]+r*k;
 let scale0=base+256u;
 let sc=scale0+(c/64u)*k+lane;
 let data=scale0+n*k/64u+(c/64u)*k*${bits*2}u+lane;
 ${emit(rows,h=>'var sum'+h+'=0.f;')}
 for(var i=tid/${width}u*32u;i<k;i+=${32*groupSize/width}u){
  let scales=w[sc+(i/64u)*64u]>>((i%64u)/2u);
  let s0=bitcast<f32>(w[base+(scales&255u)]);
  let s1=bitcast<f32>(w[base+((scales>>8u)&255u)]);
  let off=data+(i/32u)*${bits*64}u;
  ${emit(bits,j=>'let w'+j+'=w[off+'+(j*64)+'u];')}
  ${emit(8,j=>`{
   let idx=book+2u*${code(j)};
   let v=vec4f(unpack2x16float(w[idx]),unpack2x16float(w[idx+1u]))*s${j>>2};
    ${emit(rows,h=>`${rows>4?`if(r+${h}u<p[0])`:''}{let b=src+i+${j*4}u+${h}u*k;sum${h}+=dot(v,vec4f(a[b],a[b+1u],a[b+2u],a[b+3u]));}`)}
  }`)}
 }
  ${sub?`
 let part=subgroupAdd(sum0);
 partial[tid]=select(0.f,part,sid==0u);
 workgroupBarrier();
 if(tid!=0u){return;}
 sum0=0.f;
 for(var j=0u;j<${groupSize}u;j++){sum0+=partial[j];}
  `:groupSize>width?`
  ${emit(rows,h=>`partial[${h*groupSize}u+tid]=sum${h};`)}
 workgroupBarrier();
 for(var span=${groupSize/2}u;span>=${width}u;span=span>>1u){
   if(tid<span){${emit(rows,h=>`partial[${h*groupSize}u+tid]+=partial[${h*groupSize}u+tid+span];`)}}
  workgroupBarrier();
 }
 if(tid>=${width}u){return;}
  ${emit(rows,h=>`sum${h}=partial[${h*groupSize}u+tid];`)}
  `:''}
 ${emit(rows,h=>`if(r+${h}u<p[0]){let out=dst+n*${h}u;if(p[4]!=0u){a[out]+=sum${h};}else{a[out]=sum${h};}}`)}
}`
}
// Turbo packed backbone. Weight offsets are in bytes; state offsets in floats.
const shaderText=`
@group(0) @binding(0) var<storage,read> w:array<u32>;
@group(0) @binding(1) var<storage,read_write> a:array<f32>;
@group(0) @binding(2) var<storage,read> p:array<u32>;

${projectionSource(3,1)}
${projectionSource(4,1)}
${projectionSource(3,4)}
${projectionSource(4,4)}
var<workgroup> sharedSum:array<f32,64>;
fn reduce(i:u32,v:f32)->f32{
 sharedSum[i]=v;workgroupBarrier();
 for(var s=32u;s>0u;s=s/2u){
  if(i<s){sharedSum[i]+=sharedSum[i+s];}
  workgroupBarrier();
 }
 return sharedSum[0];
}
@compute @workgroup_size(64)
fn norm(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){
 let x=p[2]+g.x*768u;let y=p[3]+g.x*768u;
 var sum=0.f;
 for(var j=i;j<768u;j+=64u){let v=a[x+j];sum+=v*v;}
 let f=inverseSqrt(reduce(i,sum)/768.0+1e-6);
 for(var j=i;j<768u;j+=64u){a[y+j]=a[x+j]*f*bitcast<f32>(w[p[4]+j]);}
}
@compute @workgroup_size(64)
fn rotate(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){
 let row=g.x/16u;let pos=p[1]+row;let h=g.x%16u;
 let q=h<12u;
 let b=select(p[3]+row*256u+(h-12u)*64u,p[2]+row*768u+h*64u,q);
 let v=a[b+i];let f=inverseSqrt(reduce(i,v*v)/64.0+1e-6);
 let val=v*f*bitcast<f32>(w[p[4]+select(64u,0u,q)+i]);
 workgroupBarrier();sharedSum[i]=val;workgroupBarrier();
 let angle=f32(pos)*pow(10000.0,-f32(i%32u)/32.0);
 let res=val*cos(angle)+select(-1.0,1.0,i>=32u)*sharedSum[(i+32u)%64u]*sin(angle);
 if(q){a[b+i]=res;}else{
  let j=(h-12u)*64u+i;
  a[p[5]+pos*256u+j]=res;
  a[p[6]+pos*256u+j]=a[p[7]+row*256u+j];
 }
}
var<workgroup> logits:array<f32,1024>;
@compute @workgroup_size(64)
fn attention(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){
 let row=g.x/12u;let pos=row+p[1];let h=g.x%12u;let off=h/3u*64u;
 let q=p[2]+g.x*64u;
 var peak=-1e30f;
 for(var t=i;t<=pos;t+=64u){
  var sum=0.f;let k=p[4]+256u*t+off;
  for(var j=0u;j<64u;j++){sum+=a[q+j]*a[k+j];}
  logits[t]=sum*0.125;peak=max(peak,logits[t]);
 }
 sharedSum[i]=peak;workgroupBarrier();
 for(var s=32u;s>0u;s=s/2u){
  if(i<s){sharedSum[i]=max(sharedSum[i],sharedSum[i+s]);}
  workgroupBarrier();
 }
 let top=sharedSum[0];workgroupBarrier();
 var u=0.f;
 for(var t=i;t<=pos;t+=64u){let v=exp(logits[t]-top);logits[t]=v;u+=v;}
 let denom=reduce(i,u);
 var acc=0.f;
 for(var t=0u;t<=pos;t++){acc+=logits[t]*a[p[5]+t*256u+off+i];}
 a[p[3]+g.x*64u+i]=acc/denom;
}
@compute @workgroup_size(64)
 fn swish(@builtin(global_invocation_id) g:vec3u){
  let x=a[p[2]+g.x];a[p[2]+g.x]=x/(1.+exp(-x))*a[p[3]+g.x];
 }`;

// Keep the sequential dot-product sum and softmax reductions. Cache one
// query head in workgroup memory and unroll its inner loop by four.
function prefillAttention68(source){
 const start=source.indexOf('fn attention(');
 const end=source.indexOf('@compute',start);
 const attention=source.slice(start,end)
  .replace('fn attention(','fn attentionPrefill68(')
  .replace('let q=p[2]+g.x*64u;','query68[i]=a[p[2]+g.x*64u+i];workgroupBarrier();')
  .replace('for(var j=0u;j<64u;j++){sum+=a[q+j]*a[k+j];}',`for(var j=0u;j<64u;j+=4u){
   sum+=query68[j]*a[k+j];
   sum+=query68[j+1u]*a[k+j+1u];
   sum+=query68[j+2u]*a[k+j+2u];
   sum+=query68[j+3u]*a[k+j+3u];
  }`);
 return `${source}\nvar<workgroup> query68:array<f32,64>;\n@compute @workgroup_size(64)\n${attention}`;
}

 class TurboGPU{
 async init(meta,weights,bits){
  const ad=await navigator.gpu?.requestAdapter(document.querySelector('#power')?.value?{powerPreference:document.querySelector('#power').value}:{});
  if(!ad)throw Error('WebGPU unavailable. Try Packed CPU.');
  this.label=[ad.info?.vendor,ad.info?.architecture].filter(Boolean).join(' ');
   const max=Math.min(512,ad.limits.maxComputeInvocationsPerWorkgroup,ad.limits.maxComputeWorkgroupSizeX);
   this.info={vendor:ad.info?.vendor,architecture:ad.info?.architecture,description:ad.info?.description,subgroup:ad.info?.subgroupMaxSize,max,software:ad.info?.isFallbackAdapter};
   this.adapterLimits63=Object.fromEntries(['maxComputeWorkgroupSizeX','maxComputeInvocationsPerWorkgroup',
    'maxComputeWorkgroupStorageSize','maxStorageBufferBindingSize','maxStorageBuffersPerShaderStage'].map(key=>[key,ad.limits[key]]));
  this.key='TurboV3.1/'+JSON.stringify(this.info)+'/'+navigator.userAgent;
  const d=this.d=await ad.requestDevice({requiredFeatures:['timestamp-query','subgroups'].filter(f=>ad.features.has(f)),requiredLimits:{maxComputeInvocationsPerWorkgroup:max,maxComputeWorkgroupSizeX:max}});
  if(d.features.has('timestamp-query')){
   this.query=d.createQuerySet({type:'timestamp',count:2});
   this.res=d.createBuffer({size:256,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
  }
  this.meta=meta;this.bits=bits;
  d.lost.then(()=>this.failed='GPU device lost');
  d.onuncapturederror=e=>{this.failed=e.error.message;console.error(this.failed)};
  const mod=d.createShaderModule({code:shaderText});
  const errors=(await mod.getCompilationInfo()).messages.filter(x=>x.type==='error');
  if(errors.length)throw Error(errors.map(e=>e.lineNum+' '+e.message).join(' '));
   const layout=d.createBindGroupLayout({entries:[0,1,2,3].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:binding===1?'storage':'read-only-storage',hasDynamicOffset:binding===2}}))});
  const pl=d.createPipelineLayout({bindGroupLayouts:[layout]});this.pl=pl;this.pipes={};
  await Promise.all(['norm','project3x1','project4x1','project3x4','project4x4','attention','rotate','swish'].map(async entryPoint=>this.pipes[entryPoint]=await d.createComputePipelineAsync({layout:pl,compute:{module:mod,entryPoint}})));
  const buffer=(size,extra=0)=>d.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|extra});
  this.extraBytes=0;
  this.savedKey='Turbo58/'+this.key+'/'+document.getElementById('power').value;
   const w=buffer(weights.length),a=this.a=buffer(52*1024*1024,GPUBufferUsage.COPY_SRC),p=this.p=buffer(8*32768);
  this.read=d.createBuffer({size:3088,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
  tileForGPU(meta,weights);
  d.queue.writeBuffer(w,0,weights);
  this.params=new Uint32Array(128*64);
   this.bg=d.createBindGroup({layout,entries:[w,a,p,w].map((buffer,binding)=>({binding,resource:{buffer,size:binding===2?256:buffer.size}}))});
 }
 async tune(log,stop=()=>false,force=false){
  const base={label:'V1 serial',width:64,tag:'',times:[],delta:0};
  const list=[base],notes=[],d=this.d;
  this.choice=base;
  const amd=this.info.vendor==='amd',nv=this.info.vendor==='nvidia';
  const groups=amd?[[32,8],[64,8],[64,16],[128,16],[128,4],[256,8]]:
   nv?[[128,8],[256,8],[128,4],[256,16],[256,4],[512,16],[512,8]]:[[32,8],[64,8],[128,8],[256,8],[128,16]];
  groups.push([-(this.info.subgroup===64?64:32),1]);
  let cached;
  try{if(!force)cached=JSON.parse(localStorage.getItem(this.key))}catch{}
  if(cached&&Date.now()-cached.at>604800000)cached=null;
  for(const [size,width] of groups){
   if(stop())throw Error('Comparison stopped.');
   const sub=size<0,group=Math.abs(size);if(group>this.info.max)continue;
   const tag=sub?'sub':'r'+size+'w'+width,label=sub?'Subgroup '+group:'Shared '+size+' / '+width;
   if(cached&&tag!==cached.choice)continue;
   if(sub&&!d.features.has('subgroups')){notes.push('Subgroups unavailable');continue}
   log('Compiling '+label);
   try{
    const src=(sub?'enable subgroups;\n':'')+shaderText.slice(0,shaderText.indexOf('@compute'))+
     'var<workgroup> partial:array<f32,'+group+'>;\n'+[3,4].map(bits=>projectionSource(bits,1,group,width,tag,sub)).join('\n');
    const module=d.createShaderModule({code:src});
    const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');
    if(errors.length)throw Error(errors[0].message);
    for(const b of [3,4]){
     const entryPoint='project'+b+'x1'+tag;
     this.pipes[entryPoint]=await d.createComputePipelineAsync({layout:this.pl,compute:{module,entryPoint}})
    }
    list.push({label,tag,width,times:[],delta:0})
   }catch(e){notes.push(label+' skipped · '+e.message.slice(0,100))}
  }
  if(cached&&list.some(o=>o.tag===cached.choice)){
   this.choice=list.find(o=>o.tag===cached.choice);this.stats=cached;return 'Cached · '+cached.report
  }
  for(const o of list)o.gpu=[];
  // All candidates see identical positions and a fixed V1 cache prefix.
  // Rewriting the same position does not read any subsequent KV slots.
  for(let step=0;step<6;step++){
   const input=embedding(1+step).slice();
   let ref;
   for(const opt of [base,...(step%2?list.slice(1).reverse():list.slice(1))]){
    if(stop()){this.choice=base;throw Error('Comparison stopped.')}
    this.choice=opt;
    log(opt.label+' · '+(step?'trial '+step+' / 5':'warm-up'));
    const start=performance.now(),y=await this.run(input,step),dt=performance.now()-start;
    if(step){opt.times.push(dt);if(this.gpuMS!=null)opt.gpu.push(this.gpuMS)}
    if(opt===base)ref=y;
    for(let i=0;i<768;i++)opt.delta=Math.max(opt.delta,Math.abs(y[i]-ref[i]))
   }
   this.choice=base;await this.run(input,step)
  }
  for(const o of list)o.ms=o.times.slice().sort((a,b)=>a-b)[2];
  const best=list.filter(o=>o.delta<=0.001).sort((a,b)=>a.ms-b.ms)[0];
  this.choice=best.ms<base.ms*.97?best:base;
  this.report=[this.label||'WebGPU','Selected '+this.choice.label,...list.map(o=>o.label+' · '+o.ms.toFixed(2)+' ms · GPU '+(o.gpu.length?o.gpu.slice().sort((a,b)=>a-b)[o.gpu.length>>1].toFixed(2):'n/a')+' · '+(base.ms/o.ms).toFixed(2)+'× · Δ '+o.delta.toExponential(1)+(o.delta>.001?' · excluded':'')),...notes].join('\n');
  this.stats={at:Date.now(),choice:this.choice.tag,variants:list,notes,report:this.report};
  try{if(!document.hidden)localStorage.setItem(this.key,JSON.stringify(this.stats))}catch{}
  return this.report
 }
 async restorePacked(){
  let saved;
  try{saved=JSON.parse(localStorage.getItem(this.savedKey))}catch{}
  const tag=saved?.tag||'';
  const valid=saved&&Date.now()-saved.at<604800000&&saved.baseline===this.choice?.tag;
   const m=valid&&/^bench(32|64|128|256|512)w(4|8|16)h$/.exec(tag);
  this.baseline57=this.choice;
  if(valid&&tag===this.choice.tag){this.selectionSource='saved baseline';return}
  if(m||this.info.vendor==='amd'&&this.info.architecture==='gcn-4'){
   try{this.choice=await this.candidate(m?+m[1]:64,m?+m[2]:16,false);this.selectionSource=m?'saved':'AMD GCN4 preset'}catch{this.choice=this.baseline57}
  }
 }
  async candidate(size,width,expanded){
  if(expanded)throw Error('Packed weights only');
  if(size>this.info.max)throw Error('Workgroup too large');
  const tag='bench'+size+'w'+width+(expanded?'f':'h');
  if(!this.pipes['project4x1'+tag]){
   const source=[3,4].map(bits=>{
    let x=projectionSource(bits,1,size,width,tag);
    if(expanded)x=x.replaceAll('book+2u*','book+4u*').replaceAll('vec4f(unpack2x16float(w[idx]),unpack2x16float(w[idx+1u]))','vec4f(bitcast<f32>(w[idx]),bitcast<f32>(w[idx+1u]),bitcast<f32>(w[idx+2u]),bitcast<f32>(w[idx+3u]))');
    return x
   }).join('\n');
   const module=this.d.createShaderModule({code:shaderText.slice(0,shaderText.indexOf('@compute'))+'var<workgroup> partial:array<f32,'+size+'>;\n'+source});
   const error=(await module.getCompilationInfo()).messages.find(m=>m.type==='error');if(error)throw Error(error.message);
   for(const b of [3,4]){const entryPoint='project'+b+'x1'+tag;this.pipes[entryPoint]=await this.d.createComputePipelineAsync({layout:this.pl,compute:{module,entryPoint}})}
  }
   return {tag,width,expanded,label:(expanded?'Cached':'Packed')+' '+size+' / '+width}
  }
  async projectionWidths(){
   const match=/^(?:bench|r)(\d+)w(\d+)/.exec(this.choice?.tag||'');
   const subgroup=this.choice.tag==='sub';
   const size=match?Number(match[1]):subgroup&&this.info.subgroup!==64?32:64;
   const width=this.choice.width;
   const choices=[this.choice],skipped=[];
   // Keep the workgroup size and all prompt kernels fixed. Change only the
   // number of output channels per group in the single-row projections.
   for(const candidateWidth of [8,16,32]){
    if(candidateWidth===width||candidateWidth>size)continue;
    try{choices.push(await this.candidate(size,candidateWidth,false))}
    catch(e){skipped.push({size,width:candidateWidth,error:e.message})}
   }
   return {choices,skipped}
  }
  encode(input,start,enc,resident=false,slot=0,clock61=null,computePass=null){
   if(this.failed)throw Error(this.failed);
   if(input)this.prefix64=null;
  const rows=input?input.length/768:1,d=this.d;
  if(rows>512||rows+start>1024)throw Error('Shorten the sentence');
  const pass=computePass||enc.beginComputePass(clock61??(!resident&&this.query?{timestampWrites:{querySet:this.query,beginningOfPassWriteIndex:0,endOfPassWriteIndex:1}}:{})),params=this.params;
  let j=0;
  const job=(name,count,...args)=>{
   params.set([rows,start,...args],64*j);pass.setPipeline(this.pipes[name]);
   pass.setBindGroup(0,this.bg,[32768*slot+256*j++]);pass.dispatchWorkgroups(count,name.startsWith("project")?Math.ceil(rows/tile):1)
  };
   const prefill=rows>1?this.prefill64:null;
   const tile=rows===1?1:prefill?.rows||4;
  // One dispatch for Q/K/V or gate/up. Fuse each residual into its projection.
   const mat=(kind,id,source,add,...dest)=>{
     const opt=tile===1?((start>0&&this.hybrid?.[kind])||this.choice):prefill;
    const {end,args}=this.projectionParams(id,source,add,dest);
    job(this.projectionEntry(id,tile,opt),end/(opt?.width||64),...args)
  };
  const u=512*768,x=0,z=u,q=u*2,k=u*3,v=u*4,o=u*5,g=u*7,b=u*11;
  for(let l=0;l<12;l++){
   const m=l*7,w=l*1664,ck=15*u+l*524288,cv=ck+262144;
    job('norm',rows,x,z,w+128);mat('qkv',m,z,0,q,k,v);
    job('rotate',rows*16,q,k,w,ck,cv,v);job(rows>1&&this.attention68?'attentionPrefill68':'attention',rows*12,q,o,ck,cv);
    mat('attentionOut',m+3,o,1,x);job('norm',rows,x,z,w+896);
    mat('gateUp',m+4,z,0,g,b);job('swish',rows*48,g,b);mat('down',m+6,g,1,x);
  }
  job('norm',1,(rows-1)*768,z,19968);
  if(!computePass)pass.end();
  if(input)d.queue.writeBuffer(this.a,0,input);d.queue.writeBuffer(this.p,32768*slot,params,0,j*64);
   return z*4;
  }
  projectionParams(id,source,add,dest){
   let end=0;
   const args=[source,this.meta[id][2],add];
   for(let j=0;j<3;j++){
    if(j>=dest.length){args.push(0xffffffff,0,0,0,0,0);continue}
    const [book,base,,n]=this.meta[id+j];
    args.push(end+n,end,base/4,book/4,dest[j],0);end+=n;
   }
   return {end,args};
  }
  projectionEntry(id,tile,choice){
   return choice?.entry||'project'+(id%7>=4?3:4)+'x'+tile+(choice?.tag||'');
  }
  async preparePrefill64(rows,size,width){
   if(size>this.info.max||rows*size*4>this.d.limits.maxComputeWorkgroupStorageSize)throw Error('Unsupported prefill workgroup');
   const tag=`pre${rows}s${size}w${width}`;
   if(!this.pipes['project4x'+rows+tag]){
    const code=shaderText.slice(0,shaderText.indexOf('@compute'))+
     `var<workgroup> partial:array<f32,${rows*size}>;\n`+[3,4].map(bits=>projectionSource(bits,rows,size,width,tag)).join('\n');
    const module=this.d.createShaderModule({code});
    const error=(await module.getCompilationInfo()).messages.find(m=>m.type==='error');
    if(error)throw Error(error.message);
    const entries=await Promise.all([3,4].map(async bits=>{
     const entryPoint='project'+bits+'x'+rows+tag;
     return [entryPoint,await this.d.createComputePipelineAsync({layout:this.pl,compute:{module,entryPoint}})];
    }));
    Object.assign(this.pipes,Object.fromEntries(entries));
   }
   return {rows,size,width,tag};
  }
  async prepareAttention68(){
   if(this.pipes.attentionPrefill68)return;
   const module=this.d.createShaderModule({code:prefillAttention68(shaderText)});
   const error=(await module.getCompilationInfo()).messages.find(m=>m.type==='error');
   if(error)throw Error(error.message);
   this.pipes.attentionPrefill68=await this.d.createComputePipelineAsync({layout:this.pl,compute:{module,entryPoint:'attentionPrefill68'}});
  }
 async run(input,start){
  const d=this.d,enc=d.createCommandEncoder(),offset=this.encode(input,start,enc);
  enc.copyBufferToBuffer(this.a,offset,this.read,0,3072);
  if(this.query){enc.resolveQuerySet(this.query,0,2,this.res,0);enc.copyBufferToBuffer(this.res,0,this.read,3072,16)}
  const submitted=performance.now();
  d.queue.submit([enc.finish()]);
  await this.read.mapAsync(GPUMapMode.READ);
  const mapped=performance.now(),range=this.read.getMappedRange();
  const y=new Float32Array(range.slice(0,3072));
  const t=new BigUint64Array(range,3072,2);
  this.gpuMS=this.query&&t[1]>t[0]?Number(t[1]-t[0])/1e6:null;
  this.read.unmap();this.io={submitThroughMap:mapped-submitted,hostRead:performance.now()-mapped};
  if(this.failed||!y.every(Number.isFinite))throw Error(this.failed||'GPU output invalid');
  return y
 }
 close(){this.d?.destroy()}
}
