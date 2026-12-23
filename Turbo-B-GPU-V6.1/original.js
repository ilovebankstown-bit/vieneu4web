// Turbo packed backbone. Weight offsets are in bytes; state offsets in floats.
const originalText=`
@group(0) @binding(0) var<storage,read> w:array<u32>;
@group(0) @binding(1) var<storage,read_write> a:array<f32>;
@group(0) @binding(2) var<storage,read> p:array<u32>;
fn readByte(pos:u32)->u32{return (w[pos/4u]>>((pos%4u)*8u))&255u;}
fn weight(idx:u32)->vec4f{
 let j=p[6]/4u+2u*idx;
 return vec4f(unpack2x16float(w[j]),unpack2x16float(w[j+1]));
}
@compute @workgroup_size(64)
fn projection(@builtin(global_invocation_id) gid:vec3u){
 let rows=p[0];let k=p[4];let n=p[5];let base=p[7];let bits=p[8];
 let ch=gid.x%n;let r=gid.x/n*4u;if(r>=rows){return;}
 let scales=base+1024u;let ids=scales+k*n/16u;
 var y=vec4f(0);
 for(var i=0u;i<k;i+=16u){
  let u=ch*k+i;
  let s=bitcast<f32>(w[base/4u+readByte(scales+u/16u)]);
  for(var l=0u;l<16u;l+=8u){
   let off=ids+(u+l)/8u*bits;
   var pair=0u;
   if(bits==4u){pair=w[off/4u];}else{pair=readByte(off)|(readByte(off+1u)<<8u)|(readByte(off+2u)<<16u);}
   for(var j=0u;j<2u;j++){
    let code=(pair>>(bits*4u*j))&select(4095u,65535u,bits==4u);
    let v=weight(code)*s;
    for(var m=0u;m<4u;m++){
     if(r+m<rows){
      let b=p[2]+(r+m)*k+i+l+4u*j;
      y[m]+=dot(v,vec4f(a[b],a[b+1],a[b+2],a[b+3]));
     }
    }
   }
  }
 }
 for(var j=0u;j<4u;j++){if(r+j<rows){a[p[3]+(r+j)*n+ch]=y[j];}}
}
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
fn residual(@builtin(global_invocation_id) g:vec3u){
 a[p[2]+g.x]+=a[p[3]+g.x];
}
@compute @workgroup_size(64)
fn swish(@builtin(global_invocation_id) g:vec3u){
 let x=a[p[2]+g.x];a[p[2]+g.x]=x/(1.+exp(-x))*a[p[3]+g.x];
}`;
class OriginalGPU{
 async init(meta,weights,bits){
  const ad=await navigator.gpu?.requestAdapter();
  if(!ad)throw Error('WebGPU unavailable. Try Packed CPU.');
  this.label=[ad.info?.vendor,ad.info?.architecture].filter(Boolean).join(' ');
  const d=this.d=await ad.requestDevice();
  this.meta=meta;this.bits=bits;
  d.lost.then(()=>this.failed='GPU device lost');
  d.onuncapturederror=e=>{this.failed=e.error.message;console.error(this.failed)};
  const mod=d.createShaderModule({code:originalText});
  const errors=(await mod.getCompilationInfo()).messages.filter(x=>x.type==='error');
  if(errors.length)throw Error(errors.map(e=>e.lineNum+' '+e.message).join(' '));
  const layout=d.createBindGroupLayout({entries:[0,1,2].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:binding===1?'storage':'read-only-storage',hasDynamicOffset:binding===2}}))});
  const pl=d.createPipelineLayout({bindGroupLayouts:[layout]});this.pipes={};
  await Promise.all(['norm','projection','attention','rotate','residual','swish'].map(async entryPoint=>this.pipes[entryPoint]=await d.createComputePipelineAsync({layout:pl,compute:{module:mod,entryPoint}})));
  const buffer=(size,extra=0)=>d.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|extra});
  const w=buffer(weights.length),a=this.a=buffer(52*1024*1024,GPUBufferUsage.COPY_SRC),p=this.p=buffer(256*256);
  this.read=d.createBuffer({size:3072,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
  d.queue.writeBuffer(w,0,weights);
  this.bg=d.createBindGroup({layout,entries:[w,a,p].map((buffer,binding)=>({binding,resource:{buffer,size:binding===2?256:buffer.size}}))});
 }
 async run(input,start){
  if(this.failed)throw Error(this.failed);
  const rows=input.length/768,d=this.d;
  if(rows>512||rows+start>1024)throw Error('Shorten the sentence');
  const enc=d.createCommandEncoder(),pass=enc.beginComputePass(),params=new Uint32Array(256*64);
  let j=0;
  const job=(name,count,...args)=>{
   params.set([rows,start,...args],64*j);pass.setPipeline(this.pipes[name]);
   pass.setBindGroup(0,this.bg,[256*j++]);pass.dispatchWorkgroups(count)
  };
  const mat=(id,x,y)=>{
   const [book,base,k,n]=this.meta[id];job('projection',Math.ceil(rows/4)*n/64,x,y,k,n,book,base,id%7>=4?3:4)
  };
  const u=512*768,x=0,z=u,q=u*2,k=u*3,v=u*4,o=u*5,t=u*6,g=u*7,b=u*11;
  for(let l=0;l<12;l++){
   const m=l*7,w=l*1664,ck=15*u+l*524288,cv=ck+262144;
   job('norm',rows,x,z,w+128);mat(m,z,q);mat(m+1,z,k);mat(m+2,z,v);
   job('rotate',rows*16,q,k,w,ck,cv,v);job('attention',rows*12,q,o,ck,cv);
   mat(m+3,o,t);job('residual',rows*12,x,t);job('norm',rows,x,z,w+896);
   mat(m+4,z,g);mat(m+5,z,b);job('swish',rows*48,g,b);mat(m+6,g,t);job('residual',rows*12,x,t);
  }
  job('norm',1,(rows-1)*768,z,19968);
  pass.end();enc.copyBufferToBuffer(this.a,z*4,this.read,0,3072);
  d.queue.writeBuffer(this.a,0,input);d.queue.writeBuffer(this.p,0,params);d.queue.submit([enc.finish()]);
  await this.read.mapAsync(GPUMapMode.READ);
  const y=new Float32Array(this.read.getMappedRange().slice(0));this.read.unmap();
  if(this.failed||!y.every(Number.isFinite))throw Error(this.failed||'GPU output invalid');
  return y
 }
 close(){this.d?.destroy()}
}
