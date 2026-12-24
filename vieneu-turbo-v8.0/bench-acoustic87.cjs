'use strict';
/* V8.7 standalone candidate tests and microbenchmark.
 * These candidates are not wired into synthesis; ONNX remains the reference.
 */
const fs = require('node:fs');
const path = require('node:path');
const root = __dirname;
const bytes = fs.readFileSync(path.join(root, 'acoustic87.wasm'));
const mod = new WebAssembly.Module(bytes);
const inst = new WebAssembly.Instance(mod, {});
const api = inst.exports;
const memory = api.memory;
let heap = ((api.__heap_base?.value ?? 65536) + 15) & ~15;
function median(a){const s=a.slice().sort((x,y)=>x-y);return s[(s.length-1)>>1];}
function spread(a){return Math.max(...a)-Math.min(...a);}
function rndAway(x){return Math.trunc(x+(x>=0?0.5:-0.5));}
function clamp(x,lo,hi){return x<lo?lo:x>hi?hi:x;}
function makeInput(n,seed=1){
  const a=new Float32Array(n);let s=seed>>>0;
  for(let i=0;i<n;i++){s=(Math.imul(s,1664525)+1013904223)>>>0;a[i]=Math.sin(i*0.017+s*1e-6)*1.3+Math.cos(i*0.005)*0.4;}
  return a;
}
function makeWeight(n){const a=new Float32Array(n);for(let i=0;i<n;i++)a[i]=0.75+0.5*Math.sin(i*0.011+0.3);return a;}
function referenceNormQuant(input,weight,eps=1e-6){
  let sum=0;for(const v of input)sum+=v*v;
  const rms=1/Math.sqrt(sum/input.length+eps);
  const out=new Float32Array(input.length);
  for(let i=0;i<input.length;i++)out[i]=input[i]*rms*weight[i];
  let mn=0,mx=0;for(const v of out){if(v<mn)mn=v;if(v>mx)mx=v;}
  const scale=Math.max((mx-mn)/255,1e-20),zero=clamp(rndAway(-mn/scale),0,255),bias=128-zero;
  const q=new Int8Array(input.length);
  for(let i=0;i<input.length;i++)q[i]=clamp(rndAway(out[i]/scale)+zero-128,-128,127);
  return {out,scale,zero,bias,q};
}
function referenceTopK(values,k){
  return Array.from(values,(_,i)=>i).sort((a,b)=>values[b]-values[a]||a-b).slice(0,k);
}
function alloc(size){const ptr=(heap+15)&~15;heap=ptr+size;if(heap>memory.buffer.byteLength)memory.grow(Math.ceil((heap-memory.buffer.byteLength)/65536));return ptr;}
const rows=[];
const errors=[];
// Fused norm/quant at real acoustic widths (768 and 3072) and 96/256/1024 for sweeps.
for(const n of [768,3072]){
  const input=makeInput(n,7+n),weight=makeWeight(n),ref=referenceNormQuant(input,weight);
  const inPtr=alloc(n*4),wPtr=alloc(n*4),normPtr=alloc(n*4),scPtr=alloc(4),zPtr=alloc(4),bPtr=alloc(4),qPtr=alloc(n);
  new Float32Array(memory.buffer,inPtr,n).set(input);new Float32Array(memory.buffer,wPtr,n).set(weight);
  api.fusedNormQuant(inPtr,wPtr,normPtr,scPtr,zPtr,bPtr,qPtr,n,1e-6);
  const norm=new Float32Array(memory.buffer,normPtr,n).slice(),q=Array.from(new Int8Array(memory.buffer,qPtr,n));
  const scale=new Float32Array(memory.buffer,scPtr,1)[0],zero=new Float32Array(memory.buffer,zPtr,1)[0],bias=new Float32Array(memory.buffer,bPtr,1)[0];
  let maxNormDiff=0,maxQDiff=0;for(let i=0;i<n;i++){maxNormDiff=Math.max(maxNormDiff,Math.abs(norm[i]-ref.out[i]));maxQDiff=Math.max(maxQDiff,Math.abs(q[i]-ref.q[i]));}
  const quantExact=maxQDiff===0;
  const exact=quantExact&&maxNormDiff===0&&scale===ref.scale&&zero===ref.zero&&bias===ref.bias;
  const times=[];for(let warm=0;warm<2;warm++)api.fusedNormQuant(inPtr,wPtr,normPtr,scPtr,zPtr,bPtr,qPtr,n,1e-6);
  for(let r=0;r<5;r++){
    const t0=performance.now();
    for(let k=0;k<200;k++)api.fusedNormQuant(inPtr,wPtr,normPtr,scPtr,zPtr,bPtr,qPtr,n,1e-6);
    times.push((performance.now()-t0)/200);
  }
  rows.push({op:'fusedNormQuant',n,matched:exact,quantExact,scale,referenceScale:ref.scale,zero,maxNormDiff,maxQDiff,medianMS:median(times),spreadMS:spread(times),reusedScratchPtr:api.scratchPtr(),scratchCalls:api.scratchCalls(),persistentBufferBytes:api.scratchFloats()*4});
}
// Persistent buffer reuse: same scratch address across repeated calls and different n.
{
  const ptr=api.scratchPtr(),calls0=api.scratchCalls();
  const input=alloc(768*4),weight=alloc(768*4),norm=alloc(768*4),scale=alloc(4),zero=alloc(4),bias=alloc(4),q=alloc(768);
  new Float32Array(memory.buffer,input,768).fill(0.25);
  new Float32Array(memory.buffer,weight,768).fill(1);
  for(let i=0;i<10;i++)api.fusedNormQuant(input,weight,norm,scale,zero,bias,q,768,1e-6);
  rows.push({op:'persistentBuffer',matched:ptr===api.scratchPtr()&&api.scratchCalls()-calls0===10,scratchPtr:ptr,scratchCallsDelta:api.scratchCalls()-calls0,bytes:api.scratchFloats()*4});
}
// Stable top-k on 1024 logits with deterministic ties.
for(const k of [25,32]){
  const n=1024,values=new Float32Array(n);
  for(let i=0;i<n;i++)values[i]=(i%37===0)?1.25:Math.sin(i*0.019)*3.5;
  const inputPtr=alloc(n*4),outPtr=alloc(k*4);
  new Float32Array(memory.buffer,inputPtr,n).set(values);
  const count=api.stableTopK(inputPtr,n,k,outPtr);
  const gotIds=Array.from(new Uint32Array(memory.buffer,outPtr,k)),refIds=referenceTopK(values,k);
  const matched=count===k&&JSON.stringify(gotIds)===JSON.stringify(refIds);
  if(!matched)errors.push(`stableTopK k=${k} mismatch`);
  const times=[];for(let warm=0;warm<2;warm++)api.stableTopK(inputPtr,n,k,outPtr);
  for(let r=0;r<5;r++){const t0=performance.now();for(let j=0;j<500;j++)api.stableTopK(inputPtr,n,k,outPtr);times.push((performance.now()-t0)/500);}
  rows.push({op:'stableTopK',n,k,matched,medianMS:median(times),spreadMS:spread(times),top:gotIds.slice(0,5)});
}
const report={format:'v87-acoustic-candidates-v1',timestamp:new Date().toISOString(),wasmBytes:bytes.length,note:'Standalone candidates; ONNX remains the acoustic numerical authority and fallback.',rows,errors,matchedCount:rows.filter(r=>r.matched).length,total:rows.length};
const outFile=process.env.V87_OUT?path.resolve(process.env.V87_OUT):path.join(root,'V8.7-Acoustic-Candidates.json');
fs.writeFileSync(outFile,JSON.stringify(report,null,2));
console.log(JSON.stringify({output:outFile,matched:report.matchedCount,total:report.total,errors:report.errors,rows:rows.map(r=>({op:r.op,n:r.n,k:r.k,matched:r.matched,medianMS:r.medianMS}))},null,2));
if(errors.length)process.exitCode=1;
