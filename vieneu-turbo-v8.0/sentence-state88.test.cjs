'use strict';
/* Real WASM probe: each sentence lane must own a distinct memory/instance. */
const assert=require('node:assert');
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),crypto=require('node:crypto');
const root=__dirname,repo=path.resolve(root,'..');
function payload(file){const s=fs.readFileSync(file,'utf8'),m='globalThis.PAYLOAD=',i=s.indexOf(m);if(i<0)throw Error('missing payload '+file);const outer=Function('return ('+s.slice(i+m.length).trim().replace(/;\s*$/,'')+')')();const raw=Buffer.from(outer[1],'base64');return{meta:outer[0],data:raw[0]===31&&raw[1]===139?zlib.gunzipSync(raw):raw}}
const heads=payload(path.join(repo,'Turbo-B-GPU-V6.1','heads.js'));
const mixed=payload(path.join(repo,'Turbo-B-GPU-V6.1','mixed.js'));
const wasm=fs.readFileSync(path.join(root,'cpu81.wasm'));
function lane(){const api=new WebAssembly.Instance(new WebAssembly.Module(wasm),{env:{powf:Math.pow,expf:Math.exp,cosf:Math.cos,sinf:Math.sin}}).exports;const hp=api.__heap_base.value,out=hp+heads.data.length,weights=out+4096,need=weights+mixed.data.length-api.memory.buffer.byteLength;if(need>0)api.memory.grow(Math.ceil(need/65536));new Uint8Array(api.memory.buffer,hp,heads.data.length).set(heads.data);new Uint8Array(api.memory.buffer,weights,mixed.data.length).set(mixed.data);const ptr=api.setup(weights,4);new Uint32Array(api.memory.buffer,ptr,336).set(mixed.meta.flat());api.prepare(1);return{api,weights}}
function forward(s,input,pos){new Float32Array(s.api.memory.buffer,s.api.input(),input.length).set(input);return new Float32Array(s.api.memory.buffer,s.api.forward(input.length/768,pos),768).slice()}
const a=lane(),b=lane();
assert.notStrictEqual(a.api,b.api);assert.notStrictEqual(a.api.memory,b.api.memory);
const input=Float32Array.from({length:2*768},(_,i)=>Math.sin(i*.013)*.2);
const ya=forward(a,input,0),yb=forward(b,input,0);
assert.deepEqual(Buffer.from(ya.buffer),Buffer.from(yb.buffer),'independent lanes must match reference');
// Corrupt only lane A's activations, then lane B must still produce original.
new Float32Array(a.api.memory.buffer,a.api.input(),input.length).fill(99);
const yb2=forward(b,input,0);assert.deepEqual(Buffer.from(yb.buffer),Buffer.from(yb2.buffer));
const hash=x=>crypto.createHash('sha256').update(Buffer.from(x.buffer)).digest('hex');
const report={format:'v88-real-wasm-backbone-isolation-v1',independentInstances:a.api!==b.api,independentMemories:a.api.memory!==b.api.memory,matchingForward:hash(ya)===hash(yb),otherLaneUnaffected:hash(yb)===hash(yb2),outputSHA256:hash(ya)};
fs.writeFileSync(path.join(root,'V8.8-Backbone-State-Probe.json'),JSON.stringify(report,null,2));
console.log(JSON.stringify(report));
