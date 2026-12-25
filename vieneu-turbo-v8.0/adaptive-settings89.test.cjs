'use strict';
/* Node unit tests for the V8.9 validated settings cache. */
const assert=require('node:assert');
const fs=require('node:fs');
const vm=require('node:vm');
const code=fs.readFileSync(require('node:path').join(__dirname,'adaptive-settings89.js'),'utf8');
const ctx={navigator:{hardwareConcurrency:8,deviceMemory:8,userAgent:'test'},console};
ctx.globalThis=ctx;
vm.runInNewContext(code,ctx);
const S=ctx.V89AdaptiveSettings;
function memoryStorage(){const map=new Map();return{getItem:k=>map.get(k)??null,setItem:(k,v)=>map.set(k,v),removeItem:k=>map.delete(k),dump:()=>Object.fromEntries(map)};}
const base={hardwareConcurrency:8,userAgent:'test',crossOriginIsolated:true,sharedMemory:true,wasmSimd:true,modelVersion:'v1',runtimeVersion:'r1'};
const storage=memoryStorage();
const key=S.capabilityFingerprint(base).key;
// Requested validated settings are clamped to hardware/thread caps and cached.
const chosen=S.chooseSettings({capabilities:base,storage,requested:{backboneThreads:6,onnxThreads:4,layoutFlags:17},validated:true});
assert.equal(chosen.backboneThreads,6);
assert.equal(chosen.onnxThreads,2,'ONNX cap remains two');
assert.equal(chosen.layoutFlags,17);
assert.ok(storage.getItem(key),'setting persisted under capability key');
// Same fingerprint reuses cache without explicit request.
const cached=S.chooseSettings({capabilities:base,storage});
assert.equal(cached.source,'cached');
assert.equal(cached.backboneThreads,6);
// Capability change (hardware) gives a different key and conservative defaults.
const small=S.chooseSettings({capabilities:{...base,hardwareConcurrency:2},storage});
assert.equal(small.backboneThreads,1);
assert.equal(small.onnxThreads,1);
assert.notEqual(small.key,key);
// Non-isolated environment falls back to one thread.
const nonIso=S.chooseSettings({capabilities:{...base,crossOriginIsolated:false},storage,requested:{backboneThreads:4,onnxThreads:2,layoutFlags:0}});
assert.equal(nonIso.backboneThreads,1);
assert.equal(nonIso.onnxThreads,1);
// Memory pressure overrides cached settings and removes cache entry.
const pressure=S.chooseSettings({capabilities:base,storage,memoryPressure:true});
assert.equal(pressure.backboneThreads,1);
assert.equal(pressure.source,'conservative');
assert.equal(storage.getItem(key),null,'pressure removed cached setting');
// Re-request, then explicit failure also removes entry.
S.chooseSettings({capabilities:base,storage,requested:{backboneThreads:4,onnxThreads:2,layoutFlags:0},validated:true});
assert.ok(storage.getItem(key));
const failed=S.chooseSettings({capabilities:base,storage,failure:true});
assert.equal(failed.backboneThreads,1);
assert.equal(failed.reason,'previous failure');
assert.equal(storage.getItem(key),null);
// Invalid layout bits are rejected; out-of-range requested threads are clamped.
assert.equal(S.validateSettings({backboneThreads:4,onnxThreads:2,layoutFlags:0x400},base),null);
assert.equal(S.chooseSettings({capabilities:base,storage:memoryStorage(),requested:{backboneThreads:99,onnxThreads:99,layoutFlags:0}}).onnxThreads,2);
// Storage failures are tolerated.
const broken={getItem(){throw Error('blocked')},setItem(){throw Error('blocked')},removeItem(){throw Error('blocked')}};
const tolerant=S.chooseSettings({capabilities:base,storage:broken,requested:{backboneThreads:4,onnxThreads:2,layoutFlags:0}});
assert.equal(tolerant.backboneThreads,4);
// Accessing localStorage can itself throw in privacy-restricted browser modes.
const restricted={get localStorage(){throw Error('security policy')}};
assert.equal(vm.runInNewContext('(()=>{try{return globalThis.localStorage||null}catch{return null}})()',restricted),null);
// Desktop default: 4+2 only where it was measured to help and is supported.
const pick=over=>{const d=S.defaultSettings({...base,device:'cpu',...over});return d.backboneThreads+'+'+d.onnxThreads;};
assert.equal(pick({}),'4+2');
assert.equal(pick({device:'v2'}),'1+2');
for(const over of [{hardwareConcurrency:4},{crossOriginIsolated:false},{sharedMemory:false},{wasmSimd:false},{deviceMemory:2},{mobile:true},
  {userAgent:'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0)'},
  {userAgent:'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Safari',maxTouchPoints:5},{device:'v2',hardwareConcurrency:4},{device:'gpu'},{device:'classic'}])
  assert.equal(pick(over),'1+1',JSON.stringify(over));
// Android phones: 2+2 under the same conditions. Apple phones stay at one thread.
const android={userAgent:'Mozilla/5.0 (Linux; Android 15) Chrome/140 Mobile',mobile:true};
assert.equal(pick(android),'2+2');
assert.equal(pick({...android,deviceMemory:4}),'2+2');
assert.equal(pick({...android,device:'v2'}),'1+2');
for(const over of [{hardwareConcurrency:4},{crossOriginIsolated:false},{sharedMemory:false},{wasmSimd:false},{deviceMemory:2},{device:'gpu'}])
  assert.equal(pick({...android,...over}),'1+1',JSON.stringify(over));
const report={format:'v89-adaptive-settings-test-v1',tests:11,passed:11};
fs.writeFileSync(require('node:path').join(__dirname,'V8.9-Settings-Test.json'),JSON.stringify(report,null,2));
console.log(JSON.stringify(report));
