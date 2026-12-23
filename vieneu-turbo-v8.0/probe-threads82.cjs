'use strict';
const fs=require('node:fs'),path=require('node:path');
const root=__dirname;
const checks={
  sharedArrayBuffer:typeof SharedArrayBuffer!=='undefined',
  wasm:typeof WebAssembly!=='undefined',
  crossOriginIsolation:'unknown-node',
  runtimeConfiguration:/numThreads/.test(fs.readFileSync(path.join(root,'engine.js'),'utf8')),
  fallbackConfiguration:/crossOriginIsolated/.test(fs.readFileSync(path.join(root,'engine.js'),'utf8')),
  validatedTwoThreadCeiling:/validatedMax=2/.test(fs.readFileSync(path.join(root,'engine.js'),'utf8')),
};
const result={format:'v82-thread-capability-v1',timestamp:new Date().toISOString(),checks,available:checks.sharedArrayBuffer&&checks.wasm,mode:'browser-required-for-pthread-validation'};
const out=process.env.CPU82_OUT||path.join(root,'V8.2-Thread-Probe.json');fs.writeFileSync(out,JSON.stringify(result,null,2));
console.log(JSON.stringify({output:out,checks,available:result.available},null,2));
