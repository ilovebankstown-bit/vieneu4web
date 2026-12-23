'use strict';

// Deterministic scheduler benchmark. This measures planning overhead and
// validates that requested parallelism never exceeds safe WASM lanes. Actual
// audio throughput still requires a pthread-capable WASM binary.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto');
const root=__dirname;
const context={globalThis:{navigator:{hardwareConcurrency:Number(process.env.CPU84_HARDWARE)||8},SharedArrayBuffer:function(){}}};
context.globalThis.globalThis=context.globalThis;
vm.runInNewContext(fs.readFileSync(path.join(root,'adaptive-cpu84.js'),'utf8'),context);
const scheduler=context.globalThis.V84CpuScheduler;
const requested=[1,2,4,6,8],sentenceCounts=[1,2,4,8];
const results=[];
for(const threads of requested)for(const count of sentenceCounts){
  const started=process.hrtime.bigint();
  const plan=scheduler.sentencePlan(count,{requested:threads,wasmThreads:threads,crossOriginIsolated:true,sharedMemory:true});
  const elapsed=Number(process.hrtime.bigint()-started)/1e6;
  const covered=plan.groups.reduce((sum,g)=>sum+g.count,0);
  results.push({threads,sentences:count,lanes:plan.lanes,groups:plan.groups.length,covered,oversubscribed:plan.oversubscribed,planningMS:elapsed,accepted:covered===count&&!plan.oversubscribed});
}
const fallback=scheduler.sentencePlan(8,{requested:8,wasmThreads:8,crossOriginIsolated:false,sharedMemory:false});
const report={format:'v84-cpu-scheduler-v1',timestamp:new Date().toISOString(),results,fallback,sha256:crypto.createHash('sha256').update(JSON.stringify(results)).digest('hex')};
const out=process.env.CPU84_OUT||path.join(root,'V8.4-Scheduler-Benchmark.json');
fs.writeFileSync(out,JSON.stringify(report,null,2));
console.log(JSON.stringify({output:out,allAccepted:results.every(x=>x.accepted),fallbackLanes:fallback.lanes,rows:results.length},null,2));
