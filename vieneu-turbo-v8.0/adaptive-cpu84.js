/* Safe CPU sentence scheduler. It never exceeds the available WASM lanes. */
(function(global){
  function chooseCpuConcurrency(options={}){
    const hardware=Math.max(1,Math.floor(Number(options.hardwareConcurrency)||global.navigator?.hardwareConcurrency||1));
    const wasmThreads=Math.max(1,Math.floor(Number(options.wasmThreads)||1));
    const isolated=options.crossOriginIsolated??Boolean(global.crossOriginIsolated);
    const shared=options.sharedMemory??(typeof global.SharedArrayBuffer!=='undefined');
    const requested=Math.max(1,Math.floor(Number(options.requested)||1));
    const lanes=isolated&&shared?Math.min(requested,wasmThreads,hardware):1;
    return {hardwareConcurrency:hardware,wasmThreads,requested,lanes,parallel:lanes>1,reason:lanes>1?'isolated shared-memory runtime':'single shared model safety fallback'};
  }
  function sentencePlan(count,options={}){
    const total=Math.max(0,Math.floor(Number(count)||0));
    const cpu=chooseCpuConcurrency(options);
    const lanes=Math.min(Math.max(1,cpu.lanes),Math.max(1,total||1));
    const groups=[];
    for(let i=0;i<total;i+=lanes)groups.push({start:i,count:Math.min(lanes,total-i)});
    return {...cpu,sentenceCount:total,groups,oversubscribed:false};
  }
  function executionPlan(count,options={}){
    const base=sentencePlan(count,options);
    const device=options.device||'cpu';
    const workerOpt=options.cpuSentenceWorkers===true;
    // A CPU sentence worker needs an isolated model instance or explicitly
    // shared, synchronized WASM memory. Until that exists, serial CPU work is
    // safer than concurrently mutating one backbone/KV cache.
    const enabled=device!=='cpu'||workerOpt;
    return {...base,parallel:enabled&&base.parallel,lanes:enabled?base.lanes:1,
      groups:enabled?base.groups:[{start:0,count:base.sentenceCount}],
      reason:enabled?base.reason:'CPU model state is not worker-isolated'};
  }
  global.V84CpuScheduler={chooseCpuConcurrency,sentencePlan,executionPlan,version:'safe-lanes-v1'};
})(globalThis);
