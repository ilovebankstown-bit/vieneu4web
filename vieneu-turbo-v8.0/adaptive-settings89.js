/* V8.9 validated settings cache.
 * Settings are keyed by hardware, runtime, model and capability fingerprint.
 * A cached entry is only reused when every capability still matches; memory
 * pressure or explicit failure returns the conservative single-thread setup.
 */
(function(global){
  // v2: v1 entries could hold the old one-thread default. v3: so could GPU mode's.
  // v4: and so could Android phones.
  const VERSION='v89-adaptive-settings-v4';
  const desktopDefault=Object.freeze({backboneThreads:4,onnxThreads:2,layoutFlags:0,source:'desktop-default'});
  const androidDefault=Object.freeze({backboneThreads:2,onnxThreads:2,layoutFlags:0,source:'android-default'});
  const conservative=Object.freeze({backboneThreads:1,onnxThreads:1,layoutFlags:0,source:'conservative'});
  function capabilityFingerprint(input={}){
    const hardware=Math.max(1,Math.floor(Number(input.hardwareConcurrency)||global.navigator?.hardwareConcurrency||1));
    const deviceMemory=Number(input.deviceMemory??global.navigator?.deviceMemory??0)||0;
    const isolated=Boolean(input.crossOriginIsolated??input.isolated??global.crossOriginIsolated);
    const shared=Boolean(input.sharedMemory??(typeof global.SharedArrayBuffer!=='undefined'));
    const userAgent=String(input.userAgent??global.navigator?.userAgent??'');
    const modelVersion=String(input.modelVersion??'unknown');
    const runtimeVersion=String(input.runtimeVersion??'unknown');
    const wasmSimd=input.wasmSimd!==false;
    const wasmRelaxedSimd=Boolean(input.wasmRelaxedSimd);
    return {
      hardwareConcurrency:hardware,deviceMemory,isolated,shared,userAgent,
      modelVersion,runtimeVersion,wasmSimd,wasmRelaxedSimd,
      key:JSON.stringify([VERSION,hardware,deviceMemory,isolated,shared,userAgent,modelVersion,runtimeVersion,wasmSimd,wasmRelaxedSimd])
    };
  }
  // Desktop: measured best on a 16-thread PC (V8.5-Sweep.json). Android: best on
  // a Focus 5G and close to best on a Pixel 2 XL (V9.4-*.json). Apple phones and
  // tablets and smaller machines are unmeasured, so they keep one thread.
  function defaultSettings(input={}){
    const caps=capabilityFingerprint(input),nav=global.navigator||{};
    const touchMac=/Macintosh/.test(caps.userAgent)&&(input.maxTouchPoints??nav.maxTouchPoints??0)>1;
    const mobile=Boolean(input.mobile??nav.userAgentData?.mobile)||/Android|iPhone|iPad|iPod|Mobile/i.test(caps.userAgent)||touchMac;
    const android=/Android/i.test(caps.userAgent);
    const gpuMode=input.device==='v2';
    const capable=(input.device==='cpu'||gpuMode)&&caps.isolated&&caps.shared&&caps.wasmSimd&&(!mobile||android)&&
      caps.hardwareConcurrency>=8&&(!caps.deviceMemory||caps.deviceMemory>=4);
    // ONNX fixes its thread count when it first opens, so GPU mode opens it with
    // the CPU count too. Falling back to CPU then keeps the full speed.
    return capable?{...(android?androidDefault:desktopDefault),...(gpuMode?{backboneThreads:1}:{})}:{...conservative};
  }
  function clampThreads(value,min,max){return Math.max(min,Math.min(max,Math.floor(Number(value)||min)));}
  function validateSettings(candidate,caps){
    if(!candidate||typeof candidate!=='object')return null;
    const hardware=Math.max(1,Math.floor(Number(caps?.hardwareConcurrency)||1));
    const isolated=Boolean(caps?.isolated),shared=Boolean(caps?.shared);
    const backboneMax=isolated&&shared&&caps?.wasmSimd!==false?Math.max(1,Math.min(hardware,8)):1;
    const onnxMax=isolated&&shared?2:1;
    const backboneThreads=Math.floor(Number(candidate.backboneThreads));
    const onnxThreads=Math.floor(Number(candidate.onnxThreads));
    const layoutFlags=Math.max(0,Math.floor(Number(candidate.layoutFlags)||0));
    if(!Number.isFinite(backboneThreads)||backboneThreads<1||backboneThreads>backboneMax)return null;
    if(!Number.isFinite(onnxThreads)||onnxThreads<1||onnxThreads>onnxMax)return null;
    if(layoutFlags<0||layoutFlags>0x3ff)return null;
    return {backboneThreads,onnxThreads,layoutFlags,source:candidate.source||'cached'};
  }
  function clampRequested(candidate,caps){
    if(!candidate||typeof candidate!=='object')return null;
    const hardware=Math.max(1,Math.floor(Number(caps?.hardwareConcurrency)||1));
    const isolated=Boolean(caps?.isolated),shared=Boolean(caps?.shared);
    const backboneMax=isolated&&shared&&caps?.wasmSimd!==false?Math.max(1,Math.min(hardware,8)):1;
    const onnxMax=isolated&&shared?2:1;
    return validateSettings({
      ...candidate,
      backboneThreads:clampThreads(candidate.backboneThreads,1,backboneMax),
      onnxThreads:clampThreads(candidate.onnxThreads,1,onnxMax),
    },caps);
  }
  function memoryPressure(input={}){
    if(input.memoryPressure===true)return true;
    const limit=Number(input.jsHeapSizeLimit||0),used=Number(input.usedJSHeapSize||0);
    if(limit>0&&used/limit>0.85)return true;
    const wasmMax=Number(input.wasmMaxBytes||0),wasmNow=Number(input.wasmBytes||0);
    if(wasmMax>0&&wasmNow/wasmMax>0.9)return true;
    return false;
  }
  function readEntry(storage,key){
    if(!storage||typeof storage.getItem!=='function')return null;
    try{const text=storage.getItem(key);if(!text)return null;const parsed=JSON.parse(text);return parsed&&parsed.version===VERSION?parsed:null;}catch{return null;}
  }
  function writeEntry(storage,key,value){
    if(!storage||typeof storage.setItem!=='function')return false;
    try{storage.setItem(key,JSON.stringify({version:VERSION,value}));return true;}catch{return false;}
  }
  function removeEntry(storage,key){
    if(!storage||typeof storage.removeItem!=='function')return false;
    try{storage.removeItem(key);return true;}catch{return false;}
  }
  function chooseSettings(options={}){
      const caps=capabilityFingerprint(options.capabilities||options);
    const storage=options.storage||null;
    if(options.failure||memoryPressure(options)){
      removeEntry(storage,caps.key);
      return {...conservative,key:caps.key,fingerprint:caps,reason:options.failure?'previous failure':'memory pressure'};
    }
    const cached=readEntry(storage,caps.key);
    const candidate=cached?.value||options.requested;
      const valid=validateSettings(candidate,caps);
      if(candidate&&!valid)removeEntry(storage,caps.key);
      if(options.requested&&!cached){
        const requested=clampRequested(options.requested,caps);
        const chosen=requested||{...conservative,key:caps.key,fingerprint:caps,reason:'requested settings invalid'};
        if(requested&&options.persist!==false&&options.validated===true)writeEntry(storage,caps.key,requested);
        return chosen;
      }
      if(valid){
        const chosen={...valid,key:caps.key,fingerprint:caps,source:cached?'cached':'requested'};
        if(!cached&&options.persist!==false&&options.validated===true)writeEntry(storage,caps.key,valid);
        return chosen;
    }
    return {...conservative,key:caps.key,fingerprint:caps,reason:'no validated settings'};
  }
  function recordFailure(storage,key){removeEntry(storage,key);}
  global.V89AdaptiveSettings={version:VERSION,conservative,desktopDefault,androidDefault,defaultSettings,capabilityFingerprint,validateSettings,memoryPressure,chooseSettings,recordFailure};
})(globalThis);
