const {chromium}=require('F:/Projects/RopeKnotSimulator/node_modules/playwright-core');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');
const path=require('node:path');

const root=process.env.VIENEU73_ROOT||'F:/temp/user/opencode/vieneu-v73';
const entry=process.env.VIENEU73_ENTRY||`${root}/check-release/Turbo-B-GPU-V7.3/index.html`;
const card=process.argv[2]||'amd';
const workload=process.argv[3]||'reference';
const requests=Number(process.argv[4]||10);
const adapterLuid=process.env.VIENEU_ADAPTER_LUID||(card==='amd'?'0,62775':'0,59893');
const output=process.argv[5]||path.join(__dirname,`V7.4-Startup-Timeline-${card}-${workload}.json`);
const experiment=process.argv[6]||'startup';
const workloadSource=JSON.parse(fs.readFileSync(`${path.dirname(root)}/vieneu-v69/${card}-release.json`));
const documentText=workloadSource.workloads.document;
const reference='Xin chào, hôm nay trời đẹp quá.';

const chromeArgs=['--enable-unsafe-webgpu','--disable-background-timer-throttling','--disable-renderer-backgrounding',
  '--disable-backgrounding-occluded-windows',`--use-adapter-luid=${adapterLuid}`];

async function installInstrumentation(page,experiment='startup'){
  await page.evaluate(({experiment})=>{
    const state=window.v74Timeline={experiment,events:[],generations:[],counts:{},first:{},liveGPUBytes:0,peakGPUBytes:0,bufferSizes:new WeakMap(),reports:[]};
    const time=()=>performance.now();
    const record=(name,phase='instant',detail={})=>state.events.push({generation:state.generation,at:time()-state.started,name,phase,...detail});
    const first=(name,detail={})=>{if(!state.first[name]){state.first[name]=time()-state.started;record(name,'first',detail);}};
    const span=(name,work,detail={})=>{
      const started=time();record(name,'begin',detail);
      try{
        const value=work();
        if(value&&typeof value.then==='function')return value.then(result=>{record(name,'end',{ms:time()-started,...detail});return result;},error=>{record(name,'error',{ms:time()-started,error:String(error),...detail});throw error;});
        record(name,'end',{ms:time()-started,...detail});
        return value;
      }catch(error){
        record(name,'error',{ms:time()-started,error:String(error),...detail});
        throw error;
      }
    };
    const wrapAsync=(name,original,detail)=>function(...args){return span(name,()=>original.apply(this,args),typeof detail==='function'?detail(args):detail)};
    const count=(name,amount=1)=>state.counts[name]=(state.counts[name]||0)+amount;
    state.beginGeneration=()=>{
      state.generation=(state.generation||0)+1;state.started=time();state.first={};state.counts={};state.liveGPUBytes=0;
      record('generate-click','begin');
    };
    state.finishGeneration=()=>{
      const result={generation:state.generation,durationMS:time()-state.started,first:{...state.first},counts:{...state.counts},
        liveGPUBytes:state.liveGPUBytes,peakGPUBytes:state.peakGPUBytes,events:state.events.filter(event=>event.generation===state.generation),
        reportCount:state.reports.length};
      state.generations.push(result);return result;
    };
    const wrapGlobal=(name,wrapper)=>{try{const original=globalThis[name];if(typeof original==='function')globalThis[name]=wrapper(original);}catch(error){record('instrumentation-warning','error',{name,error:String(error)});}};
    for(const [name,label,detail] of [
      ['loadPayload70','legacy-payload-read'],['unpackAsset70','asset-decode'],['mixedBinary73','binary-container-open'],
      ['openBinary73','binary-directory-parse'],['readBinarySection73','binary-section-read-integrity'],
      ['readMixedBinary73','binary-model-decode'],
      ['openRuntime70','runtime-initialization'],['wasmSession70','inference-session-create'],
      ['openGPUDecoder','decoder-session-initialization'],['openAc','acoustic-session-initialization']
    ])wrapGlobal(name,original=>function(...args){return span(label,()=>original.apply(this,args),{function:name,args:args.length,asset:typeof args[0]==='string'?args[0]:undefined});});
    wrapGlobal('bytes',original=>function(...args){
      const result=span('asset-request',()=>original.apply(this,args),{function:'bytes',asset:args[0],tiled:!!args[1]});
      return Promise.resolve(result).then(value=>{if(args[0]==='mixed')state.mixedModel=value;return value;});
    });
    wrapGlobal('init',original=>async function(...args){
      const result=await span('backbone-initialization',()=>original.apply(this,args),{function:'init',args:args.length});
      if(experiment==='binary-queue-complete'){
        const device=typeof backbone!=='undefined'?backbone?.d:null;
        if(device)await span('explicit-post-backbone-queue-completion',()=>device.queue.onSubmittedWorkDone());
        else record('explicit-post-backbone-queue-completion-unavailable','instant');
      }
      return result;
    });
    wrapGlobal('decodeAudio',original=>async function(...args){
      const delay=/^binary-delay-(250|500|1000)$/.exec(experiment);
      if(delay){const ms=Number(delay[1]);record('diagnostic-pre-decoder-delay','begin',{ms});await new Promise(resolve=>setTimeout(resolve,ms));record('diagnostic-pre-decoder-delay','end',{ms});}
      const result=await span('decoder-inference',()=>original.apply(this,args),{function:'decodeAudio'});
      first('first-codec-readback',{samples:result?.y?.length??null});
      first('first-pcm-available',{samples:result?.y?.length??null});
      return result;
    });
    const originalURL=URL.createObjectURL.bind(URL);
    URL.createObjectURL=blob=>{
      if(blob?.type?.startsWith('application/json'))state.reports.push(blob);
      return originalURL(blob);
    };
    state.gpuObjects=[];
    state.bufferRecords=[];
    state.shaderSources=new WeakMap();
    state.bufferQueues=new WeakMap();
    state.bufferUsages=new WeakMap();
    state.queueSubmitSequence=0;
    const shaderInfo=code=>{let hash=2166136261;for(let i=0;i<code.length;i++){hash^=code.charCodeAt(i);hash=Math.imul(hash,16777619);}return {moduleCodeLength:code.length,moduleCodeHash:(hash>>>0).toString(16).padStart(8,'0')};};
    const originalBuffer=GPUDevice.prototype.createBuffer;
    GPUDevice.prototype.createBuffer=function(descriptor){
      const buffer=originalBuffer.call(this,descriptor),size=descriptor.size||0;
      state.bufferQueues.set(buffer,this.queue);
      state.bufferUsages.set(buffer,descriptor.usage||0);
      state.gpuObjects.push({kind:'buffer',object:buffer,generation:state.generation,descriptor:{size,usage:descriptor.usage,mappedAtCreation:!!descriptor.mappedAtCreation,label:descriptor.label||null}});
      state.bufferSizes.set(buffer,size);state.liveGPUBytes+=size;state.peakGPUBytes=Math.max(state.peakGPUBytes,state.liveGPUBytes);count('gpu-buffer-allocations');count('gpu-buffer-bytes',size);
      if(size>=1024*1024)record('large-gpu-buffer-allocation','instant',{size,label:descriptor.label||null});
      return buffer;
    };
    const originalDestroy=GPUBuffer.prototype.destroy;
    GPUBuffer.prototype.destroy=function(){state.liveGPUBytes-=state.bufferSizes.get(this)||0;state.bufferSizes.delete(this);return originalDestroy.call(this);};
    const originalWrite=GPUQueue.prototype.writeBuffer;
    GPUQueue.prototype.writeBuffer=function(buffer,...args){
      const data=args[1],dataBytes=data?.byteLength??data?.buffer?.byteLength??0,dataOffset=args[2]||0;
      const size=typeof args[3]==='number'?args[3]:Math.max(0,dataBytes-dataOffset);
      count('gpu-writeBuffer-calls');count('gpu-writeBuffer-bytes',size);
      if(size>=1024*1024)first('gpu-weight-upload',{bytes:size});
      return originalWrite.call(this,buffer,...args);
    };
    const originalDone=GPUQueue.prototype.onSubmittedWorkDone;
    const originalSubmit=GPUQueue.prototype.submit;
    state.lastSubmitByQueue=new WeakMap();
    GPUQueue.prototype.submit=function(...args){
      count('gpu-submit-calls',args[0]?.length||0);
      const stamp={index:++state.queueSubmitSequence,at:time()-state.started,commandBuffers:args[0]?.length||0};
      state.lastSubmitByQueue.set(this,stamp);record('queue-submit','instant',stamp);
      const result=originalSubmit.apply(this,args);
      if(experiment==='map-queue'){
        const completionStarted=time();
        originalDone.call(this).then(()=>record('queue-completion-observer','end',{submitIndex:stamp.index,ms:time()-completionStarted,at:time()-state.started}),error=>record('queue-completion-observer','error',{submitIndex:stamp.index,error:String(error)}));
      }
      return result;
    };
    GPUQueue.prototype.onSubmittedWorkDone=function(...args){return span('gpu-queue-completion',()=>originalDone.apply(this,args));};
    const originalMap=GPUBuffer.prototype.mapAsync;
    GPUBuffer.prototype.mapAsync=function(...args){
      const started=time(),queue=state.bufferQueues.get(this),submit=queue&&state.lastSubmitByQueue.get(queue);
      count('mapAsync-calls');record('mapAsync','begin',{submitIndex:submit?.index,mode:args[0]});
      const usage=state.bufferUsages.get(this)||0;
      if(experiment==='map-before'&&queue&&(usage&GPUBufferUsage.MAP_READ)!==0){
        const waitStarted=time();
        return originalDone.call(queue).then(()=>{
          const queueMS=time()-waitStarted;record('mapAsync-prequeue-complete','end',{submitIndex:submit?.index,ms:queueMS});
          const mapStarted=time();
          return originalMap.apply(this,args).then(value=>{const ms=time()-mapStarted;count('mapAsync-ms',ms);record('mapAsync','end',{submitIndex:submit?.index,ms,at:time()-state.started});return value;},error=>{record('mapAsync','error',{submitIndex:submit?.index,error:String(error)});throw error;});
        },error=>{record('mapAsync-prequeue-complete','error',{submitIndex:submit?.index,error:String(error)});throw error;});
      }
      return originalMap.apply(this,args).then(value=>{const ms=time()-started;count('mapAsync-ms',ms);record('mapAsync','end',{submitIndex:submit?.index,ms,at:time()-state.started});return value;},error=>{record('mapAsync','error',{submitIndex:submit?.index,error:String(error)});throw error;});
    };
    const originalRange=GPUBuffer.prototype.getMappedRange;
    GPUBuffer.prototype.getMappedRange=function(...args){const started=time(),range=originalRange.apply(this,args);count('getMappedRange-ms',time()-started);record('getMappedRange','end',{ms:time()-started,size:range.byteLength});return range;};
    const originalUnmap=GPUBuffer.prototype.unmap;
    GPUBuffer.prototype.unmap=function(...args){record('GPUBuffer.unmap','begin',{size:state.bufferSizes.get(this)||null});const result=originalUnmap.apply(this,args);record('GPUBuffer.unmap','end',{size:state.bufferSizes.get(this)||null});return result;};
    const originalArrayBufferSlice=ArrayBuffer.prototype.slice;
    ArrayBuffer.prototype.slice=function(...args){const started=time(),result=originalArrayBufferSlice.apply(this,args);count('arraybuffer-slice-bytes',result.byteLength);record('cpu-readback-copy','end',{ms:time()-started,bytes:result.byteLength});return result;};
    const originalFloat32Slice=Float32Array.prototype.slice;
    Float32Array.prototype.slice=function(...args){const started=time(),result=originalFloat32Slice.apply(this,args);count('float32-slice-bytes',result.byteLength);record('cpu-readback-copy','end',{ms:time()-started,bytes:result.byteLength,kind:'Float32Array'});return result;};
    const originalShader=GPUDevice.prototype.createShaderModule;
    GPUDevice.prototype.createShaderModule=function(descriptor){count('shader-module-creations');first('first-shader-module');const module=originalShader.call(this,descriptor);state.shaderSources.set(module,descriptor.code||'');state.gpuObjects.push({kind:'shader',object:module,generation:state.generation,code:descriptor.code});return module;};
    const originalPipeline=GPUDevice.prototype.createComputePipelineAsync;
    GPUDevice.prototype.createComputePipelineAsync=function(descriptor){count('async-pipeline-creations');const object=span('shader-pipeline-compilation',()=>originalPipeline.call(this,descriptor),{label:descriptor.label||null});return object.then(pipeline=>{const source=state.shaderSources.get(descriptor.compute.module)||'';state.gpuObjects.push({kind:'pipeline',object:pipeline,generation:state.generation,descriptor:{label:descriptor.label||null,layout:descriptor.layout?.label||null,compute:{entryPoint:descriptor.compute.entryPoint,constants:descriptor.compute.constants||null,...shaderInfo(source)}}});return pipeline;});};
    const originalSyncPipeline=GPUDevice.prototype.createComputePipeline;
    GPUDevice.prototype.createComputePipeline=function(descriptor){count('sync-pipeline-creations');const started=time(),pipeline=originalSyncPipeline.call(this,descriptor);record('sync-pipeline-creation','end',{ms:time()-started,label:descriptor.label||null});const source=state.shaderSources.get(descriptor.compute.module)||'';state.gpuObjects.push({kind:'pipeline',object:pipeline,generation:state.generation,descriptor:{label:descriptor.label||null,layout:descriptor.layout?.label||null,compute:{entryPoint:descriptor.compute.entryPoint,constants:descriptor.compute.constants||null,...shaderInfo(source)}}});return pipeline;};
    const originalEncoder=GPUDevice.prototype.createCommandEncoder;
    GPUDevice.prototype.createCommandEncoder=function(descriptor){
      const encoder=originalEncoder.call(this,descriptor),started=time();count('command-encoders');
      for(const method of ['beginComputePass','beginRenderPass','copyBufferToBuffer','copyBufferToTexture','copyTextureToBuffer','clearBuffer']){
        const original=encoder[method];if(typeof original!=='function')continue;
        encoder[method]=function(...args){count('encoder-'+method+'-calls');return original.apply(this,args);};
      }
      const originalCopy=encoder.copyBufferToBuffer;
      encoder.copyBufferToBuffer=function(source,sourceOffset,destination,destinationOffset,size){
        state.bufferRecords.push({source,destination,sourceOffset,destinationOffset,size,generation:state.generation});count('copy-buffer-bytes',size);
        return originalCopy.call(this,source,sourceOffset,destination,destinationOffset,size);
      };
      const finish=encoder.finish;
      encoder.finish=function(...args){const command=finish.apply(this,args);count('command-buffers');count('command-encode-ms',time()-started);record('command-buffer-encoding','end',{ms:time()-started});state.gpuObjects.push({kind:'command-buffer',object:command,generation:state.generation,copies:state.bufferRecords.splice(0)});return command;};
      return encoder;
    };
    const originalDispatch=GPUComputePassEncoder.prototype.dispatchWorkgroups;
    GPUComputePassEncoder.prototype.dispatchWorkgroups=function(...args){count('compute-dispatches');first('first-compute-dispatch');return originalDispatch.apply(this,args);};
    if(globalThis.AudioWorkletNode?.prototype?.connect)first('audio-worklet-api-available');
    const playbackClass=globalThis.WorkletPlayback72;
    const originalPrime=playbackClass?.prototype?.prime;
    if(originalPrime)playbackClass.prototype.prime=async function(...args){return span('audio-worklet-initialization',()=>originalPrime.apply(this,args));};
    const originalStart=playbackClass?.prototype?.startAt;
    if(originalStart)playbackClass.prototype.startAt=function(...args){first('first-audio-playback-start');return originalStart.apply(this,args);};
  },{experiment});
}

async function configure(page,arm){
  if(arm.binary)await page.locator('#mixedFile73').setInputFiles(`${root}/binary/mixed-${arm.binary}.bin`);
  await page.evaluate(({warmup,text,slots,clock})=>{
    const $=id=>document.getElementById(id);
    $('line').value=text;$('seed').value=198;$('temp').value=.8;$('sentences69').value=slots;
    $('audioMode').value='gpu';$('device').value='v2';$('acMode').value='gpu';$('gpuSchedule').value='joint';$('acKernel').value='tile8-merge-int';
    $('live70').checked=true;$('incremental72').value='0';$('warmDecoder73').checked=warmup;$('clock61').checked=clock;
    $('resident73').checked=true;$('shared73').value='wgsl';$('trim73').checked=false;$('workers73').value=1;
  },{warmup:arm.warmup,text:workload==='document'?documentText:reference,slots:workload==='document'?12:1,clock:arm.experiment!=='no-timestamp'});
}

async function oneRequest(page){
  const expectedReports=await page.evaluate(()=>{
    window.v74Timeline.beginGeneration();
    return window.v74Timeline.reports.length;
  });
  await page.locator('#go').click();
  await page.waitForFunction(()=>!document.getElementById('go').disabled,null,{timeout:180000});
  await page.evaluate(()=>document.getElementById('saveProfile').click());
  const result=await page.evaluate(async expectedReports=>{
    const state=window.v74Timeline;
    for(let i=0;state.reports.length<=expectedReports&&i<160;i++)await new Promise(resolve=>setTimeout(resolve,25));
     const blob=state.reports.at(-1);
     const report=blob?JSON.parse(await blob.text()):null;
     let mixedModel=null;
     if(state.mixedModel){
       const [meta,data]=state.mixedModel,view=data instanceof ArrayBuffer?new Uint8Array(data):new Uint8Array(data.buffer,data.byteOffset,data.byteLength);
       const digest=await crypto.subtle.digest('SHA-256',view);
       mixedModel={meta,dataBytes:view.byteLength,dataByteOffset:view.byteOffset,dataBufferBytes:view.buffer.byteLength,sha256:[...new Uint8Array(digest)].map(value=>value.toString(16).padStart(2,'0')).join('')};
     }
     const timeline=state.finishGeneration();
     timeline.gpuObjects=state.gpuObjects.filter(item=>item.generation===state.generation||item.kind==='command-buffer'&&item.generation===state.generation).map(item=>{
       if(item.kind==='command-buffer')return {kind:item.kind,copies:item.copies.map(copy=>({source:state.bufferSizes.get(copy.source)||null,destination:state.bufferSizes.get(copy.destination)||null,...copy,source:undefined,destination:undefined}))};
       if(item.kind==='buffer')return {kind:item.kind,...item.descriptor};
       if(item.kind==='pipeline')return {kind:item.kind,descriptor:item.descriptor};
       if(item.kind==='shader')return {kind:item.kind,codeLength:item.code?.length||0};
       return {kind:item.kind};
     });
     return {timeline,mixedModel,report:report?{timing:report.timing,total:report.total,assetSources:report.timing?.assetSources,decoderPreparation:report.decoderPreparation,profile:{decoderSetup:report.profile?.decoderSetup,acousticSetup:report.profile?.acousticSetup,decoderRuns:report.profile?.decoderRuns,jointCalls:report.profile?.jointCalls,batches:report.profile?.batches,batchSegments:report.profile?.batchSegments,calls:report.profile?.calls,acousticCalls:report.profile?.acousticCalls}}:null,status:document.getElementById('status').textContent};
  },expectedReports);
  if(!result.report)throw Error(result.status||'No JSON report captured');
  return result;
}

(async()=>{
  const arms=experiment==='timestamp'
    ?[{name:'baseline',binary:null,warmup:false,experiment:'startup'},
      {name:'raw-binary',binary:'raw',warmup:false,experiment:'startup'}]
    :experiment==='cross-loader'
    ?[{name:'js-original-init',binary:null,initPath:'original'},
      {name:'binary-original-init',binary:'raw',initPath:'original'},
      {name:'js-v74-init',binary:null,initPath:'v74'},
      {name:'binary-v74-init',binary:'raw',initPath:'v74'}]
    :experiment==='map'
    ?[{name:'baseline',binary:null,warmup:false,experiment:'startup'},
      {name:'raw-binary',binary:'raw',warmup:false,experiment:'startup'},
      {name:'raw-binary-queue-observer',binary:'raw',warmup:false,experiment:'map-queue'},
      {name:'raw-binary-pre-map-queue-wait',binary:'raw',warmup:false,experiment:'map-before'}]
    :experiment==='queue-isolation'
    ?[{name:'raw-binary',binary:'raw',warmup:false,experiment:'startup'},
      {name:'raw-binary-no-timestamp',binary:'raw',warmup:false,experiment:'no-timestamp'},
      {name:'raw-binary-queue-completion-before-map',binary:'raw',warmup:false,experiment:'map-before'},
      {name:'raw-binary-map-existing-work',binary:'raw',warmup:false,experiment:'startup'}]
    :experiment==='ordering'
    ?[{name:'baseline',binary:null,warmup:false,experiment:'startup'},
      {name:'raw-binary',binary:'raw',warmup:false,experiment:'startup'},
      {name:'raw-binary-queue-complete',binary:'raw',warmup:false,experiment:'binary-queue-complete'},
      {name:'raw-binary-delay-250ms',binary:'raw',warmup:false,experiment:'binary-delay-250'},
      {name:'raw-binary-delay-500ms',binary:'raw',warmup:false,experiment:'binary-delay-500'},
      {name:'raw-binary-delay-1000ms',binary:'raw',warmup:false,experiment:'binary-delay-1000'},
      {name:'raw-binary-decoder-warmup',binary:'raw',warmup:true,experiment:'startup'}]
    :[{name:'baseline',binary:null,warmup:false,experiment:'startup'},
      {name:'raw-binary',binary:'raw',warmup:false,experiment:'startup'},
      {name:'synthetic-warmup',binary:null,warmup:true,experiment:'startup'},
      {name:'raw-binary-warmup',binary:'raw',warmup:true,experiment:'startup'}];
  const report={format:'v7.4-startup-timeline',experiment,card,workload,requests,adapterLuid,entry,generatedAt:new Date().toISOString(),arms:[]};
  const save=()=>fs.writeFileSync(output,JSON.stringify(report,null,2)+'\n');save();
  for(const arm of arms){
    const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:chromeArgs});
    try{
       const page=await browser.newPage();await page.route(/^https?:/,request=>request.abort());
      await page.goto(pathToFileURL(entry).href);await page.waitForFunction(()=>!document.getElementById('go').disabled);
      if(arm.initPath==='v74')await page.evaluate(()=>{
        if(typeof TurboGPU==='undefined')throw Error('TurboGPU class unavailable for V7.4 init-path probe');
        TurboGPU.prototype.init=async function(meta,weights,bits){
          const started=performance.now();if(!this.d)await this.openDevice70();
          const d=this.d;this.meta=meta;this.bits=bits;
          const buffer=(size,extra=0)=>d.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|extra});
          this.extraBytes=0;this.savedKey='Turbo58/'+this.key+'/'+document.getElementById('power').value;
          const w=this.weights69=buffer(weights.length),a=this.a=buffer(52*1024*1024,GPUBufferUsage.COPY_SRC),p=this.p=buffer(4*32768);
          this.read=d.createBuffer({size:3088,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
          d.queue.writeBuffer(w,0,weights);this.params=new Uint32Array(128*64);
          this.bg=d.createBindGroup({layout:this.layout69,entries:[w,a,p,w].map((buffer,binding)=>({binding,resource:{buffer,size:binding===2?256:buffer.size}}))});
          window.v74Timeline?.events.push({generation:window.v74Timeline.generation,at:performance.now()-window.v74Timeline.started,name:'v74-runtime-init',phase:'end',ms:performance.now()-started,weightBytes:weights.byteLength,weightByteOffset:weights.byteOffset,weightBufferBytes:w.size,weightUsage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
        };
      });
      if(arm.initPath==='v74'&&typeof page.addInitScript==='function')await page.addInitScript(()=>{});
      await installInstrumentation(page,arm.experiment||'startup');await configure(page,arm);
      const rows=[];
      for(let request=0;request<requests;request++){
        try{const result=await oneRequest(page);rows.push({request,...result});console.log(JSON.stringify({card,workload,arm:arm.name,request,firstOutputMS:result.report.timing.firstOutputEstimateMS,modelInitMS:result.report.timing.modelInitMS,postInitMS:result.report.timing.firstOutputEstimateMS-result.report.timing.modelInitMS}));}
        catch(error){rows.push({request,invalid:true,error:String(error)});console.error(`invalid ${card} ${workload} ${arm.name} request ${request}:`,error.message);}
        report.arms=[...report.arms.filter(item=>item.name!==arm.name),{...arm,name:arm.name,rows}];save();
      }
    }finally{await browser.close();}
  }
  report.complete=true;save();
})().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
