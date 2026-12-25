(()=>{
const $=id=>document.getElementById(id),log=m=>$('status').textContent=String(m).slice(0,250);
 let stopped=false,activeGeneration70=null;
 let visibilityChanges=0;
 document.addEventListener('visibilitychange',()=>{if(document.hidden)visibilityChanges++});
for(const v of Object.keys(voices))$('voice').add(new Option(v,v));
$('voice').value='Adam';
function read(){
 const r=originalReading($('line').value,$('dict').value);
 $('reading').textContent='Reading · '+r.text+' '+r.notes;
 $('phones').textContent=r.chunks.join('\n');return r.chunks
}
function wave(y){
 const b=new ArrayBuffer(44+2*y.length),d=new DataView(b);
 for(const [i,s] of [[0,'RIFF'],[8,'WAVEfmt '],[36,'data']])for(let j=0;j<s.length;j++)d.setUint8(+i+j,s.charCodeAt(j));
 for(const [i,x] of [[4,b.byteLength-8],[16,16],[24,48000],[28,96000],[40,b.byteLength-44]])d.setUint32(i,x,true);
 for(const [i,x] of [[20,1],[22,1],[32,2],[34,16]])d.setUint16(i,x,true);
 y.forEach((v,i)=>d.setInt16(44+2*i,Math.round(32767*Math.max(-1,Math.min(1,v))),true));
 return URL.createObjectURL(new Blob([b],{type:'audio/wav'}))
}
 let playback70;
 $('stopPlayback70').onclick=()=>{playback70?.stop();$('stopPlayback70').hidden=true;};
    $('stop').onclick=()=>{stopped=true;window.v2Stopped=true;if(activeGeneration70)activeGeneration70.cancelled=true;$('stopPlayback70').onclick();log('Stopping…')};
  let compare59=null,hybridTest=null,acousticReductionTest=null,acousticFusionTest=null,trace59=[],warmTest=null,backboneTest=null,series=[],repeating=false,gpuTest=false;
  const experiments64={sampling64:'Sampling',prefill64:'Prefill',mat64:'INT8 matrices',prefix64:'Prompt cache',joint64:'Combined'};
  const results64={};
  // The V6.3 kernel reads four prompt rows at a time. On ARM Valhall that took
  // 11.5 s for a short sentence; eight rows took 2.1 s with identical codes.
  // It made no difference on NVIDIA, so other hardware keeps V6.3.
  const prefill90=()=>$('prefill64').value!=='auto'?$('prefill64').value:backbone?.info?.vendor==='arm'?'8/64/64':'';
  const settings64=()=>({sampling:$('sampling64').value,prefill:prefill90(),mat:+$('mat64').value,prefix:$('prefix64').checked});
 const hybridConfig=()=>Object.fromEntries(Object.entries(backbone?.hybrid||{}).map(([kind,choice])=>[kind,choice.config]));
 const median=values=>{
  const sorted=values.slice().sort((a,b)=>a-b);
  return (sorted[(sorted.length-1)>>1]+sorted[sorted.length>>1])/2;
 };
 const gpuSettings=()=>({batch:+$('batch59').value,merge:$('merge61').checked,timestamps:$('clock61').checked,
  acousticDiagnostics:$('clock61').checked&&$('acProfile63').checked,acousticRegisterReduction:$('acMat63').checked,
    acousticSplitNorm:$('splitNorm63').checked,backboneTag:backbone?.choice?.tag??null,hybrid:hybridConfig(),experiments:settings64(),sentenceWidth:+$('sentences69').value});
$('gpu3').onclick=async()=>{
 if(repeating||$('go').disabled)return;
 for(const [id,value] of Object.entries({device:'v2',acMode:'gpu',acKernel:'tile8-merge-int',gpuSchedule:'joint',audioMode:'gpu'})){
  $(id).value=value;if($(id).value!==value)return log('Missing setting '+id);
 }
 gpuTest=true;
 try{await $('repeat3').onclick()}finally{gpuTest=false}
};
$('repeat3').onclick=async()=>{
 if(repeating||$('go').disabled)return;
 warmTest=null;repeating=true;series=[];$('runStats').textContent='';
 try{for(let i=0;i<3;i++){const n=series.length;await $('go').onclick();if(stopped||series.length===n)break;
 $('runStats').textContent=series.map((r,j)=>'Run '+(j+1)+' · '+r.total.toFixed(1)+' ms · '+r.frames+' frames · '+r.mode+' / '+r.decoder).join('\n');
 if(gpuTest&&!series.at(-1).verifiedGPU){$('runStats').textContent+='\nGPU benchmark stopped · '+(series.at(-1).fallback||'Unexpected engine or incomplete output');break}
 if(series.length===3)$('runStats').textContent+='\nMedian · '+series.map(r=>r.total).sort((a,b)=>a-b)[1].toFixed(1)+' ms';
  }}finally{repeating=false;$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}
};
 async function compareGPU(kind){
  const initial=gpuSettings(),out=$('result59');
  const comparison={kind,completed:false,initial,tests:[],order:[],skipped:[],selected:null,reason:null};
   if(kind==='hybrid')hybridTest=comparison;
   else if(kind==='acoustic')acousticReductionTest=comparison;
   else if(kind==='fusion')acousticFusionTest=comparison;
   else if(experiments64[kind])results64[kind]=comparison;
   else compare59=comparison;
   const v64=Object.hasOwn(experiments64,kind);
   const extended=v64||['hybrid','acoustic','fusion'].includes(kind);
  $('clock61').checked=false;
  out.textContent='Preparing comparison…';
  const visibleSince=visibilityChanges;
  let original,originalHybrid;
  let keptSettings=false;
  const apply=option=>{
   $('batch59').value=String(option.batch);
   $('merge61').checked=option.merge;
    $('acMat63').checked=option.acousticRegisterReduction;
     $('splitNorm63').checked=option.acousticSplitNorm;
     $('sampling64').value=option.experiments.sampling;
     $('prefill64').value=option.experiments.prefill;
     $('mat64').value=String(option.experiments.mat);
     $('prefix64').checked=option.experiments.prefix;
   if(option.choice)backbone.choice=option.choice;
   if('overrides' in option)backbone.hybrid=option.overrides;
  };
   const run=async option=>{
    apply(option);
    let firstSynthesis;
    if(option.prime){
     backbone.prefix64=null;
     const first=await runVerifiedGPU();
     firstSynthesis={jointMS:first.timing.jointWallMS,total:first.total,segments:first.batchSegments,trace:trace59.slice()};
    }
     const r=await runVerifiedGPU('overrides' in option);
   if(visibilityChanges!==visibleSince)throw Error('Tab was hidden during the comparison.');
    if(r.batch!==option.batch||r.settings.merge!==option.merge||r.settings.timestamps!==!!option.diagnostic||
       r.settings.acousticRegisterReduction!==option.acousticRegisterReduction||
        r.settings.acousticSplitNorm!==option.acousticSplitNorm||JSON.stringify(r.settings.experiments)!==JSON.stringify(option.experiments)||
       (option.choice&&r.settings.backboneTag!==option.choice.tag))throw Error('GPU settings changed during the comparison.');
   return {generationId:r.generationId,jointMS:r.timing.jointWallMS,total:r.total,decoderMS:r.decoderMS,frames:r.frames,segments:r.batchSegments,
     submitted:r.batches?.reduce((n,b)=>n+b.submitted,0)??r.frames,firstSynthesis};
  };
  try{
   // Initialize once before building candidates. Use the current kernel as the reference.
     const control=v64?{...initial,acousticRegisterReduction:false,acousticSplitNorm:false,experiments:{sampling:'',prefill:'',mat:0,prefix:false}}:
      extended?{...initial,acousticRegisterReduction:false,acousticSplitNorm:false}:initial;
    await run(control);
   original=backbone.choice;
   originalHybrid=backbone.hybrid;
    const source=backbone.selectionSource;
    if(extended)comparison.input={text:$('line').value,voice:$('voice').value,seed:+$('seed').value,temperature:+$('temp').value};
   comparison.backboneKernel=original.label;
    comparison.timedWithTimestamps=false;
    if(v64)comparison.adapterLimits=backbone.adapterLimits63;
   let options;
     if(v64){
      const choices={sampling64:(backbone.info.max>=256?['rank','bitonic','fused']:['rank','fused']).map(sampling=>({sampling})),
       prefill64:['4/128/32','8/64/64','8/128/32','8/256/32','12/128/32'].filter(shape=>+shape.split('/')[1]<=backbone.info.max).map(prefill=>({prefill})),
       mat64:[{mat:4},{mat:16},{mat:32},{mat:-8}],prefix64:[{prefix:true}],joint64:[initial.experiments]};
       const repeated=kind==='prefix64'||(kind==='joint64'&&initial.experiments.prefix);
       options=[{...control,prime:repeated,label:'V6.3'},...choices[kind].map(changes=>({...control,experiments:{...control.experiments,...changes},
       prime:changes.prefix,label:kind==='prefix64'?'Repeat with prompt cache':kind==='joint64'?'Current V6.4 combination':
        changes.mat===-8?'8 columns · paired rows':Object.values(changes).filter(Boolean).join(' / ')}))];
     }else if(kind==='fusion'){
     options=[false,true].map(acousticSplitNorm=>({...control,acousticSplitNorm,
      label:acousticSplitNorm?'Split normalization and quantization':'Fused normalization and quantization'}));
    }else if(kind==='acoustic'){
     options=[false,true].map(acousticRegisterReduction=>({...control,acousticRegisterReduction,
      label:acousticRegisterReduction?'Register reduction':'Shared reduction'}));
   }else if(kind==='hybrid'){
    backbone.hybrid=null;
    comparison.adapter=backbone.info;
    comparison.cacheKey=backbone.projectionKey63()+'/'+backbone.choice.tag;
    const {reports,selected}=await screenProjections63(backbone,()=>{
     if(stopped||document.hidden||visibilityChanges!==visibleSince)throw Error('Tuning stopped. Keep the tab visible.');
    },message=>out.textContent=message);
    comparison.projections=reports;
     options=[{...control,overrides:null,label:'V6.2 backbone'}];
     if(Object.keys(selected).length)options.push({...control,overrides:selected,label:'Hybrid backbone'});
   }else if(kind==='width'){
    const {choices,skipped}=await backbone.projectionWidths();
    comparison.skipped=skipped;
    options=choices.map(choice=>({...initial,choice,overrides:null,label:choice.label}));
   }else if(kind==='merge'){
    options=[initial.merge,!initial.merge].map(merge=>({...initial,merge,label:merge?'One submit per batch':'One submit per frame'}));
   }else{
    options=[0,2,4].map(batch=>({...initial,batch,label:batch?batch+' frames':'Per-frame baseline'}));
   }
   let reference;
   for(const option of options){
    out.textContent='Warming '+option.label+'…';
   const warmups=[];let ok=true;
    for(let i=0;i<(extended?2:1);i++){
     const sample=await run(option),tokens=JSON.stringify(trace59);
      if(reference===undefined){
       reference=tokens;
       if(extended)comparison.referenceTrace=trace59.slice();
      }
     sample.matched=tokens===reference&&(!sample.firstSynthesis||JSON.stringify(sample.firstSynthesis.trace)===reference);ok&&=sample.matched;
     warmups.push(sample);
    }
    comparison.tests.push({label:option.label,settings:gpuSettings(),warmup:warmups[0],warmups,ok,runs:[]});
   }
   // Rotations and their reversals give every option each run position twice.
   const count=options.length;
   const rotations=extended?Math.max(3,count):count;
   for(let shift=0;shift<rotations;shift++){
    const forward=Array.from({length:count},(_,i)=>(i+shift)%count);
    for(const order of [forward,forward.slice().reverse()]){
     const round=[];
     comparison.order.push(round);
     for(const i of order){
      const test=comparison.tests[i];
      out.textContent='Comparing · round '+comparison.order.length+' / '+(rotations*2)+' · '+test.label;
      const result=await run(options[i]);
       result.matched=JSON.stringify(trace59)===reference&&(!result.firstSynthesis||JSON.stringify(result.firstSynthesis.trace)===reference);
      test.runs.push(result);
      test.ok&&=result.matched;
      round.push(i);
     }
    }
   }
   const base=comparison.tests[0];
   if(!base.ok)throw Error('The reference output changed between runs.');
   for(const test of comparison.tests){
    test.jointMedianMS=median(test.runs.map(r=>r.jointMS));
    test.totalMedianMS=median(test.runs.map(r=>r.total));
    test.joint=distribution63(test.runs.map(r=>r.jointMS));
    test.total=distribution63(test.runs.map(r=>r.total));
    test.pairedJointChangeMS=median(test.runs.map((r,i)=>r.jointMS-base.runs[i].jointMS));
   }
     if(extended){
     comparison.regressions=[];
     for(const [i,option] of options.entries())if(i&&comparison.tests[i].ok){
       const checks=await checkHybrid63(options[0],v64?{...option,prime:false}:option,run);
      comparison.regressions.push(...checks.map(check=>({...check,configuration:option.label})));
       comparison.tests[i].regressionOK=checks.every(test=>test.matched);
      }
    }
    const select=()=>comparison.tests.filter(t=>t.ok&&t.regressionOK!==false&&t.diagnosticOK!==false&&
     t.jointMedianMS<base.jointMedianMS*.97&&t.pairedJointChangeMS<-base.jointMedianMS*.03&&(!extended||t.totalMedianMS<=base.totalMedianMS))
     .sort((a,b)=>a.jointMedianMS-b.jointMedianMS)[0]||base;
    let best=select();
   if(extended&&backbone.query){
    comparison.diagnostics=[];
    const originalAcoustic=$('acProfile63').checked;
    $('clock61').checked=true;
    try{
     // Keep diagnostic passes out of selection timings. Separate the ordinary
     // backbone/feedback samples from the split acoustic diagnostic replay.
      for(const [i,option] of options.entries()){
       $('acProfile63').checked=v64;
      const sample=await run({...option,diagnostic:true});
        comparison.diagnostics.push({label:option.label,segments:sample.segments,batches:series.at(-1).batches,matched:JSON.stringify(trace59)===reference});
        comparison.tests[i].diagnosticOK=comparison.diagnostics.at(-1).matched;
      }
      best=select();
     if(!v64){
      $('acProfile63').checked=true;
      const sample=await run({...options[comparison.tests.indexOf(best)],diagnostic:true});
      comparison.acousticDiagnostic={segments:sample.segments,matched:JSON.stringify(trace59)===reference};
     }
      if(comparison.acousticDiagnostic?.matched===false)best=base;
    }finally{$('clock61').checked=false;$('acProfile63').checked=originalAcoustic}
   }
    const selected=options[comparison.tests.indexOf(best)];
    apply(selected);
    if(kind==='width'){
     backbone.hybridKey63=null;
     backbone.selectionSource=best===base?source:'V6.2 width comparison';
     $('projectionMode63').value='baseline';
    }
   if(kind==='hybrid'){
    backbone.hybridKey63=comparison.cacheKey;
    try{localStorage.setItem(backbone.hybridKey63,JSON.stringify({baseline:backbone.choice.tag,configs:hybridConfig()}));comparison.cacheSaved=true}
    catch{comparison.cacheSaved=false}
     $('projectionMode63').value='auto';
    }
    keptSettings=true;
   comparison.selected=best.settings;
   comparison.completed=true;
   out.textContent=comparison.tests.map(t=>t.label+' · '+t.jointMedianMS.toFixed(1)+' ms joint · '+
    t.totalMedianMS.toFixed(1)+' ms total · '+(t.ok?'matched':'mismatch')).join('\n')+'\nSelected '+best.label;
   return reference;
  }catch(e){
   comparison.reason=e.message;
   out.textContent='Comparison stopped · '+e.message;
   throw e;
  }finally{
     if(!keptSettings){apply(initial);if(original){backbone.choice=original;backbone.hybrid=originalHybrid}$('clock61').checked=initial.timestamps}
   }
  }
  async function checkHybrid63(base,candidate,run){
  const original={line:$('line').value,seed:$('seed').value};
  const cases=[
   {label:'Early stop / partial batch',line:'Xin chào.',seed:'35'},
   {label:'Multiple segments / English and abbreviations',line:'Xin chào.\nTôi là Adam. Từ AI và OpenAI nghĩa là gì?',seed:'198'},
  ];
  try{
   const checks=[];
   for(const test of cases){
    $('result59').textContent='Checking '+test.label+'…';
    $('line').value=test.line;$('seed').value=test.seed;
     const reference=await run(base),referenceTrace=trace59.slice();
     const result=await run(candidate);
     checks.push({label:test.label,text:test.line,seed:+test.seed,reference,result,referenceTrace,candidateTrace:trace59.slice(),matched:JSON.stringify(referenceTrace)===JSON.stringify(trace59)&&
      JSON.stringify(reference.segments?.map(({frames,submitted,ended})=>({frames,submitted,ended})))===
      JSON.stringify(result.segments?.map(({frames,submitted,ended})=>({frames,submitted,ended})))&&
     (test.label.startsWith('Multiple')?result.segments?.length>1:result.segments?.some(segment=>segment.submitted>segment.frames))});
   }
   return checks;
  }finally{$('line').value=original.line;$('seed').value=original.seed;read()}
 }
  async function runVerifiedGPU(skipHybridCache=false){
  if(stopped)throw Error('Generation stopped.');
  if(document.hidden)throw Error('Keep the benchmark tab visible.');
  const n=series.length;
    await $('go').onclick({skipHybridCache,serialSentences:true});
  if(stopped||series.length===n)throw Error('Generation interrupted or failed. '+$('status').textContent);
  if(document.hidden)throw Error('Tab was hidden.');
  const r=series.at(-1);
  if(!r.verifiedGPU)throw Error(r.fallback||'Hardware GPU path unavailable or output incomplete.');
  if(trace59.length!==r.frames*17)throw Error('Incomplete audio-code trace.');
  return r;
 }
 async function warmGPU(kind){
  if(repeating||$('go').disabled)return;
   if((Object.hasOwn(experiments64,kind)||['merge','width','hybrid','acoustic','fusion'].includes(kind))&&+$('batch59').value===0)return log('Select 2 or 4 frames first.');
  stopped=false;
  for(const [id,v] of Object.entries({device:'v2',acMode:'gpu',acKernel:'tile8-merge-int',gpuSchedule:'joint',audioMode:'gpu'}))$(id).value=v;
 gpuTest=repeating=true;series=[];const out=$('runStats');out.textContent='Preparing GPU…';
 warmTest={completed:false,warmup:null,decoderWarmups:[],runs:[],reason:null};
 try{
   let reference=kind?await compareGPU(kind):null;
   if(kind)series.length=0;
   for(let i=0;i<=5;i++){
    const r=await runVerifiedGPU(),tokens=JSON.stringify(trace59);
    reference??=tokens;
    if(tokens!==reference)throw Error('Audio codes or stop flags changed between runs.');
    if(!i)warmTest.warmup=r;else warmTest.runs.push(r);
   if(!i){
    out.textContent='Warming decoder…';$('controls').disabled=$('go').disabled=true;$('stop').hidden=false;
    for(let j=0;j<2;j++){if(stopped)throw Error('Stopped');warmTest.decoderWarmups.push((await decodeAudio(lastCodes,true)).ms)}
   }
   if(document.hidden)throw Error('Tab was hidden');
   out.textContent='Warm-up including model setup · '+warmTest.warmup.timing.includingInitMS.toFixed(1)+' ms'+warmTest.runs.map((v,j)=>'\nRun '+(j+1)+' · '+v.total.toFixed(1)+' ms · decoder '+v.decoderMS.toFixed(1)+' ms').join('');
  }
   warmTest.medianMS=median(warmTest.runs.map(v=>v.total));warmTest.completed=true;out.textContent+='\nWarm median · '+warmTest.medianMS.toFixed(1)+' ms';
 }catch(e){warmTest.reason=e.message;out.textContent+='\n'+e.message}
 finally{gpuTest=repeating=false;$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}
 }
 $('warm5').onclick=()=>warmGPU();
 $('auto59').onclick=()=>warmGPU('batch');
  $('merge62').onclick=()=>warmGPU('merge');
 $('width62').onclick=()=>warmGPU('width');
 $('tune63').onclick=()=>warmGPU('hybrid');
  $('compareAc63').onclick=()=>warmGPU('acoustic');
  $('compare64').onclick=()=>warmGPU($('benchmark64').value);
  $('compareFusion63').onclick=()=>warmGPU('fusion');
  new MutationObserver(()=>{
     for(const id of ['batch59','merge61','clock61','acProfile63','acMat63','splitNorm63','sampling64','prefill64','mat64','prefix64','benchmark64','auto59','merge62','width62','tune63','compareAc63','compareFusion63','compare64','warm5','gpu3','repeat3'])$(id).disabled=$('go').disabled;
  $('preset70').disabled=$('go').disabled||!navigator.gpu;
  for(const id of ['workers73','mixedFile73','voicesFile73','incremental72','resident73','shared73','warmDecoder73','trim73'])$(id).disabled=$('go').disabled;
  }).observe($('go'),{attributes:true,attributeFilter:['disabled']});
 $('mixedFile73').onchange=()=>{modelKey=null;};
 $('voicesFile73').onchange=()=>{
  for(const name of Object.keys(voices))voices[name]=packagedVoices73[name];
  if(backbone instanceof TurboGPU)backbone.prefix64=null;
 };
  // Automatic speed mode. Settings changed since it last applied, by hand or by a
  // tuning button, belong to the user: the mode becomes Custom and leaves them be.
  const Auto90=V90AutoMode;
  // Generate sits between the two groups of settings, which lock together.
  new MutationObserver(()=>{$('controls90').disabled=$('controls').disabled}).observe($('controls'),{attributes:true,attributeFilter:['disabled']});
  let found90={mode:'cpu',reason:'Not checked yet'},applied90=null,sessionFailure90=null;
  const completed90={gpu:0,cpu:0};
  const storage90=()=>{try{return localStorage}catch{return null}};
  const snapshot90=()=>JSON.stringify(Object.keys(Auto90.SETTINGS.gpu).map(id=>$(id).value));
  function apply90(mode,reason){
   for(const [id,value] of Object.entries(Auto90.SETTINGS[mode]))$(id).value=value;
   applied90=snapshot90();
   $('modeInfo90').textContent='Using '+{gpu:'GPU',cpu:'CPU'}[mode]+(reason?' · '+reason:'');
   return mode;
  }
  function custom90(){$('mode90').value='custom';$('modeInfo90').textContent='';applied90=null;}
  function chooseAuto90(){
   const choice=sessionFailure90?{mode:'cpu',reason:'The graphics card failed · '+sessionFailure90}:Auto90.choose(found90,Auto90.read(storage90(),found90.key));
   return apply90(choice.mode,choice.reason);
  }
  async function detect90(){
   found90=await Auto90.probe({power:$('power').value});
   if($('mode90').value==='auto')chooseAuto90();
  }
  $('mode90').onchange=()=>{
   const mode=$('mode90').value;
   if(mode==='auto'){sessionFailure90=null;chooseAuto90();}
   else if(mode==='custom'){custom90();$('advanced90').open=true;}
   else apply90(mode);
  };
  $('power').addEventListener('change',()=>{sessionFailure90=null;detect90();});
  for(const id of Object.keys(Auto90.SETTINGS.gpu))$(id).addEventListener('change',()=>{
   if(id==='device')for(const [key,value] of Object.entries(Auto90.SETTINGS[onGPU90()?'gpu':'cpu']))if(key!=='device')$(key).value=value;
   unify90();
   custom90();
  });
  // Every stage runs on the device chosen for the backbone. A GPU and CPU mix was
  // slower than plain CPU on phones and far slower than full GPU everywhere.
  const onGPU90=()=>['v2','gpu','original'].includes($('device').value);
  function unify90(){
   $('acMode').value=$('audioMode').value=onGPU90()?'gpu':'cpu';
   if(!onGPU90()){$('gpuSchedule').value='separate';$('batch59').value='0';}
  }
  // A lost device can leave its cleanup unresolved, so CPU does not wait for it.
  async function leaveGPU90(){
   for(const engine of engines.splice(0))try{engine.dispose()}catch{}
   try{backbone?.close?.()}catch{}
   backbone=null;modelKey=null;
   await Promise.race([Promise.resolve().then(releaseGPUDecoder75).catch(()=>{}),new Promise(resolve=>setTimeout(resolve,1000))]);
  }
 $('go').onclick=async(event)=>{
 if(applied90&&snapshot90()!==applied90)custom90();
 const auto90=$('mode90').value==='auto'&&(event?.isTrusted||event?.retry90)?chooseAuto90():null;
 unify90();
 const recover90=onGPU90()&&(event?.isTrusted||event?.retry90);
 let retry90=null,canRetry90=false;
 if(!repeating){warmTest=null;series=[];$('runStats').textContent=''}
 const bits=4,name=$('voice').value,device=$('device').value,seed=+$('seed').value,temp=+$('temp').value;
  if(!$('seed').reportValidity()||!$('temp').reportValidity()||!temp)return;
  const requestedAt=performance.now();
  $('stopPlayback70').onclick();
  const live=$('live70').checked&&(event?.isTrusted||event?.live70),changes90=visibilityChanges;
    // WASM can choose different rounding kernels for long and chunked inputs.
   const mode=live&&navigator.gpu&&audioMode().value==='gpu'&&+$('batch59').value>0&&device==='v2'&&$('acMode').value==='gpu'&&$('gpuSchedule').value==='joint'&&$('acKernel').value==='tile8-merge-int'?$('incremental72').value:'0';
   const hybrid=mode==='hybrid',step=hybrid?0:+mode,incremental=hybrid||step>0;
   const setup=$('shared73').value,shared=setup==='wgsl'?'wgsl':setup==='shared';
   const resident=$('resident73').checked,trim=live&&$('trim73').checked;
   const playback=playback70=incremental?new WorkletPlayback72(live):new SentencePlayback70(live);
   let hold90=null,playbackReady,firstStream,streamPreparation,decoderPreparation;
  if(live){
   $('stopPlayback70').hidden=false;
    playbackReady=playback.prime();
  }
   const runState={cancelled:false};activeGeneration70=runState;window.__v88ActiveGeneration70=runState;
   stopped=false;window.v2Stopped=false;$('controls').disabled=$('go').disabled=true;$('stop').hidden=false;
 try{
   const parts=read();if(!parts.length)throw Error('Enter a sentence.');
     canRetry90=true;
     const initStart=performance.now();
     setAssetWorkers73(+$('workers73').value);
    const gpuAudio=audioMode().value==='gpu';
     const warm=gpuAudio&&$('warmDecoder73').checked;
     const preparationStats={warmup:warm};
     await releaseStreamDecoders73(step?streamKey73(true,resident,shared):null);
     if((!gpuAudio||step&&parts.length===1&&!warm)&&audioGPU){
      const unused=audioGPU;
      audioGPU=null;
      await unused.release();
     }
     const decoderWarm=gpuAudio?!!audioGPU:!!decoder;
     streamPreparation=step?playbackReady.then(ready=>ready?openStreamDecoder72(true,log,resident,shared):null):null;
     streamPreparation?.catch(()=>{});
     if((!step||warm)&&(!decoderWarm||warm)){
      decoderPreparation=step?streamPreparation.catch(()=>null).then(()=>prepareFullDecoder73(gpuAudio,warm,log,preparationStats)):
       prepareFullDecoder73(gpuAudio,warm,log,preparationStats);
     }
     const startup={};
     if($('acMode').value==='gpu'&&navigator.gpu&&!engines.some(g=>g.variant===$('acKernel').value&&g.shared===backbone&&!g.error&&!backbone?.failed)){
      acousticPayload71=bytes('acoustic');
      acousticPayload71.catch(()=>{});
     }
      await loadVoice73(name,$('voicesFile73').files[0]);
      await init(bits,device,log,startup);
   if(backbone instanceof TurboGPU&&device==='v2'&&!event?.skipHybridCache){
    if($('projectionMode63').value==='auto')await backbone.restoreHybrid63();
    if($('projectionMode63').value==='manual'&&!backbone.hybrid)$('projectionMode63').value='baseline';
   }
   const modelInitMS=performance.now()-initStart;
  const settings=gpuSettings();
 acBench=[];jointBench=[];trace59=[];generationId++;$('stats61').textContent='';$('tune57').disabled=$('compareJointKernels').disabled=$('compareSchedule').disabled=true;$('prof60').disabled=$('compareAc').disabled=$('compareAudio').disabled=$('saveProfile').disabled=true;$('acStats').textContent='Ready to compare after generation. Previous comparisons remain in the JSON with their original generation ID.';$('audioStats').textContent='';
   profile={modelInitMS,decoderSetup:[],acousticSetup:[],schedule:$('gpuSchedule').value,jointGPU:0,jointFrames:0,jointCalls:[],acousticCalls:[],acousticMode:$('acMode').value,acousticGPU:0,acousticGPUFrames:0,decoderRuns:[],prompt:0,generation:0,embeddings:0,acoustic:0,projections:0,sampling:0,decoder:0,frames:0,calls:[],cpu:{phases:{},wasmStats:null},cpuScheduler84:globalThis.V84CpuScheduler?.executionPlan(parts.length,{device,requested:globalThis.V80_CPU_THREADS,wasmThreads:globalThis.V80_CPU_THREADS})??null,acousticKernel83:globalThis.V83AcousticKernel?.version??null,adaptiveSettings89:globalThis.__v80RuntimeSnapshot?.().adaptiveSettings89??null,cpuLayout86:globalThis.__v80RuntimeSnapshot?.().cpuLayout86??null};
   const start=performance.now(),ys=[];let ended=true;
      const stream=live&&(incremental?!!playback.context:playback.context?.state==='running');
   const width=event?.serialSentences?1:Math.min(+$('sentences69').value,8);
    const pausePrevious=()=>document.querySelectorAll('audio').forEach(audio=>audio.pause());
     const startWorklet=samples=>{
      // The first sentence is streamed while later sentences are still being
      // synthesized serially. Starting playback from that short prefix can
      // drain the ring before the next sentence is ready. Keep the ring queued
      // for multi-sentence input; append() starts it after sentence two arrives.
      if(parts.length>1&&next===0)return;
      pausePrevious();playback.startAt(samples,requestedAt);
     };
     let trimmedSamples=0,scannedSamples=0,atQuietPrefix=true,playedPCM=false;
     // Complete-sentence playback only; stateful modes manage their own buffer.
     hold90=live&&!incremental&&parts.length>1?new PlaybackHold90({playback,parts,startedAt:start,onStart:pausePrevious}):null;
     const enqueueFirst=(samples,gap)=>{
       if(samples.length&&playback.firstPCMMS==null)playback.firstPCMMS=performance.now()-requestedAt;
       if(trim&&next===0&&atQuietPrefix&&scannedSamples<trimLimit73){
        const skip=quietPrefix73(samples.subarray(0,trimLimit73-scannedSamples));
        atQuietPrefix=skip===samples.length;
        scannedSamples+=skip;
        trimmedSamples+=skip;
        samples=samples.subarray(skip);
       }
       if(!samples.length)return;
       if(hold90){hold90.add(samples,requestedAt,gap);return;}
       if(!playback.node&&!playedPCM&&playback.context?.state==='running')pausePrevious();
       playedPCM=true;
     playback.enqueue(samples,requestedAt,gap);
     };
    const append=({y,ended:stop,published=0})=>{
     if(stopped)return;
      if(next===0&&firstStream&&published===0&&profile.streaming?.error){trimmedSamples=scannedSamples=0;atQuietPrefix=true;}
      if(published<y.length)enqueueFirst(y.subarray(published));
     if(playback.node){
      playback.enqueue(new Float32Array(next<parts.length-1?7200:0),requestedAt);
       if(!playback.started&&(parts.length===1||next>0||profile.streaming?.error))startWorklet(0);
     }
    if(ys.length)ys.push(new Float32Array(7200));
    ys.push(y);ended&&=stop;
   };
   let next=0;
    const synthesizeOne=async()=>{
      if(next===0&&stream&&incremental&&canBatch59()){
       const options={playback,ready:playbackReady,requestedAt,abort:()=>stopped,enqueue:enqueueFirst,start:startWorklet};
       firstStream=hybrid?new HybridPreview73({...options,preparation:decoderPreparation??Promise.resolve({ok:true}),trim}):
        new FirstSentenceStream72({...options,step,preparation:streamPreparation,useGPU:gpuAudio});
      }
     append(await speak(parts[next],name,seed+next,temp,log,()=>stopped,decoderPreparation,next===0?firstStream:null));
     next++;
    };
   if(stream&&width>1&&parts.length>1&&canBatch69())await synthesizeOne();
   if(width>1&&parts.length-next>1&&canBatch69()&&!stopped){
    const offset=next;
    let decodeError;
    let decodeTail;
    const schedule=results=>{
     // A single ordered decoder chain can run while the GPU generates later sentences.
     if(decodeTail||decodeError||stopped||!results[next-offset])return;
     decodeTail=(async()=>{
      while(!stopped&&!decodeError&&results[next-offset]){
       const {frames,ended}=results[next-offset];
       append({y:await decodeFrames(frames,log,decoderPreparation),ended});
       next++;
      }
     })().catch(error=>{decodeError=error;}).finally(()=>{decodeTail=null;});
    };
    try{
     const results=await generateSentences69(parts.slice(offset),name,seed+offset,temp,width,()=>stopped,schedule);
     await decodeTail;
     schedule(results);
    }
    catch(error){
     if(!stopped){profile.sentenceFallback=error.message;log('Using serial sentence generation');}
    }
    await decodeTail;
    if(decodeError)throw decodeError;
   }
   while(next<parts.length&&!stopped)await synthesizeOne();
 if(stopped)return log('Generation stopped.');
 const seconds=(performance.now()-start)/1000,y=new Float32Array(ys.reduce((s,a)=>s+a.length,0));let j=0;
 for(const a of ys){y.set(a,j);j+=a.length}
 const length=y.length/48000,p=$('r'+bits),old=p.querySelector('audio');
 if(old){old.pause();URL.revokeObjectURL(old.src)}
 p.innerHTML='<b>SuperLite B</b><p></p><small></small><canvas width="720" height="96"></canvas><audio controls></audio><a>Save WAV ↓</a>';
 p.querySelector('p').textContent=$('reading').textContent.slice(10);
 p.querySelector('small').textContent=name+' · '+({'v2':'V3 · '+(backbone.choice?.label||'V1'),'gpu':'Optimized GPU','original':'Original GPU','cpu':'Optimized CPU','classic':'Original CPU'})[device]+' · seed '+seed+' · T '+temp+' · '+length.toFixed(2)+' s audio in '+seconds.toFixed(2)+' s ('+(length/seconds).toFixed(2)+'× real time)'+(ended?'':' · Frame limit reached');
 const total=seconds*1000,partsMS=profile.jointGPU+profile.acousticGPU+profile.prompt+profile.generation+profile.embeddings+profile.acoustic+profile.projections+profile.sampling+profile.decoder;
 const calls=profile.calls,ms=v=>v==null?'n/a':v.toFixed(2);
 const gpu=calls.length&&calls.every(c=>c.gpu!=null)?calls.reduce((s,c)=>s+c.gpu,0):null;
 const span=calls.length&&calls.every(c=>c.submitThroughMap!=null)?calls.reduce((s,c)=>s+c.submitThroughMap,0):null;
 lastCompletedGeneration=generationId;
 const sum=(arr,key)=>arr.reduce((n,v)=>n+v[key],0);
  const timing={modelInitMS,includingInitMS:total+modelInitMS,acousticOpenMS:sum(profile.acousticSetup,'ms'),cacheMisses:profile.acousticSetup.filter(x=>!x.reused).length,decoderOpenMS:sum(profile.decoderSetup,'ms'),jointWallMS:sum(profile.batches||profile.jointCalls,'wall'),jointBookkeepingMS:sum(profile.jointCalls,'bookkeepingMS'),encodeMS:sum(profile.jointCalls,'encodeMS'),mapMS:profile.batches?sum(profile.batches,'wait'):sum(profile.jointCalls,'submitThroughMap'),hostReadMS:sum(profile.jointCalls,'hostRead'),jointComputeMS:profile.jointCalls.length&&profile.jointCalls.every(x=>x.backboneGPU!=null&&x.acousticGPU!=null)?sum(profile.jointCalls,'backboneGPU')+sum(profile.jointCalls,'acousticGPU'):null};
   const speechSample=speechOnset73(ys[0]);
   const speechTiming=()=>({firstOutputEstimateMS:playback.firstOutputEstimateMS??null,
    speechOutputEstimateMS:speechSample==null||playback.firstOutputEstimateMS==null?null:playback.firstOutputEstimateMS+Math.max(0,speechSample-trimmedSamples)/48});
   Object.assign(timing,{decoderReadyMS:decoderWarm?0:preparationStats.readyMS??null,firstPCMMS:playback.firstPCMMS??null,
    firstAudioAfterInitMS:playback.firstPCMMS==null?null:Math.max(0,playback.firstPCMMS-modelInitMS),
    ...speechTiming(),speechOffsetMS:speechSample==null?null:speechSample/48,trimmedSamples,
    speechDetection:{rms:speechThreshold73,windowSamples:speechWindow73,sustainedWindows:speechWindows73},decoderPreparation:preparationStats,
     playbackRequested:!!live,underruns:playback.underruns,playbackHold90:hold90?{released:hold90.released,heldMS:hold90.heldMS,silenceMS:hold90.silenceMS}:null,
     requestWallMS:performance.now()-requestedAt,assetSources:{...assetSources70},startup,streaming:profile.streaming??null,
       playbackBuffer:incremental?{buffered:playback.buffered,highWater:playback.highWater,minBuffer:playback.minBuffer,underrunEvents:playback.underrunEvents??[],error:playback.error??null}:null});
  const fallback=profile.sentenceFallback||profile.sentenceWorkerFallback||profile.batchFallback||null;
   series.push({settings,batch:profile.batch||0,batches:profile.batches,batchSegments:profile.batchSegments,decoderSetup:profile.decoderSetup,selectionSource:backbone.selectionSource,backboneKernel:backbone.choice?.label,generationId,total,requestedGPU:gpuTest,verifiedGPU:!fallback&&ended&&profile.frames>0&&profile.jointFrames===profile.frames&&profile.acKernel==='tile8-merge-int'&&profile.decoderRuns.every(r=>r.provider==='WebGPU + WASM'&&r.adapter&&!r.adapter.fallback)&&!backbone.info?.software,fallback,frames:profile.frames,mode:profile.jointFrames?'joint':profile.acousticGPUFrames?'gpu':'cpu',kernel:profile.acKernel,decoder:profile.decoderRuns.map(x=>x.provider).join(', '),decoderMS:profile.decoder,timing});
          if(auto90){
           const failure=event.retry90??(auto90==='cpu'?null:fallback);
           if(failure){sessionFailure90=String(failure).slice(0,120);Auto90.recordFailure(storage90(),found90,failure);}
           // First runs include compilation; hidden pages are throttled.
           else if(completed90[auto90]++&&ended&&length>1.5&&!document.hidden&&changes90===visibilityChanges)Auto90.recordSpeed(storage90(),found90,auto90,length/seconds);
          }
          const report={autoMode90:auto90?{mode:auto90,reason:$('modeInfo90').textContent,recoveredFrom:event.retry90??null}:event?.retry90?{mode:null,reason:$('modeInfo90').textContent,recoveredFrom:event.retry90}:null,timing,series,generationId,version:'Turbo GPU V8.0 CPU/WASM',date:new Date().toISOString(),device,preference:$('power').value,adapter:backbone.info,browser:navigator.userAgent,tuning:backbone.stats,units:'ms',total,audioSeconds:length,realTime:length/seconds,ended,voice:name,seed,temp,segments:parts.length,settings,profile,acousticCodes:profile.acousticCodes??null,stopFlags:profile.stopFlags??null,other:total-partsMS,gpuCompute:gpu,submitThroughMap:span};
          globalThis.__v80LastReport=report;
 $('summary').textContent=Object.entries({'Prompt embeddings':profile.embeddings,'Prompt backbone':profile.prompt,'Frame backbone':profile.generation,'Joint backbone + acoustic':profile.jointGPU,'GPU acoustic incl. scoring':profile.acousticGPU,'CPU acoustic inference':profile.acoustic,'Output projections':profile.projections,'Token sampling':profile.sampling,'Decoder':profile.decoder,'Other and scheduling':total-partsMS,'Total':total,'Backbone GPU compute':gpu,'Joint GPU compute':timing.jointComputeMS,'Acoustic open':timing.acousticOpenMS,'Decoder open':timing.decoderOpenMS,'Model initialization (outside total)':modelInitMS,'Total including initialization':timing.includingInitMS,'Submit through map (included)':profile.jointFrames?timing.mapMS:span}).map(([k,v])=>k+'  '+ms(v)).join('\n');
 $('tune57').disabled=$('compareJointKernels').disabled=$('compareSchedule').disabled=!(backbone instanceof TurboGPU)||!jointBench.length;$('compareAc').disabled=!acBench.length;$('prof60').disabled=$('compareAudio').disabled=false;
 if(onGPU90()&&!jointBench.length)$('acStats').textContent=$('scheduleStats').textContent='To use these comparisons, set Joint GPU frame readback to V5.8 baseline and generate again.';$('saveProfile').disabled=false;
 $('summary').textContent+='\nDecoder path · '+profile.decoderRuns.map(r=>r.provider).join(', ');
   $('summary').textContent+='\nFirst PCM from Generate  '+ms(timing.firstPCMMS)+'\nFirst output estimate  '+ms(timing.firstOutputEstimateMS)+'\nSpeech offset in PCM  '+ms(timing.speechOffsetMS)+'\nPlayback underruns  '+timing.underruns;
         $('saveProfile').onclick=()=>{const a=document.createElement('a');a.download='Turbo-V8.0-'+(report.adapter?.vendor||device)+'-'+(report.preference||'default')+'.json';a.href=URL.createObjectURL(new Blob([JSON.stringify({...report,timing:{...timing,...speechTiming(),underruns:playback.underruns},results64,decoderProfile60,compare59,hybridTest,acousticReductionTest,acousticFusionTest,warmTest,backboneTest,decoderTest,acousticTest,scheduleTest,jointKernelTest},null,2)],{type:'application/json'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)};
 const c=p.querySelector('canvas').getContext('2d');c.fillStyle='#217058';
 for(let i=0;i<720;i+=4){let m=0;for(let k=Math.floor(i*y.length/720);k<(i+4)*y.length/720;k++)m=Math.max(m,Math.abs(y[k]));let h=1+46*Math.sqrt(m);c.fillRect(i,48-h,3,h*2)}
 const a=p.querySelector('audio'),link=p.querySelector('a');link.href=a.src=wave(y);link.download='Turbo-SuperLiteB-'+name+'-'+seed+'.wav';
  a.onplay=()=>{$('stopPlayback70').onclick();document.querySelectorAll('audio').forEach(x=>{if(x!==a)x.pause()});};
  playback.finish(()=>$('stopPlayback70').onclick());
  log((ended?'Ready · timing excludes model loading.':'Frame limit reached. Try a shorter sentence.')+(profile.sentenceFallback?' Serial fallback: '+profile.sentenceFallback:''))
      }catch(e){$('stopPlayback70').onclick();if(recover90&&canRetry90&&!stopped&&!runState.cancelled)retry90=e.message||'GPU error';log(stopped?'Generation stopped.':(device==='v2'||device==='gpu'||device==='original'?'Try CPU mode. ':'')+e.message)}
  finally{if(auto90)applied90=snapshot90();/* engine fallbacks are not user choices */hold90?.close();if(typeof __v88CloseProductionWorker==='function')__v88CloseProductionWorker();await firstStream?.cancel();await Promise.allSettled([streamPreparation,decoderPreparation]);acousticPayload71=null;profile=null;window.forceTest=false;if(!repeating){$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}if(activeGeneration70===runState)activeGeneration70=window.__v88ActiveGeneration70=null;if(runState.cancelled)log('Generation stopped.');if(!retry90)window.__v88LastStopState70={cancelled:runState.cancelled,status:$('status').textContent}}
 // Nothing is awaited between unlocking the controls above and locking them in
 // the retry, except cleanup, during which they stay locked. The failure is only
 // remembered if CPU then succeeds: a bad download or text is not the card's fault.
 if(retry90){
  $('controls').disabled=$('go').disabled=true;$('stop').hidden=false;log('The graphics card failed. Switching to CPU…');
  await leaveGPU90();
  $('stop').hidden=true;$('controls').disabled=$('go').disabled=false;
  if(stopped){log('Generation stopped.');window.__v88LastStopState70={cancelled:true,status:$('status').textContent};return;}
  if($('mode90').value==='auto')sessionFailure90=retry90.slice(0,120);
  else{$('mode90').value='cpu';apply90('cpu','The graphics card failed · '+retry90.slice(0,120));}
  await $('go').onclick({retry90,live70:live});
  if(!series.length)sessionFailure90=null;
 }
};
// Compare identical, fixed inputs and cache positions. This does not synthesize speech.
 $('device').value=navigator.gpu?'v2':'cpu';
 $('projectionMode63').onchange=()=>{
  if(!(backbone instanceof TurboGPU))return;
  backbone.hybrid=null;backbone.hybridKey63=null;
 };
 $('preset70').onclick=async()=>{
  if($('go').disabled)return;
  $('controls').disabled=$('go').disabled=true;
  try{
   await init(4,'v2',log);
   const amd=backbone.info.vendor==='amd'&&backbone.info.architecture==='gcn-4';
   const nvidia=backbone.info.vendor==='nvidia'&&backbone.info.architecture==='pascal'&&backbone.info.max>=512;
   if(!amd&&!nvidia)throw Error('No V6.9 preset for this adapter. Select GPU settings manually.');
   backbone.choice=await backbone.candidate(...(amd?[64,16]:[512,32]),false);
   const configs={qkv:32,attentionOut:64,gateUp:512,down:128};
   backbone.hybrid=amd?null:Object.fromEntries(await Promise.all(Object.entries(configs).map(async ([kind,size])=>[
    kind,await backbone.projectionCandidate63(kind,{size,width:32,accum:1,load:4,reduction:'tree'})
   ])));
   for(const [id,value] of Object.entries({device:'v2',acMode:'gpu',acKernel:'tile8-merge-int',gpuSchedule:'joint',audioMode:'gpu',
    batch59:'4',sampling64:amd?'fused':'bitonic',prefill64:amd?'8/256/32':'8/64/64',projectionMode63:amd?'baseline':'manual',
    sentences69:amd?'4':'8',mat64:'0'}))$(id).value=value;
   $('merge61').checked=true;$('clock61').checked=false;$('acMat63').checked=$('splitNorm63').checked=false;
   log('V6.9 GPU settings loaded · '+backbone.choice.label+'.');
  }catch(error){log(error.message);}
  finally{$('controls').disabled=$('go').disabled=false;}
 };
 $('reset63').onclick=()=>{
  try{
   for(const key of Object.keys(localStorage))if(key.startsWith('Turbo63/'))localStorage.removeItem(key);
   log('Hybrid tuning cache cleared.');
  }catch{log('This browser does not expose local storage.')}
  $('projectionMode63').value='baseline';$('projectionMode63').onchange();
 };
 $('manual63').onclick=async()=>{
  if($('go').disabled)return;
  $('controls').disabled=$('go').disabled=true;
  const value=id=>+$(id).value;
  try{
   const kind=$('projectionKind63').value;
   $('device').value='v2';
   await init(4,'v2',log);
   if(!(backbone instanceof TurboGPU))throw Error('WebGPU backbone unavailable.');
   const config={size:value('group63'),width:value('widthManual63'),accum:value('accum63'),load:value('load63'),reduction:$('reduction63').value};
   const choice=await backbone.projectionCandidate63(kind,config);
   const manual=$('projectionMode63').value==='manual'?backbone.hybrid:null;
   backbone.hybrid={...manual,[kind]:choice};
   $('projectionMode63').value='manual';
   log('Manual projection selected: '+kind+'.');
  }catch(e){log(e.message)}
  finally{$('controls').disabled=$('go').disabled=false}
 };
$('power').onchange=()=>{modelKey=null;$('resultsV2').textContent='Preference changed. Generate or retest.'};
$('tune').onclick=async()=>{
 stopped=false;window.v2Stopped=false;$('controls').disabled=$('go').disabled=true;$('stop').hidden=false;
 try{
  $('resultsV2').textContent='Testing this adapter…';
  window.forceTest=true;
  if(modelKey==='4v2'){
   backbone.hybrid=null;backbone.hybridKey63=null;
   if($('projectionMode63').value==='manual')$('projectionMode63').value='baseline';
   $('resultsV2').textContent=await backbone.tune(log,()=>stopped,true);
  }
  else await init(4,'v2',log);
  $('device').value='v2';log('GPU ready.')
 }catch(e){$('resultsV2').textContent=e.message;log('Select CPU or V1 to continue.');modelKey=null}
 finally{profile=null;window.forceTest=false;$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}
};
$('compare').onclick=async()=>{
 stopped=false;window.v2Stopped=false;$('controls').disabled=$('go').disabled=true;$('stop').hidden=false;
 const show=s=>$('stats').textContent=s;
 show('Measuring the backbone only. Keep this tab visible.');
 const scores=[],ref=[];let diff=0;
 try{
  for(const mode of ['original','gpu']){
   const name=mode==='gpu'?'Optimized':'Original';
   await init(4,mode,log);
   const times=[];
   for(let i=0;i<10;i++){
    if(stopped)throw Error('Benchmark stopped.');
    log(name+' · '+(i<3?'warming up':('step '+(i-2)+' / 7')));
    const vector=embedding(i+1).slice(),t=performance.now();
    const h=await backbone.run(vector,i);
    if(i>=3)times.push(performance.now()-t);
    if(mode==='original')ref.push(h);
    else for(let j=0;j<h.length;j++)diff=Math.max(diff,Math.abs(h[j]-ref[i][j]));
   }
   scores.push(times.sort((a,b)=>a-b)[3]);
   show('Original '+scores[0].toFixed(2)+' ms per step. Testing optimized shader…')
  }
  const [old,fast]=scores;
  show((backbone.label||'WebGPU')+' · Original '+old.toFixed(2)+' ms · Optimized '+fast.toFixed(2)+' ms · Speed ratio '+(old/fast).toFixed(2)+'× · Max output difference '+diff.toExponential(2)+'.');
  log('Benchmark complete.');
 }catch(e){show(e.message);log('Benchmark ended.')}
 finally{profile=null;window.forceTest=false;$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}
};

$('compareCPU').onclick=async()=>{
 stopped=false;window.v2Stopped=false;$('controls').disabled=$('go').disabled=true;$('stop').hidden=false;
 const show=s=>$('cpuStats').textContent=s;
 const repeats=+$('runs').value;
 show('Measuring full synthesis. Keep this tab visible.');
 try{
  const results=[],ph=originalReading('Xin chào, hôm nay trời đẹp quá.','').chunks[0];
  let ref,match=true;
  for(const mode of ['classic','cpu']){
   const label=mode==='cpu'?'Optimized':'Original';
   await init(4,mode,log);
   const times=[];
   for(let j=0;j<repeats;j++){
    if(stopped)throw Error('Comparison stopped.');
    const t=performance.now();
    const a=await speak(ph,'Adam',198,.8,s=>log(label+' '+(j+1)+' / '+repeats+' · '+s),()=>stopped);
    const elapsed=performance.now()-t;
    if(!a.ended)throw Error('Comparison reached the frame limit.');
    if(j||repeats===1)times.push(elapsed);
    if(!ref)ref=a.y;
    else if(ref.length!==a.y.length||!a.y.every((x,i)=>x===ref[i]))match=false;
   }
   results.push(times.sort((a,b)=>a-b)[times.length>>1]/1000);
   show('Original '+results[0].toFixed(2)+' s. Measuring optimized CPU…')
  }
  const [base,fast]=results;
  show('Original '+base.toFixed(2)+' s · Optimized '+fast.toFixed(2)+' s · Speed ratio '+(base/fast).toFixed(2)+'× · '+(match?'All output samples matched.':'Output samples differed.'));
  log('CPU comparison complete.')
 }catch(e){show(e.message);log('CPU comparison ended.')}
 finally{profile=null;window.forceTest=false;$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}
};

$('compareAudio').onclick=async()=>{
 if(!lastCodes)return;
 stopped=false;$('controls').disabled=$('go').disabled=true;$('stop').hidden=false;
 const status=$('audioStats');
 status.textContent='Comparing the last segment…';
 try{
  decoder??=await wasmSession70('decoder'); // full GPU mode never opened it
  const r=await measureAudio(lastCodes,log,()=>stopped);
  decoderTest={...r,sourceGeneration:lastCompletedGeneration,testedAt:new Date().toISOString()};
  status.textContent='CPU '+r.cpuMedian.toFixed(1)+' ms · WebGPU '+r.gpuMedian.toFixed(1)+' ms · '+r.ratio.toFixed(2)+'× · '+(r.identical?'Identical samples':r.snrDB.toFixed(1)+' dB signal-to-error ratio')+' · '+r.dispatchesPerPass+' dispatches per pass.';
  log('Comparison complete. Save the JSON report below.')
 }catch(e){decoderTest={error:e.message,sourceGeneration:lastCompletedGeneration,testedAt:new Date().toISOString()};status.textContent=e.message;log('Comparison ended.')}
 finally{$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}
};

startSea().then(()=>{
 try{$('dict').value=localStorage.turboDict||''}catch{}
 $('dict').oninput=()=>{try{localStorage.turboDict=$('dict').value}catch{}read()};
 $('line').oninput=read;read();return detect90()
}).then(()=>{
 $('controls').disabled=$('go').disabled=false;log('Ready · models load on first use.')
}).catch(e=>log(e.message))
const engines=[];let acBench=[],jointBench=[],acousticTest=null,scheduleTest=null,jointKernelTest=null,acDevice,generationId=0,lastCompletedGeneration=0;
const shareGPU=()=>backbone instanceof TurboGPU&&$('gpuSchedule').value!=='separate';
 async function openAc(variant=$('acKernel').value,share=shareGPU(),splitNorm=false){
 const power=$('power').value,shared=share&&backbone instanceof TurboGPU?backbone:null;
 const t=performance.now();
  const i=engines.findIndex(g=>g.power===power&&g.variant===variant&&g.shared===shared&&g.splitNorm===splitNorm&&!g.error&&!shared?.failed);
 if(i>=0){const g=engines.splice(i,1)[0];engines.unshift(g);if(profile)profile.acousticSetup.push({reused:true,ms:performance.now()-t});return g}
 for(let j=engines.length-1;j>=0;j--){const g=engines[j];if(g.error||g.power!==power||(g.shared&&g.shared!==backbone))engines.splice(j,1)[0].dispose()}
 while(engines.length>=2)engines.pop().dispose();
  const g=new AcousticGPU();g.power=power;g.splitNorm=splitNorm;
  try{await g.init(variant,shared,splitNorm);engines.unshift(g);return g}catch(e){g.dispose();throw e}
 finally{if(profile)profile.acousticSetup.push({reused:false,ms:performance.now()-t})}
}
function rememberAc(h,hist,rand,temp){
 const frame=profile.acIndex=(profile.acIndex||0)+1;
 if(frame<=32||frame%10===0)acBench[Math.min(frame-1,31)]={frame,h:h.slice(),hist:hist.map(v=>v.slice()),rand,temp};
}
function pushCodes(codes,hist){codes.forEach((id,i)=>{hist[i].push(id);if(hist[i].length>64)hist[i].shift()})}
window.frameStep=async function(input,pos,hist,rng,temp,log){
 if(!profile){const h=await backbone.run(input,pos);return acoustic(h,hist,rng,temp)}
 const rand=Array.from({length:16},()=>rng());
 if(!pos)jointBench=[];
 if(backbone instanceof TurboGPU&&jointBench.length<32)jointBench.push({input:input.slice(),pos,hist:hist.map(v=>v.slice()),rand,temp});
 if($('gpuSchedule').value==='joint'&&$('acMode').value==='gpu'&&backbone instanceof TurboGPU){
  const t=performance.now();
  try{
    const g=await openAc(),ready=performance.now(),r=await g.runJoint(backbone,input,pos,hist,rand,temp,$('clock61').checked);
   rememberAc(r.h,hist,rand,temp);pushCodes(r.codes,hist);
   profile.jointFrames++;profile.acousticGPUFrames++;profile.acKernel=g.variant;profile.acAdapter=g.info;
   const done=performance.now();profile.jointGPU+=done-t;
   profile.jointCalls.push({openMS:ready-t,bookkeepingMS:done-ready-r.wall,encodeMS:r.wall-r.submitThroughMap-r.hostRead,rows:input.length/H,position:pos,wall:r.wall,backboneGPU:r.backboneGPU,acousticGPU:r.acousticGPU,submitThroughMap:r.submitThroughMap,hostRead:r.hostRead});
   profile.calls.push({rows:input.length/H,position:pos,wall:null,gpu:r.backboneGPU,submitThroughMap:null,joint:true});
   trace59.push(...r.codes,Number(r.end));return [r.codes,r.end]
  }catch(e){$('scheduleStats').textContent='GPU failed · '+e.message;throw e}
 }
 const bt=performance.now(),h=await backbone.run(input,pos);
 const wall=performance.now()-bt;profile[pos?'generation':'prompt']+=wall;
 profile.calls.push({rows:input.length/H,position:pos,wall,gpu:backbone.gpuMS??null,...backbone.io});
 let j=0;return acousticStep(h,hist,()=>rand[j++],temp,log)
};
window.acousticStep=async function acousticStep(h,hist,rng,temp,log){
 if(!profile||!temp)return acoustic(h,hist,rng,temp);
 const rand=Array.from({length:16},()=>rng());
 rememberAc(h,hist,rand,temp);
 if($('acMode').value==='gpu'){
  const t=performance.now();
  try{
   const g=await openAc(),out=await g.run(h,hist,rand,temp);
   profile.acKernel=g.variant;profile.acAdapter=g.info;profile.acousticGPUFrames++;profile.acShared=!!g.shared;profile.acousticCalls.push({frame:profile.acIndex,wall:performance.now()-t,gpu:g.gpuMS??null});
   pushCodes(out[0],hist);
   return out
  }catch(e){$('acStats').textContent='GPU failed · '+e.message;throw e}
  finally{profile.acousticGPU+=performance.now()-t}
 }
 let i=0;return acoustic(h,hist,()=>rand[i++],temp)
}
$('compareAc').onclick=async()=>{
 stopped=false;$('controls').disabled=$('go').disabled=true;$('stop').hidden=false;
 const status=$('acStats');status.textContent='Warming up both engines…';
 try{
  const cpu=[],refs=[],variants=[];
  const median=x=>{const v=x.slice().sort((a,b)=>a-b);return(v[(v.length-1)>>1]+v[v.length>>1])/2};
  for(const [i,s] of [acBench[0],...acBench].entries()){
   if(stopped)throw Error('Stopped');
   let j=0;const hist=s.hist.map(v=>v.slice()),t=performance.now();
   const out=await acoustic(s.h,hist,()=>s.rand[j++],s.temp);
   if(i){cpu.push(performance.now()-t);refs.push(out)}
  }
  const cpuMedian=median(cpu);
  for(const variant of ['tile8','tile8-int','tile8-comp','tile16-int','tile4-int']){
   const gpu=[],checks=[];let g;
   try{
    status.textContent='Preparing '+variant+'…';
    g=await openAc(variant);
    await g.run(acBench[0].h,acBench[0].hist,acBench[0].rand,acBench[0].temp);
    for(const [i,s] of acBench.entries()){
     if(stopped)throw Error('Stopped');
     const t=performance.now(),b=await g.run(s.h,s.hist,s.rand,s.temp),a=refs[i];
     gpu.push(performance.now()-t);
     checks.push({frame:s.frame,matched:a[0].filter((v,k)=>v===b[0][k]).length,stopMatch:a[1]===b[1],firstMismatch:a[0].findIndex((v,k)=>v!==b[0][k])});
     status.textContent='Checking '+variant+' · frame '+(i+1)+' of '+acBench.length;
    }
    const gpuMedian=median(gpu),ratio=cpuMedian/gpuMedian,matched=checks.reduce((n,c)=>n+c.matched,0),stopMatches=checks.filter(c=>c.stopMatch).length,ok=checks.every(c=>c.matched===16&&c.stopMatch);
    variants.push({variant,adapter:g.info,dispatches:g.ops.length,gpu,gpuMedian,ratio,matched,total:checks.length*16,stopMatches,ok,checks});
   }catch(e){variants.push({variant,error:e.message});if(stopped)throw e}
  }
  const valid=variants.filter(v=>!v.error).sort((a,b)=>a.gpuMedian-b.gpuMedian);
  const best=valid.find(v=>v.ok&&v.gpuMedian<.95*cpuMedian);
  const fastest=valid[0],preferred=best||valid.find(v=>v.ok)||fastest;
  let selected=best?'gpu':'cpu',setupError=null;
  if(best){
   try{status.textContent='Warming selected GPU kernel…';const g=await openAc(best.variant);await g.run(acBench[0].h,acBench[0].hist,acBench[0].rand,acBench[0].temp)}
   catch(e){selected='cpu';setupError=e.message}
  }
  acousticTest={sourceGeneration:lastCompletedGeneration,testedAt:new Date().toISOString(),preference:$('power').value,cpu,cpuMedian,variants,selected,selectedVariant:selected==='gpu'?best.variant:null,fastestVariant:fastest?.variant||null,preferredGPUVariant:preferred?.variant||null,setupError};
  if(preferred)$('acKernel').value=preferred.variant;
  status.textContent='CPU '+cpuMedian.toFixed(2)+' ms/frame\n'+variants.map(v=>v.error?v.variant+' · '+v.error:v.variant+' · '+v.gpuMedian.toFixed(2)+' ms · '+v.dispatches+' dispatches · '+v.matched+'/'+v.total+' codes · '+v.stopMatches+'/'+v.checks.length+' stop flags').join('\n')+(preferred?'\nSelected kernel · '+preferred.variant:'')+(setupError?' · '+setupError:'');
  status.style.whiteSpace='pre-line';

 }catch(e){acousticTest={error:e.message,sourceGeneration:lastCompletedGeneration,testedAt:new Date().toISOString()};status.textContent=e.message}
 finally{$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}
};

$('compareSchedule').onclick=async()=>{
 if(!(backbone instanceof TurboGPU)||!jointBench.length)return;
 stopped=false;$('controls').disabled=$('go').disabled=true;$('stop').hidden=false;
 const status=$('scheduleStats'),kernel=$('acKernel').value,variants=[],outputs={};
 const median=x=>{const v=x.slice().sort((a,b)=>a-b);return(v[(v.length-1)>>1]+v[v.length>>1])/2};
 const frame=async(g,f,mode)=>{
  if(mode==='joint')return g.runJoint(backbone,f.input,f.pos,f.hist,f.rand,f.temp);
  const t=performance.now(),h=await backbone.run(f.input,f.pos),mid=performance.now(),bbGPU=backbone.gpuMS;
  const [codes,end]=await g.run(h,f.hist,f.rand,f.temp);
  return {codes,end,h,wall:performance.now()-t,backboneWall:mid-t,acousticWall:performance.now()-mid,backboneGPU:bbGPU,acousticGPU:g.gpuMS??null}
 };
 try{
  for(const mode of ['separate','shared','joint']){
   try{
    status.textContent='Preparing '+mode+' · '+kernel;
    const g=await openAc(kernel,mode!=='separate');
    await frame(g,jointBench[0],mode); // warm up the prompt; every trial starts again at position zero
    const result=[];
    for(const [i,f] of jointBench.entries()){
     if(stopped)throw Error('Stopped');
     status.textContent=mode+' · frame '+(i+1)+' / '+jointBench.length;
     result.push(await frame(g,f,mode));
    }
    outputs[mode]=result;
    const times=result.map(r=>r.wall),total=times.reduce((a,b)=>a+b,0);
    variants.push({mode,times,total,median:median(times),promptMS:times[0],frameMedian:median(times.slice(1).length?times.slice(1):times),submissionsPerFrame:mode==='joint'?1:2,backboneGPU:result.map(r=>r.backboneGPU),acousticGPU:result.map(r=>r.acousticGPU),backboneWall:result.map(r=>r.backboneWall??null),acousticWall:result.map(r=>r.acousticWall??null)});
   }catch(e){variants.push({mode,error:e.message});if(stopped)throw e}
  }
  const baseline=outputs.separate;if(!baseline)throw Error('Separate GPU baseline unavailable');
  const refs=[],cpuTimes=[],cpuBackboneTimes=[],cpuHybridTimes=[];
  const cpuFrame=async(f)=>{
   const t=performance.now(),h=await backbone.run(f.input,f.pos),mid=performance.now();
   let j=0;const ref=await acoustic(h,f.hist.map(v=>v.slice()),()=>f.rand[j++],f.temp),end=performance.now();
   return {h,ref,acoustic: end-mid,backbone:mid-t,wall:end-t};
  };
  status.textContent='Warming GPU backbone + CPU acoustic…';
  await cpuFrame(jointBench[0]);
  for(const [i,f] of jointBench.entries()){
   if(stopped)throw Error('Stopped');
   status.textContent='CPU acoustic reference · frame '+(i+1)+' / '+jointBench.length;
   const r=await cpuFrame(f);
   if(r.h.some((x,k)=>Math.abs(x-baseline[i].h[k])>.001))throw Error('Backbone reference differs');
   refs.push(r.ref);cpuTimes.push(r.acoustic);cpuBackboneTimes.push(r.backbone);cpuHybridTimes.push(r.wall);
  }
  for(const v of variants){
   if(v.error)continue;
   const r=outputs[v.mode];let matched=0,stops=0,delta=0,baselineMatches=0;
   for(const [i,f] of r.entries()){
    matched+=refs[i][0].filter((id,k)=>id===f.codes[k]).length;stops+=Number(refs[i][1]===f.end);
    baselineMatches+=baseline[i].codes.filter((id,k)=>id===f.codes[k]).length;
    for(let j=0;j<H;j++)delta=Math.max(delta,Math.abs(f.h[j]-baseline[i].h[j]));
   }
   Object.assign(v,{matched,codeTotal:r.length*16,stopMatches:stops,frameTotal:r.length,baselineMatches,hiddenDelta:delta,ok:matched===r.length*16&&stops===r.length&&delta<=.001});
  }
  const cpuHybridTotal=cpuHybridTimes.reduce((n,v)=>n+v,0);
  const base=variants.find(v=>v.mode==='separate'),valid=variants.filter(v=>!v.error&&v.ok).sort((a,b)=>a.total-b.total);
  const best=valid[0];
  const chosen=best&&(best.mode==='separate'||best.total<base.total*.97||!base.ok)?best:(base.ok?base:null);
  let selected=chosen?.mode||'separate',setupError=null;
  const useGPU=!!chosen&&chosen.total<cpuHybridTotal*.95;
  if(useGPU){
   try{const g=await openAc(kernel,selected!=='separate');await frame(g,jointBench[0],selected)}
   catch(e){setupError=e.message;selected='separate'}
  }
  $('gpuSchedule').value=selected;
  scheduleTest={sourceGeneration:lastCompletedGeneration,testedAt:new Date().toISOString(),kernel,preference:$('power').value,adapter:backbone.info,cpuAcousticTimes:cpuTimes,cpuBackboneTimes,cpuHybridTimes,cpuHybridTotal,variants,selectedSchedule:selected,selectedAcoustic:$('acMode').value,setupError};
  status.style.whiteSpace='pre-line';
  status.textContent='CPU acoustic + GPU backbone · '+cpuHybridTotal.toFixed(1)+' ms\n'+variants.map(v=>v.error?v.mode+' · '+v.error:v.mode+' · '+v.total.toFixed(1)+' ms total · '+v.frameMedian.toFixed(2)+' ms/frame · '+v.matched+'/'+v.codeTotal+' codes').join('\n')+'\nNext GPU run: '+selected+(setupError?' · '+setupError:'');
 }catch(e){scheduleTest={error:e.message,sourceGeneration:lastCompletedGeneration};status.textContent=e.message}
 finally{$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}
};

$('compareJointKernels').onclick=async()=>{
 if(!(backbone instanceof TurboGPU)||!jointBench.length)return;
 stopped=false;$('controls').disabled=$('go').disabled=true;$('stop').hidden=false;
 const status=$('jointStats'),variants=[],refs=[],cpuTimes=[];
 status.style.whiteSpace='pre-line';
 const median=x=>{const v=x.slice().sort((a,b)=>a-b);return(v[(v.length-1)>>1]+v[v.length>>1])/2};
 const cpuFrame=async(f)=>{
  const t=performance.now(),h=await backbone.run(f.input,f.pos);let j=0;
  const [codes,end]=await acoustic(h,f.hist.map(v=>v.slice()),()=>f.rand[j++],f.temp);
  return {h,codes,end,wall:performance.now()-t}
 };
 const test=async(kernel,trial)=>{
  status.textContent='Preparing '+kernel+' · trial '+trial;
  const g=await openAc(kernel,true),first=jointBench[0];
  await g.runJoint(backbone,first.input,first.pos,first.hist,first.rand,first.temp);
  const times=[],bb=[],ac=[],maps=[];let matched=0,stops=0,hiddenDelta=0;
  const checks=[];
  for(const [i,f] of jointBench.entries()){
   if(stopped)throw Error('Stopped');
   status.textContent=kernel+' · trial '+trial+' · frame '+(i+1)+' / '+jointBench.length;
   const r=await g.runJoint(backbone,f.input,f.pos,f.hist,f.rand,f.temp),ref=refs[i];
   times.push(r.wall);bb.push(r.backboneGPU);ac.push(r.acousticGPU);maps.push(r.submitThroughMap);
   const m=ref.codes.filter((v,j)=>v===r.codes[j]).length,stopMatch=ref.end===r.end;
   matched+=m;stops+=Number(stopMatch);
   for(let j=0;j<H;j++)hiddenDelta=Math.max(hiddenDelta,Math.abs(ref.h[j]-r.h[j]));
   checks.push({frame:i+1,matched:m,stopMatch,firstMismatch:ref.codes.findIndex((x,k)=>x!==r.codes[k])});
  }
  const total=times.reduce((a,b)=>a+b,0);
  return {trial,dispatches:g.ops.length,total,frameMedian:median(times.slice(1).length?times.slice(1):times),times,backboneGPU:bb,acousticGPU:ac,submitThroughMap:maps,matched,codeTotal:refs.length*16,stopMatches:stops,frames:refs.length,hiddenDelta,checks,ok:matched===refs.length*16&&stops===refs.length&&hiddenDelta<=.001}
 };
 const summarize=v=>{
  v.total=median(v.trials.map(t=>t.total));v.frameMedian=median(v.trials.map(t=>t.frameMedian));
  const gpu=v.trials.flatMap(t=>t.acousticGPU).filter(x=>x!=null);v.acousticGPUMedian=gpu.length?median(gpu):null;
  v.dispatches=v.trials[0].dispatches;
  v.matched=v.trials.reduce((n,t)=>n+t.matched,0);v.codeTotal=v.trials.reduce((n,t)=>n+t.codeTotal,0);v.ok=v.trials.every(t=>t.ok);
 };
 try{
  status.textContent='Warming CPU acoustic reference…';await cpuFrame(jointBench[0]);
  for(const [i,f] of jointBench.entries()){if(stopped)throw Error('Stopped');status.textContent='CPU reference · '+(i+1)+' / '+jointBench.length;const r=await cpuFrame(f);refs.push(r);cpuTimes.push(r.wall)}
  const cpuTotal=cpuTimes.reduce((a,b)=>a+b,0);
  const kernels=['tile8-int','tile4-int','tile8-gate-int','tile8-act-int','tile8-layout-int','tile8-score-int','tile8-merge-int','tile4-layout-int'];
  for(const kernel of kernels){
   const v={kernel,trials:[]};variants.push(v);
   try{v.trials.push(await test(kernel,1));summarize(v)}catch(e){v.error=e.message;if(stopped)throw e}
  }
  // Repeat the baseline and the two fastest accurate candidates, in reverse order.
  const finalists=variants.filter(v=>!v.error&&v.ok).sort((a,b)=>a.total-b.total).slice(0,2);
  const repeats=[...new Set(['tile8-int',...finalists.map(v=>v.kernel)])].reverse();
  for(const k of repeats){
   const v=variants.find(x=>x.kernel===k);if(v.error)continue;
   try{v.trials.push(await test(k,2));summarize(v)}catch(e){v.error=e.message;if(stopped)throw e}
  }
  const valid=variants.filter(v=>!v.error&&v.ok&&v.trials.length>=2).sort((a,b)=>a.total-b.total);
  const preferred=valid[0],useGPU=!!preferred&&preferred.total<cpuTotal*.95;
  let selected=useGPU?'gpu':'cpu',setupError=null;
  if(useGPU){
   try{const g=await openAc(preferred.kernel,true),f=jointBench[0];await g.runJoint(backbone,f.input,f.pos,f.hist,f.rand,f.temp)}
   catch(e){selected='cpu';setupError=e.message}
  }
  if(preferred)$('acKernel').value=preferred.kernel;
  $('gpuSchedule').value='joint';
  jointKernelTest={sourceGeneration:lastCompletedGeneration,testedAt:new Date().toISOString(),adapter:backbone.info,preference:$('power').value,cpuTotal,cpuTimes,variants,selected,selectedKernel:selected==='gpu'?preferred.kernel:null,preferredGPUKernel:preferred?.kernel||null,setupError};
  status.textContent='GPU backbone + CPU acoustic · '+cpuTotal.toFixed(1)+' ms\n'+variants.map(v=>v.error?v.kernel+' · '+v.error:v.kernel+' · '+v.total.toFixed(1)+' ms · '+v.frameMedian.toFixed(2)+' ms/frame · '+v.matched+'/'+v.codeTotal+' codes · '+v.dispatches+' acoustic dispatches').join('\n')+(preferred?'\nSelected kernel · '+preferred.kernel:'')+(setupError?' · '+setupError:'');
 }catch(e){jointKernelTest={error:e.message,sourceGeneration:lastCompletedGeneration};status.textContent=e.message}
 finally{$('controls').disabled=$('go').disabled=false;$('stop').hidden=true}
};

$('tune57').onclick=async()=>{
 if(!(backbone instanceof TurboGPU)||jointBench.length<2)return log('Generate a longer sentence with WebGPU first.');
 stopped=false;$('controls').disabled=$('go').disabled=$('tune57').disabled=true;$('stop').hidden=false;
  const b=backbone,original=b.choice,base=b.baseline57??=original||{tag:'',width:64,label:'Serial'},status=$('bbStats');
  const originalHybrid=b.hybrid;
  b.hybrid=null;
 const kernel='tile8-merge-int',frames=jointBench,refs=[],tests=[],notes=[];
 const median=a=>{const v=a.slice().sort((x,y)=>x-y);return (v[(v.length-1)>>1]+v[v.length>>1])/2};
 const check=()=>{if(stopped||document.hidden)throw Error('Benchmark interrupted. Keep the tab visible.')};
 try{
  const g=await openAc(kernel,true);
  const options=[base];
  const match=/^r(\d+)w(\d+)$/.exec(base.tag);
  const shapes=[[256,8],[32,8],[64,16],[128,8]];
  if(match)shapes.unshift([+match[1],+match[2]]);
  for(const [size,width] of shapes)for(const expanded of [false]){
   check();if(!expanded&&base.tag==='r'+size+'w'+width)continue;
   try{const o=await b.candidate(size,width,expanded);if(!options.some(v=>v.tag===o.tag))options.push(o)}catch(e){notes.push(e.message)}
  }
  b.choice=base;
  for(const f of frames){
   check();status.textContent='CPU reference · '+(refs.length+1)+' / '+frames.length;
   const h=await b.run(f.input,f.pos);let j=0;
   const [codes,end]=await acoustic(h,f.hist.map(x=>x.slice()),()=>f.rand[j++],f.temp);
   refs.push({h,codes,end});
  }
  const run=async f=>g.runJoint(b,f.input,f.pos,f.hist,f.rand,f.temp);
  for(const o of options){
   check();b.choice=o;status.textContent='Warming '+o.label;await run(frames[1]);
   tests.push({tag:o.tag,label:o.label,expanded:!!o.expanded,trials:[],maxDelta:0,matched:0,stopMatches:0});
  }
  for(let round=0;round<2;round++){
   for(const o of round?[...options].reverse():options){
    b.choice=o;const t=tests.find(x=>x.tag===o.tag),wall=[],gpu=[],ac=[];
    status.textContent=o.label+' · pass '+(round+1)+' / 2';
    for(let i=1;i<frames.length;i++){
     check();const r=await run(frames[i]),ref=refs[i];
     wall.push(r.wall);gpu.push(r.backboneGPU);ac.push(r.acousticGPU);
     t.matched+=r.codes.filter((v,k)=>v===ref.codes[k]).length;t.stopMatches+=Number(r.end===ref.end);
     for(let j=0;j<H;j++)t.maxDelta=Math.max(t.maxDelta,Math.abs(r.h[j]-ref.h[j]));
    }
    t.trials.push({wall,gpu,ac,total:wall.reduce((x,y)=>x+y,0)});
   }
  }
  const n=(frames.length-1)*2;
  for(const t of tests){t.codes=n*16;t.ok=t.matched===t.codes&&t.stopMatches===n&&t.maxDelta<=.001;t.ms=median(t.trials.map(x=>x.total));t.frameMedian=median(t.trials.flatMap(x=>x.wall))}
  const winner=tests.filter(t=>t.ok).sort((x,y)=>x.ms-y.ms)[0];
  const chosen=winner&&(!tests[0].ok||winner.ms<tests[0].ms*.97)?winner:tests[0];
  b.choice=options.find(o=>o.tag===chosen.tag);
  if(chosen.ok&&!document.hidden)try{localStorage.setItem(b.savedKey,JSON.stringify({at:Date.now(),tag:chosen.tag,baseline:base.tag}));b.selectionSource='tuned'}catch{}
  $('gpuSchedule').value='joint';$('acKernel').value=kernel;
  backboneTest={sourceGeneration:lastCompletedGeneration,tests,notes,selected:chosen.tag,passed:chosen.ok,extraBytes:b.extraBytes,kernel,framesPerTrial:n/2};
  status.textContent=tests.map(t=>t.label+' · '+t.frameMedian.toFixed(2)+' ms/frame · '+t.matched+'/'+t.codes+' codes'+(t.ok?'':' · excluded')).join('\n')+'\n'+(chosen.ok?'Selected '+chosen.label:'No matching candidate. Settings unchanged.');
  log('Backbone test complete. Use Time 3 runs for the selected configuration.');
  }catch(e){b.choice=original;status.textContent=e.message;backboneTest={error:e.message}}
  finally{
   if(b.choice===original)b.hybrid=originalHybrid;
   else{
    b.hybridKey63=null;
    if($('projectionMode63').value==='manual')$('projectionMode63').value='baseline';
   }
   $('controls').disabled=$('go').disabled=$('tune57').disabled=false;$('stop').hidden=true;
  }
};

  window.canBatch59=()=>+$('batch59').value>0&&$('acMode').value==='gpu'&&$('gpuSchedule').value==='joint'&&$('acKernel').value==='tile8-merge-int'&&backbone instanceof TurboGPU;
 function canBatch69(){
  return window.canBatch59()&&$('merge61').checked&&!$('acMat63').checked&&!+$('mat64').value;
 }
  async function generateSentences69(parts,name,seed,temp,width,abort,onResults){
  const started=performance.now(),experiment=settings64(),batch=+$('batch59').value;
  const g=await openAc($('acKernel').value,true,$('splitNorm63').checked);
  const [anchor,voiceCodes]=voices[name];
  const requests=parts.map((ph,i)=>{
   const tokens=[16,3,...tokenize(ph),4];
   return {rows:tokens.length+voiceCodes.length,input:()=>prompt(ph,name,tokens),rng:sentenceRNG(seed+i),cap:sentenceCap(ph)};
  });
   const Batch=$('prefill72').checked?SentenceBatch72:SentenceBatch69;
   const laneBatch=new Batch(g,Math.min(width,parts.length),batch,requests,Float32Array.from(anchor),{
   sampling:experiment.sampling,prefill:experiment.prefill,measure:$('clock61').checked&&g.d.features.has('timestamp-query')
  });
  try{
   await laneBatch.init();
   const prepared=performance.now();
    const {results,timings}=await laneBatch.run(temp,abort,log,onResults);
    profile.batch=batch;(profile.batches??=[]).push(...timings);profile.acKernel=g.variant;profile.acAdapter=g.info;
    profile.sentenceBatch={width,residentSlots:laneBatch.width,packedPromptPrefill:!!laneBatch.promptPipes,setupMS:prepared-started,segments:results.map(r=>({
    promptRows:r.promptRows,frames:r.frames.length,submitted:r.submitted,ended:r.ended
   }))};
   profile.jointGPU+=performance.now()-started;
    const frameCount=results.reduce((sum,r)=>sum+r.frames.length,0);
    profile.jointFrames+=frameCount;profile.acousticGPUFrames+=frameCount;
   for(const r of results)r.frames.forEach((codes,i)=>trace59.push(...codes,Number(i===r.frames.length-1&&r.ended)));
   return results;
  }finally{laneBatch.dispose();}
 }
 window.batch59=async(x,anchor,rng,temp,cap,abort,log,onPrefix)=>{
  const t=performance.now(),g=await openAc($('acKernel').value,true,$('splitNorm63').checked),batch=+$('batch59').value;
  const experiment=settings64();
   const [prefill]=await Promise.all([experiment.prefill?backbone.preparePrefill64(...experiment.prefill.split('/').map(Number)).catch(error=>{
     if($('prefill64').value!=='auto')throw error;
     return null; // an automatic choice must not cost the GPU path
    }):null,
    g.prepareResident71(experiment,$('acMat63').checked)]);
   backbone.prefill64=prefill;
  let r;
   try{r=await g.residentFrames(x,anchor,rng,temp,cap,batch,abort,log,$('merge61').checked,$('clock61').checked,$('acProfile63').checked,$('acMat63').checked,experiment,onPrefix)}
  finally{backbone.prefill64=null}
 const samples=r.timings.flatMap(t=>t.gpuMS||[]);
 $('stats61').textContent=samples.length?'Last segment GPU passes (ms)\n'+['backbone','acoustic','feedback'].map(k=>k+' '+(samples.some(s=>s[k]==null)?'unavailable':samples.reduce((a,s)=>a+s[k],0).toFixed(2))).join(' · '):'GPU timestamps off or unavailable';
 profile.jointGPU+=performance.now()-t;profile.batch=batch;profile.acKernel=g.variant;profile.acAdapter=g.info;
 profile.jointFrames+=r.frames.length;profile.acousticGPUFrames+=r.frames.length;
  const batches=profile.batches??=[];
 const promptGPU=samples[0]||null;
 const steadyGPU=Object.fromEntries(['backbone','acoustic','feedback'].map(key=>[key,distribution63(samples.slice(1,r.frames.length).map(s=>s[key]).filter(x=>x!=null))]));
  (profile.batchSegments??=[]).push({firstBatch:batches.length,batches:r.timings.length,promptRows:x.length/H,reusedPromptRows:r.prefixRows,frames:r.frames.length,submitted:r.submitted,ended:r.ended,promptGPU,steadyGPU,acousticDiagnostics:r.acousticProfile});
  batches.push(...r.timings);
 r.frames.forEach((v,i)=>trace59.push(...v,Number(i===r.frames.length-1&&r.ended)));
 return r
};

$('prof60').onclick=async()=>{
 if(!lastCodes||repeating||$('go').disabled)return;
 const update=s=>$('status60').textContent=s;
 stopped=false;$('controls').disabled=$('go').disabled=$('saveProfile').disabled=true;$('stop').hidden=false;
 try{
  decoderProfile60=await measure60(lastCodes,()=>stopped,update,$('depth60').value==='layers');
  decoderProfile60.sourceGeneration=lastCompletedGeneration;
  update('Cumulative time and estimated increment (ms)\n'+decoderProfile60.rows.map(r=>r.label+'   '+r.median.toFixed(2)+'   '+(r.delta>=0?'+':'')+r.delta.toFixed(2)).join('\n')+'\nEstimates include transfer and timing noise. Save JSON for all trials.');
 }catch(e){decoderProfile60={error:e.message,sourceGeneration:lastCompletedGeneration};update(e.message)}
 finally{$('controls').disabled=$('go').disabled=$('saveProfile').disabled=false;$('stop').hidden=true}
};
})();
