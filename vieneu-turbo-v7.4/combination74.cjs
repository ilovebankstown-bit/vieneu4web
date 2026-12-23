const {chromium}=require('F:/Projects/RopeKnotSimulator/node_modules/playwright-core');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');
const path=require('node:path');

const root=process.env.VIENEU73_ROOT||'F:/temp/user/opencode/vieneu-v73';
const entry=process.env.VIENEU73_ENTRY||`${root}/check-release/Turbo-B-GPU-V7.3/index.html`;
const card=process.argv[2]||'amd';
const adapterLuid=process.env.VIENEU_ADAPTER_LUID||(card==='amd'?'0,62775':'0,59893');
const output=process.argv[3]||path.join(__dirname,`V7.4-Binary-Warmup-${card}.json`);
const reference='Xin chào, hôm nay trời đẹp quá.';

async function runArm(page,arm){
  if(arm.binary)await page.locator('#mixedFile73').setInputFiles(`${root}/binary/mixed-${arm.binary}.bin`);
  await page.evaluate(({warmup})=>{
    const $=id=>document.getElementById(id),state=window.v74Combination={};
    const create=URL.createObjectURL.bind(URL);
    URL.createObjectURL=blob=>{if(blob.type?.startsWith('application/json'))state.report=blob;return create(blob);};
    $('line').value='Xin chào, hôm nay trời đẹp quá.';
    $('seed').value=198;$('temp').value=.8;$('sentences69').value=1;
    $('audioMode').value='gpu';$('device').value='v2';$('acMode').value='gpu';$('gpuSchedule').value='joint';$('acKernel').value='tile8-merge-int';
    $('live70').checked=true;$('incremental72').value='0';$('warmDecoder73').checked=warmup;
    $('resident73').checked=true;$('shared73').value='wgsl';$('trim73').checked=false;$('workers73').value=1;
  },{warmup:arm.warmup});
  await page.locator('#go').click();
  await page.waitForFunction(()=>!document.getElementById('go').disabled,null,{timeout:120000});
  return page.evaluate(async()=>{
    const state=window.v74Combination;
    document.getElementById('saveProfile').click();
    for(let i=0;!state.report&&i<20;i++)await new Promise(resolve=>setTimeout(resolve,25));
    if(!state.report)throw Error(document.getElementById('status').textContent);
    const report=JSON.parse(await state.report.text());
    return {timing:report.timing,total:report.total,settings:report.settings,profile:report.profile,
      firstOutputEstimateMS:report.timing.firstOutputEstimateMS,modelInitMS:report.timing.modelInitMS,
      decoderSetup:report.profile.decoderSetup,syntheticMS:report.profile.syntheticMS??null};
  });
}

(async()=>{
  const rows=[];
  const save=()=>fs.writeFileSync(output,JSON.stringify({format:'v7.4-binary-warmup-combinations',card,adapterLuid,entry,generatedAt:new Date().toISOString(),complete:false,rows},null,2)+'\n');
  save();
  for(let block=0;block<3;block++){
      const arms=[{binary:null,warmup:false},{binary:'raw',warmup:false},{binary:null,warmup:true},{binary:'raw',warmup:true}];
      if(block%2)arms.reverse();
      for(const arm of arms){
        const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:[
          '--enable-unsafe-webgpu','--disable-background-timer-throttling','--disable-renderer-backgrounding',
          '--disable-backgrounding-occluded-windows',`--use-adapter-luid=${adapterLuid}`
        ]});
        const page=await browser.newPage();
        try{
          await page.route(/^https?:/,request=>request.abort());
          await page.goto(pathToFileURL(entry).href);
          await page.waitForFunction(()=>!document.getElementById('go').disabled);
          const result=await runArm(page,arm);
          rows.push({block,arm,...result});
          save();
          console.log(JSON.stringify({block,arm,firstOutputEstimateMS:result.firstOutputEstimateMS,modelInitMS:result.modelInitMS,total:result.total}));
        }catch(error){
          rows.push({block,arm,invalid:true,error:String(error)});
          save();
          console.error(`invalid ${card} ${JSON.stringify(arm)} block ${block}:`,error.message);
        }finally{await page.close();await browser.close();}
      }
    }
  fs.writeFileSync(output,JSON.stringify({format:'v7.4-binary-warmup-combinations',card,adapterLuid,entry,generatedAt:new Date().toISOString(),complete:true,rows},null,2)+'\n');
})().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
