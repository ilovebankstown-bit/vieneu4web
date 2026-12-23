const {chromium}=require('F:/Projects/RopeKnotSimulator/node_modules/playwright-core');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');
const path=require('node:path');

const card=process.argv[2]||'amd';
const output=process.argv[3]||path.join(__dirname,`V7.4-Persistent-KV-${card}.json`);
const adapterLuid=process.env.VIENEU_ADAPTER_LUID||(card==='amd'?'0,62775':'0,59893');

(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:[
    '--enable-unsafe-webgpu','--disable-background-timer-throttling','--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',`--use-adapter-luid=${adapterLuid}`
  ]});
  try{
    const page=await browser.newPage();
    await page.goto(pathToFileURL(path.join(__dirname,'persistentKV74-probe.html')).href);
    const result=await page.evaluate(async()=>runPersistentKV74Probe());
    const report={format:'v7.4-persistent-kv-probe',card,adapterLuid,generatedAt:new Date().toISOString(),...result};
    fs.writeFileSync(output,JSON.stringify(report,null,2)+'\n');
    console.log(JSON.stringify(report));
  }finally{await browser.close();}
})().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
