const {chromium}=require('F:/Projects/RopeKnotSimulator/node_modules/playwright-core');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');
const path=require('node:path');

const root=process.env.VIENEU73_ROOT||'F:/temp/user/opencode/vieneu-v73';
const entry=process.env.VIENEU73_ENTRY||`${root}/check-release/Turbo-B-GPU-V7.3/index.html`;
const card=process.argv[2]||'amd';
const adapterLuid=process.env.VIENEU_ADAPTER_LUID||(card==='amd'?'0,62775':'0,59893');
const output=process.argv[3]||path.join(__dirname,`V7.4-Binary-Load-${card}.json`);
const arms=['compressed','raw','gpu-ready'];

(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:[
    '--enable-unsafe-webgpu','--disable-background-timer-throttling','--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',`--use-adapter-luid=${adapterLuid}`
  ]});
  try{
    const rows=[];
    for(const arm of ['JavaScript/Base64',...arms]){
      const page=await browser.newPage();
      try{
        await page.route(/^https?:/,request=>request.abort());
        await page.goto(pathToFileURL(entry).href);
        await page.addScriptTag({path:path.join(__dirname,'binaryCRC74.js')});
        await page.addScriptTag({path:path.join(__dirname,'binaryAssets74.js')});
        if(arm!=='JavaScript/Base64')await page.locator('#mixedFile73').setInputFiles(`${root}/binary/mixed-${arm}.bin`);
        const result=await page.evaluate(async({arm})=>{
          const phase=[];
          const measure=async(name,work)=>{const start=performance.now(),value=await work();phase.push({name,ms:performance.now()-start});return value;};
          const device=await navigator.gpu.requestAdapter().then(adapter=>adapter.requestDevice());
          let metadata,bytes,storedBytes,decodedBytes;
          let selectedFile=null;
          if(arm==='JavaScript/Base64'){
            const payload=await measure('script payload load + evaluation',()=>loadPayload70('mixed'));
            const encoded=payload[1];
            const packed=await measure('base64 decode',()=>Uint8Array.fromBase64(encoded));
            bytes=await measure('gzip decompression',()=>new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
            metadata=payload[0];decodedBytes=bytes.byteLength;storedBytes=packed.byteLength;
          }else{
            const file=document.getElementById('mixedFile73').files[0];
            selectedFile=file;
            const whole=await measure('file read',()=>file.arrayBuffer());
            const view=new DataView(whole),magic=view.getUint32(0,true),version=view.getUint32(4,true),kind=view.getUint32(8,true),count=view.getUint32(12,true);
            if(magic!==0x31425456||version!==1||kind<1||kind>3||count!==2)throw Error('invalid VTB1 model container');
            const directory=await measure('directory parse',async()=>{
              const records=[];
              for(let i=0;i<count;i++){const at=16+i*32;records.push({id:view.getUint32(at,true),type:view.getUint32(at+4,true),width:view.getUint32(at+8,true),length:view.getUint32(at+12,true),offset:view.getUint32(at+16,true),stored:view.getUint32(at+20,true),decoded:view.getUint32(at+24,true),crc:view.getUint32(at+28,true)});}
              return records;
            });
            const record=directory.find(item=>item.id===2);
            const stored=new Uint8Array(whole,record.offset,record.stored);storedBytes=stored.byteLength;
            bytes=record.type===1
              ?await measure('section decompression',()=>new Response(new Blob([stored]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
              :await measure('section read',()=>stored.slice().buffer);
            decodedBytes=bytes.byteLength;
            await measure('CRC validation (V7.3 byte-at-a-time)',async()=>{const calculated=binaryChecksum73(new Uint8Array(bytes));if(calculated!==record.crc)throw Error('CRC mismatch');return calculated;});
            await measure('CRC validation (V7.4 slicing-by-8)',async()=>{const calculated=binaryChecksum74(new Uint8Array(bytes));if(calculated!==record.crc)throw Error('V7.4 CRC mismatch');return calculated;});
            await measure('V7.4 loader section validation',()=>readBinarySection74({file:selectedFile,sections:new Map([[2,record]]),kind},2,record.type,record.width));
            metadata=await measure('typed-array construction',()=>{const table=new Uint32Array(whole, directory[0].offset, directory[0].length);return Array.from({length:table.length/4},(_,i)=>Array.from(table.subarray(i*4,i*4+4)));});
            if(arm!=='gpu-ready')await measure('GPU layout tiling',()=>tileForGPU(metadata,new Uint8Array(bytes)));
          }
          const uploadBuffer=device.createBuffer({size:bytes.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.STORAGE});
          await measure('GPU writeBuffer',()=>{device.queue.writeBuffer(uploadBuffer,0,bytes);return Promise.resolve();});
          await measure('queue completion',()=>device.queue.onSubmittedWorkDone());
          const phases=Object.fromEntries(phase.map(item=>[item.name,item.ms]));
          uploadBuffer.destroy();device.destroy();
          return {arm,kind:arm==='JavaScript/Base64'?'script':arm,storedBytes,decodedBytes,phases};
        },{arm});
        rows.push({block:0,...result});
      }finally{await page.context().close();}
    }
    const report={format:'v7.4-binary-load-profile',card,adapterLuid,entry,generatedAt:new Date().toISOString(),rows};
    fs.writeFileSync(output,JSON.stringify(report,null,2)+'\n');
    console.log(JSON.stringify(report));
  }finally{await browser.close();}
})().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
