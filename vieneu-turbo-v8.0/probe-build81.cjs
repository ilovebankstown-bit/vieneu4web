'use strict';
const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process');
const root=__dirname;
const zig=process.env.ZIG||'zig';
let result={format:'v81-build-probe-v1',timestamp:new Date().toISOString(),requested:'wasm32 SIMD O3',tool:zig,available:false};
try{const version=cp.execFileSync(zig,['version'],{encoding:'utf8'}).trim();result.toolVersion=version;result.available=true}catch(error){result.error=error.code||String(error)}
result.source={bytes:fs.statSync(path.join(root,'cpu.c')).size,simd:/wasm_simd128\.h/.test(fs.readFileSync(path.join(root,'cpu.c'),'utf8')),lto:'supported by build flags when toolchain is available',relaxedSIMD:'not enabled until numerical equivalence is measured'};
const out=process.env.V81_OUT||path.join(root,'V8.1-Build-Probe.json');fs.writeFileSync(out,JSON.stringify(result,null,2));console.log(JSON.stringify({output:out,available:result.available,toolVersion:result.toolVersion||null,error:result.error||null},null,2));
