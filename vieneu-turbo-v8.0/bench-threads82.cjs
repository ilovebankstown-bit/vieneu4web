'use strict';
const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process');
const root=__dirname,rows=[];
for(const threads of [1,2,4,6,8]){
 const out=path.join(root,`V8.2-Threads-${threads}.json`);
 const env={...process.env,V80_CPU_THREADS:String(threads),V80_RUNS:'1',V80_CASE_LIMIT:'1',V80_GENERATION_TIMEOUT:'120000',V80_OUT_FILE:out};
 const result=cp.spawnSync(process.execPath,[path.join(root,'bench-v80.cjs')],{cwd:path.resolve(root,'..'),env,encoding:'utf8',timeout:420000});
 let json=null;try{json=JSON.parse(fs.readFileSync(out,'utf8'))}catch{}
 rows.push({threads,exitCode:result.status,errors:json?.errors?.length??1,comparison:json?.comparison?.rows??[],stdout:result.stdout?.slice(-1000),stderr:result.stderr?.slice(-1000)});
}
const report={format:'v82-thread-sweep-v1',timestamp:new Date().toISOString(),rows};
const out=process.env.V82_OUT||path.join(root,'V8.2-Thread-Sweep.json');fs.writeFileSync(out,JSON.stringify(report,null,2));console.log(JSON.stringify({output:out,rows:rows.map(x=>({threads:x.threads,exitCode:x.exitCode,errors:x.errors,comparison:x.comparison}))},null,2));
