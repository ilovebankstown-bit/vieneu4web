'use strict';

/* Correctness-gated V8.4 audio throughput benchmark.
 * It runs the real browser synthesis path for 1/2/4/8 independent sentences
 * under the validated one- and two-thread configurations. */
const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process');
const root=__dirname;
const counts='1,2,4,8';
const runs=Math.max(1,Math.floor(Number(process.env.V84_RUNS)||1));
const rows=[];
for(const threads of [1,2]){
  const out=path.join(root,`V8.4-Sentences-${threads}t.json`);
  const env={...process.env,V84_SENTENCES:counts,V80_CASE_LIMIT:'4',V80_RUNS:String(runs),V80_CPU_THREADS:String(threads),V80_GENERATION_TIMEOUT:process.env.V80_GENERATION_TIMEOUT||'300000',V80_OUT_FILE:out};
  const result=cp.spawnSync(process.execPath,[path.join(root,'bench-v80.cjs')],{cwd:path.resolve(root,'..'),env,encoding:'utf8',timeout:1800000});
  let json=null;try{json=JSON.parse(fs.readFileSync(out,'utf8'))}catch{}
  for(const row of json?.comparison?.rows||[])rows.push({...row,threads,errors:json.errors.length,output:out});
  if(result.error)rows.push({threads,error:String(result.error),output:out});
}
const accepted=rows.filter(row=>row.sameOutput&&row.accepted);
const report={format:'v84-sentence-audio-v1',timestamp:new Date().toISOString(),sentenceCounts:[1,2,4,8],threadConfigurations:[1,2],runs,rows,acceptedCount:accepted.length,total:rows.length};
const output=process.env.V84_OUT||path.join(root,'V8.4-Sentence-Audio-Benchmark.json');
fs.writeFileSync(output,JSON.stringify(report,null,2));
console.log(JSON.stringify({output,acceptedCount:report.acceptedCount,total:report.total,rows:rows.map(({case:label,threads,baselineMS,v80MS,speedup,sameOutput,accepted,errors})=>({case:label,threads,baselineMS,v80MS,speedup,sameOutput,accepted,errors}))},null,2));
