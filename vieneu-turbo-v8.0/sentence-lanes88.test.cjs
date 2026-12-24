'use strict';
const assert=require('node:assert');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const ctx={};ctx.globalThis=ctx;
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'sentence-lanes88.js'),'utf8'),ctx);
const L=ctx.V88SentenceLanes;
const delay=ms=>new Promise(r=>setTimeout(r,ms));
async function main(){
  let active=0,maxActive=0,closed=0;
  const lanes=L.create({lanes:2,makeLane:async i=>({stateOwner:{i},async run(x){active++;maxActive=Math.max(active,maxActive);await delay((3-x)*2);active--;return x*10},close(){closed++}})});
  await lanes.init();
  const ordered=await lanes.run([0,1,2,3],{serial:async x=>x*10});
  assert.deepEqual(Array.from(ordered.results),[0,10,20,30]);assert.equal(maxActive,2);
  await lanes.close();assert.equal(closed,2);
  const duplicate=L.create({lanes:2,makeLane:async()=>({stateOwner:'shared',run(){return 1}})});
  await assert.rejects(duplicate.init(),/missing or shared/);
  let failed=false;
  const recovering=L.create({lanes:2,makeLane:async i=>({stateOwner:{i},async run(x){if(x===1&&!failed){failed=true;throw Error('injected lane failure')}await delay(1);return x*10+i}})});
  await recovering.init();
  const recovered=await recovering.run([0,1,2,3],{serial:async x=>x*10});
  assert.deepEqual(Array.from(recovered.results),[0,10,20,30]);assert.equal(recovered.failures.length,1);
  const cancelLanes=L.create({lanes:2,makeLane:async i=>({stateOwner:{i},async run(x){await delay(10);return x}})});
  await cancelLanes.init();
  await assert.rejects(cancelLanes.run([0,1,2],{abort:()=>true,serial:async x=>x}),/cancelled/);
  const report={format:'v88-sentence-lanes-test-v1',tests:4,passed:4,maxConcurrent:maxActive,ordered:true,duplicateStateRejected:true,failureRecovery:true,cancellation:true};
  fs.writeFileSync(path.join(__dirname,'V8.8-Sentence-Lanes-Test.json'),JSON.stringify(report,null,2));
  console.log(JSON.stringify(report));
}
main().catch(e=>{console.error(e);process.exitCode=1});
