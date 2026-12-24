/* V8.8 isolated sentence-lane coordinator.
 * A lane factory must return an independently owned model/KV/scratch state.
 * The coordinator does not manufacture isolation: callers must provide and
 * validate ownership before enabling concurrent lanes. Results are committed
 * strictly in sentence order, with cancellation and serial recovery.
 */
(function(global){
  function create(options={}){
    const count=Math.max(1,Math.floor(Number(options.lanes)||1));
    const makeLane=options.makeLane;
    if(typeof makeLane!=='function')throw new TypeError('makeLane is required');
    let lanes=[],closed=false;
    async function init(){
      const made=await Promise.all(Array.from({length:count},(_,i)=>makeLane(i)));
      const owners=new Set();
      for(let i=0;i<made.length;i++){
        const lane=made[i],owner=lane?.stateOwner;
        if(!lane||typeof lane.run!=='function'||owner==null||owners.has(owner)){
          await Promise.allSettled(made.map(x=>x?.close?.()));
          throw Error('sentence lane state is missing or shared');
        }
        owners.add(owner);
      }
      lanes=made;return api;
    }
    async function run(items,options={}){
      if(closed)throw Error('sentence lanes closed');
      const abort=options.abort||(()=>false),out=new Array(items.length),errors=[];
      let cursor=0,failure=null;
      async function consume(lane){
        for(;;){
          if(abort())throw Error('sentence generation cancelled');
          if(failure)return;
          const i=cursor++;if(i>=items.length)return;
          try{out[i]=await lane.run(items[i],i,abort)}
          catch(error){failure=error;errors.push({index:i,error:String(error?.message||error)});return}
        }
      }
      await Promise.all(lanes.map(consume));
      if(abort())throw Error('sentence generation cancelled');
      if(failure){
        // Preserve ordering and complete the failed/unclaimed suffix serially.
        // Completed earlier results are retained; no later result is emitted
        // ahead of an earlier sentence.
        const first=errors[0].index;
        for(let i=first;i<items.length;i++){
          if(abort())throw Error('sentence generation cancelled');
          try{out[i]=await options.serial(items[i],i,abort)}
          catch(error){throw Error(`serial sentence recovery failed at ${i}: ${error?.message||error}`)}
        }
      }
      return {results:out,failures:errors};
    }
    async function close(){if(closed)return;closed=true;await Promise.allSettled(lanes.map(l=>l.close?.()));lanes=[];}
    const api={init,run,close,get laneCount(){return lanes.length},get closed(){return closed}};
    return api;
  }
  global.V88SentenceLanes={version:'v88-isolated-lanes-v1',create};
})(globalThis);
