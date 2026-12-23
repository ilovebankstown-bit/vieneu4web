// A message-fed ring does not require cross-origin isolation.
function registerPlayback72(){
 class NarrationRing extends AudioWorkletProcessor{
  constructor(){
   super();
   this.ring=new Float32Array(65536);
   this.read=0;this.size=0;this.threshold=0;this.active=false;this.final=false;
   this.starved=false;this.underruns=0;this.ticks=0;this.first=false;
   this.port.onmessage=({data})=>{
    if(data.samples){
     const items=data.samples;
     if(this.size+items.length>this.ring.length){
      const bigger=new Float32Array(Math.max(this.ring.length*2,this.size+items.length));
      const first=Math.min(this.size,this.ring.length-this.read);
      bigger.set(this.ring.subarray(this.read,this.read+first));
      bigger.set(this.ring.subarray(0,this.size-first),first);
      this.ring=bigger;this.read=0;
     }
     const end=(this.read+this.size)%this.ring.length;
     const first=Math.min(items.length,this.ring.length-end);
     this.ring.set(items.subarray(0,first),end);
     this.ring.set(items.subarray(first),0);
     this.size+=items.length;
    }
    if(data.start!=null){this.active=true;this.threshold=data.start;}
    if(data.final){
     this.active=true;this.final=true;
     this.port.postMessage({buffered:this.size,underruns:this.underruns,sealed:true});
    }
    if(data.reset&&!this.active){this.read=0;this.size=0;}
   };
  }
  process(_,outputs){
   const y=outputs[0][0];
   const ready=this.active&&(this.final||(!this.starved&&this.size>=this.threshold));
   let done=false;
   if(ready){
    if(this.size&&!this.first){
     this.first=true;this.port.postMessage({firstFrame:currentFrame});
    }
    const count=Math.min(y.length,this.size);
    const first=Math.min(count,this.ring.length-this.read);
    y.set(this.ring.subarray(this.read,this.read+first));
    y.set(this.ring.subarray(0,count-first),first);
    this.read=(this.read+count)%this.ring.length;this.size-=count;
    if(count<y.length&&!this.final){
     if(!this.starved)this.underruns++;
     // Once starved, wait for the full remainder instead of producing a
     // separate playback gap every time a partial chunk arrives.
     this.starved=true;
    }else{
     this.starved=false;this.threshold=0;
    }
    done=this.final&&!this.size;
   }
   if(done||++this.ticks%16===0)this.port.postMessage({buffered:this.size,underruns:this.underruns,done});
   return !done;
  }
 }
 registerProcessor('narration-ring-72',NarrationRing);
}

class WorkletPlayback72 extends SentencePlayback70{
 constructor(requested){
  super(requested);this.buffered=0;this.highWater=0;this.minBuffer=null;this.started=false;
 }
 async prime(){
  await super.prime();
  const ctx=this.context;
  if(!ctx)return false;
   try{
    // Chrome treats file:// as an opaque origin for blob worklet modules.
    const url='data:text/javascript,'+encodeURIComponent(`(${registerPlayback72})();`);
   await ctx.audioWorklet.addModule(url);
   if(this.context!==ctx)return false;
   this.node=new AudioWorkletNode(ctx,'narration-ring-72',{numberOfInputs:0,outputChannelCount:[1]});
   this.node.onprocessorerror=()=>{this.error='AudioWorklet processor failed';};
   this.node.port.onmessage=({data})=>{
    if(data.firstFrame!=null){
     const stamp=ctx.getOutputTimestamp?.();
     this.firstOutputEstimateMS=stamp?.performanceTime>0
      ?stamp.performanceTime+1000*(data.firstFrame/ctx.sampleRate-stamp.contextTime)-this.requestedAt
      :performance.now()-this.requestedAt+1000*(data.firstFrame/ctx.sampleRate-ctx.currentTime+ctx.baseLatency+(ctx.outputLatency||0));
    }
    if(data.buffered!=null){
     this.buffered=data.buffered;this.underruns=data.underruns;
     if(this.firstOutputEstimateMS!=null&&!data.done&&!this.finishing){
      this.minBuffer=Math.min(this.minBuffer??Infinity,data.buffered);
     }
    }
    if(data.sealed)this.sealed=true;
    if(data.done)this.onComplete?.();
   };
   this.node.connect(ctx.destination);
   return true;
  }catch(error){this.error=error.message;return false;}
 }
 enqueue(samples,requestedAt){
  if(!this.node){super.enqueue(samples,requestedAt);return;}
  if(this.firstPCMMS==null)this.firstPCMMS=performance.now()-requestedAt;
  if(!samples.length)return;
  const copy=samples.slice();
  this.buffered+=copy.length;this.highWater=Math.max(this.highWater,this.buffered);
  this.node.port.postMessage({samples:copy},[copy.buffer]);
 }
 resetPending(){
  if(this.started||!this.node)return false;
  this.buffered=0;
  this.node.port.postMessage({reset:true});
  return true;
 }
 startAt(samples,requestedAt){
  if(this.started||!this.node)return;
  this.started=true;this.requestedAt=requestedAt;
  this.node.port.postMessage({start:samples});
 }
 finish(onComplete){
  if(!this.node){super.finish(onComplete);return;}
  this.finishing=true;this.onComplete=onComplete;
  this.node.port.postMessage({final:true});
 }
 stop(){
  if(this.node){this.node.port.close();this.node.disconnect();this.node=null;}
  super.stop();
 }
}
