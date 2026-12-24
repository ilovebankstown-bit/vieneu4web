// A message-fed ring does not require cross-origin isolation.
function registerPlayback72(){
 class NarrationRing extends AudioWorkletProcessor{
  constructor(){
   super();
   this.ring=new Float32Array(65536);
   this.read=0;this.size=0;this.threshold=0;this.active=false;this.final=false;
   this.starved=false;this.underruns=0;this.underrunEvents=[];this.ticks=0;this.first=false;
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
     this.port.postMessage({buffered:this.size,underruns:this.underruns,underrunEvents:this.underrunEvents,sealed:true});
    }
    if(data.reset&&!this.active){this.read=0;this.size=0;}
   };
  }
  process(_,outputs){
   const y=outputs[0][0];
   // startAt() and the first PCM enqueue are separate MessagePort messages.
   // The render thread can run between them; with threshold=0, the old check
   // considered an empty ring ready and counted a false startup underrun.
   const ready=this.active&&(this.final||(!this.starved&&this.size>=Math.max(this.threshold,this.first?0:y.length)));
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
      if(!this.starved){this.underruns++;this.underrunEvents.push({frame:currentFrame,remaining:this.size,quantum:y.length,final:this.final});}
     this.starved=true;
    }else{
     this.starved=false;this.threshold=0;
    }
    done=this.final&&!this.size;
   }
   if(done||++this.ticks%16===0)this.port.postMessage({buffered:this.size,underruns:this.underruns,underrunEvents:this.underrunEvents,done});
   return !done;
  }
 }
 registerProcessor('narration-ring-72',NarrationRing);
}

class WorkletPlayback72 extends SentencePlayback70{
 constructor(requested){super(requested);this.buffered=0;this.highWater=0;this.minBuffer=null;this.started=false;}
 async prime(){
  await super.prime();
  const ctx=this.context;
  if(!ctx)return false;
  try{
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
     this.buffered=data.buffered;this.underruns=data.underruns;this.underrunEvents=data.underrunEvents??this.underrunEvents;
     if(this.firstOutputEstimateMS!=null&&!data.done&&!this.finishing)this.minBuffer=Math.min(this.minBuffer??Infinity,data.buffered);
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
  const copy=samples.slice();this.buffered+=copy.length;this.highWater=Math.max(this.highWater,this.buffered);
  this.node.port.postMessage({samples:copy},[copy.buffer]);
 }
 resetPending(){if(this.started||!this.node)return false;this.buffered=0;this.node.port.postMessage({reset:true});return true;}
  startAt(samples,requestedAt){if(this.started||!this.node)return;this.started=true;this.requestedAt=requestedAt;
   this.node.port.postMessage({start:samples});
  }
  finish(onComplete){if(!this.node){super.finish(onComplete);return;}this.finishing=true;this.onComplete=onComplete;this.node.port.postMessage({final:true});}
 stop(){if(this.node){this.node.port.close();this.node.disconnect();this.node=null;}super.stop();}
}

// How long to wait before starting playback so later parts arrive in time.
// Text length predicts each remaining part's audio, and speed so far predicts
// how long it takes to make. The margin covers parts slower than average.
function playbackDelay90({elapsedMS,doneChars,doneMS,queuedMS,remainingChars,gapMS=150,margin=1.15}){
 if(!remainingChars.length||!(doneChars>0)||!(doneMS>0))return 0;
 const audioPerChar=doneMS/doneChars,makePerChar=elapsedMS/doneChars*margin;
 let ready=0,played=queuedMS,delay=0;
 for(const chars of remainingChars){
  ready+=chars*makePerChar;
  delay=Math.max(delay,ready-played);
  played+=chars*audioPerChar+gapMS;
 }
 return delay;
}

// Holds complete parts, then releases them in order. After release every part
// goes straight to playback, so a late one can still leave a (measured) gap.
class PlaybackHold90{
 constructor({playback,parts,startedAt,onStart=()=>{},now=()=>performance.now(),later=(f,ms)=>setTimeout(f,ms),cancel=id=>clearTimeout(id)}){
  Object.assign(this,{playback,parts,startedAt,onStart,now,later,cancel});
  this.queue=[];this.queuedMS=0;this.doneMS=0;this.done=0;this.timer=null;
  this.released=false;this.pending=null;this.closed=false;this.firstReadyAt=null;this.heldMS=0;this.silenceMS=0;
 }
 add(samples,requestedAt,gap=.15){
  if(this.closed)return;
  this.done++;this.doneMS+=samples.length/48;
  // Scheduled but not started yet, and this part came early: plan again.
  if(this.pending&&this.now()<this.target-50)this.unschedule();
  if(this.released){this.play({samples,requestedAt,gap});return;}
  this.firstReadyAt??=this.now();
  this.queue.push({samples,requestedAt,gap});this.queuedMS+=samples.length/48+gap*1000;
  this.cancel(this.timer);
  const chars=this.parts.map(part=>part.length);
  const delay=playbackDelay90({elapsedMS:this.now()-this.startedAt,doneChars:chars.slice(0,this.done).reduce((a,b)=>a+b,0),
   doneMS:this.doneMS,queuedMS:this.queuedMS,remainingChars:chars.slice(this.done)});
  if(!(delay>0)){this.release();return;}
  // Decoding the next part blocks page timers (about 30% of its time on CPU).
  // Release ahead of that and let the audio clock start it at the right time.
  const target=this.now()+delay,next=(this.now()-this.startedAt)*chars[this.done]/chars.slice(0,this.done).reduce((a,b)=>a+b,0);
  this.timer=this.later(()=>this.release(target),Math.max(0,delay-.35*next));
 }
 release(target=0){
  if(this.closed||this.released)return;
  this.released=true;this.cancel(this.timer);const wait=Math.max(0,target-this.now());this.heldMS=this.now()+wait-this.firstReadyAt;
  if(this.playback.context?.state==='running'){
   if(wait)this.playback.next=this.playback.context.currentTime+wait/1000;
   this.onStart();
  }
  this.target=target;this.pending=wait?[...this.queue]:null;
  for(const item of this.queue.splice(0))this.play(item);
 }
 unschedule(){
  for(const source of this.playback.sources){source.onended=null;source.stop();source.disconnect();}
  this.playback.sources.clear();this.playback.next=0;this.playback.firstOutputEstimateMS=null;
  this.queue=this.pending;this.pending=null;this.released=false;
 }
 play({samples,requestedAt,gap}){
  const {context,next}=this.playback;
  if(next&&context?.state==='running')this.silenceMS+=Math.max(0,context.currentTime-next)*1000;
  this.playback.enqueue(samples,requestedAt,gap);
 }
 close(){this.closed=true;this.cancel(this.timer);this.queue.length=0;}
}
