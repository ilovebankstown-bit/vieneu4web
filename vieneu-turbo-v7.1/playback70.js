// Schedule at the native sample rate. Keep the existing 7,200-sample gap when
// the next sentence is ready; after an underrun resume as soon as it arrives.
class SentencePlayback70{
 constructor(requested){
  this.requested=requested;this.sources=new Set();this.next=0;this.underruns=0;
 }
 async prime(){
  if(!this.requested)return;
  try{
   this.context=new AudioContext({sampleRate:48000,latencyHint:'interactive'});
   await this.context.resume();
  }catch{this.stop();}
 }
 enqueue(samples,now,gap=.15){
  if(this.firstPCMMS==null)this.firstPCMMS=performance.now()-now;
  const ctx=this.context;
  if(ctx?.state!=='running')return;
  const buffer=ctx.createBuffer(1,samples.length,48000);
  buffer.copyToChannel(samples,0);
  const source=ctx.createBufferSource();
  source.buffer=buffer;source.connect(ctx.destination);
  const current=ctx.currentTime;
  if(this.next&&current>this.next)this.underruns++;
  const when=Math.max(current,this.next);
  this.next=when+buffer.duration+gap;
  this.sources.add(source);
  source.onended=()=>{
   source.disconnect();this.sources.delete(source);
   if(!this.sources.size)this.onComplete?.();
  };
  source.start(when);
  if(this.firstOutputEstimateMS==null){
   const timestamp=ctx.getOutputTimestamp?.();
   const estimate=timestamp?.performanceTime>0?timestamp.performanceTime+1000*(when-timestamp.contextTime):
    performance.now()+1000*(when-current+ctx.baseLatency+(ctx.outputLatency||0));
   this.firstOutputEstimateMS=Math.max(estimate,performance.now())-now;
  }
 }
 finish(onComplete){
  this.onComplete=onComplete;
  if(!this.sources.size)onComplete();
 }
 stop(){
  for(const source of this.sources){source.onended=null;source.stop();source.disconnect();}
  this.sources.clear();
  this.context?.close().catch(()=>{});this.context=null;
 }
}
