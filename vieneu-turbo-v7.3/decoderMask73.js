const maskPipeline73=new WeakMap();
async function decoderMaskPipeline73(device){
 if(!maskPipeline73.has(device)){
  const module=device.createShaderModule({label:'Stateful decoder mask',code:`
struct Params { offset: u32, keyCount: u32, queryCount: u32, window: u32 }
@group(0) @binding(0) var<storage, read_write> mask: array<u32>;
@group(0) @binding(1) var<uniform> p: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
 if (id.x >= p.keyCount || id.y >= p.queryCount) { return; }
 let query = id.y + p.offset;
 let allowed = id.x <= query && query - id.x < p.window;
 mask[id.y * p.keyCount + id.x] = select(0xff800000u, 0u, allowed);
}`});
  const job=device.createComputePipelineAsync({label:'Stateful decoder mask',layout:'auto',compute:{module,entryPoint:'main'}})
   .catch(error=>{maskPipeline73.delete(device);throw error;});
  maskPipeline73.set(device,job);
 }
 return maskPipeline73.get(device);
}

class DecoderMasks73{
 constructor(device){this.device=device;this.bufferSets=[];}
 async feed(offset,count){
  const {device}=this,pipeline=await decoderMaskPipeline73(device);
  const shapes=[[1,4,500],[3,8,800],[5,16,1200],[7,32,1600]].map(([stage,scale,window])=>{
   const queries=count*scale,keys=(offset+count)*scale,size=queries*keys*4;
   if(size>device.limits.maxBufferSize||size>device.limits.maxStorageBufferBindingSize)throw Error('Decoder mask exceeds WebGPU buffer limits');
   return {stage,scale,window,queries,keys,size};
  });
  const encoder=device.createCommandEncoder();
  const feed={},pass=encoder.beginComputePass({label:'Stateful decoder masks'});
  pass.setPipeline(pipeline);
  for(const [index,{stage,scale,window,queries,keys,size}] of shapes.entries()){
   let slot=this.bufferSets[index];
   if(!slot||slot.size<size){
    if(slot){slot.data.destroy();slot.params.destroy();}
    const data=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
    const params=device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    this.bufferSets[index]=slot={data,params,size,group:device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
     {binding:0,resource:{buffer:data}},{binding:1,resource:{buffer:params}}
    ]})};
   }
   device.queue.writeBuffer(slot.params,0,Uint32Array.of(offset*scale,keys,queries,window));
   pass.setBindGroup(0,slot.group);pass.dispatchWorkgroups(Math.ceil(keys/8),Math.ceil(queries/8));
   feed[`decoder_mask_${stage}`]=ort.Tensor.fromGpuBuffer(slot.data,{dataType:'float32',dims:[queries,keys]});
  }
  pass.end();device.queue.submit([encoder.finish()]);
  return feed;
 }
 close(){for(const {data,params} of this.bufferSets){data.destroy();params.destroy();}this.bufferSets=[];}
}
