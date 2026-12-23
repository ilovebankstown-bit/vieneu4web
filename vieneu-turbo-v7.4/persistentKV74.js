// V7.4 opt-in persistent KV storage. This is an append primitive, not a
// replacement for the V7.3 variable-length ONNX graph.
const persistentKV74Layout=[
  {stage:1,scale:4,window:500,layers:4},
  {stage:3,scale:8,window:800,layers:2},
  {stage:5,scale:16,window:1200,layers:2},
  {stage:7,scale:32,window:1600,layers:4}
];

function persistentKV74Layers(){
  return persistentKV74Layout.flatMap(({stage,scale,window,layers})=>
    Array.from({length:layers},(_,layer)=>({stage,layer,scale,window})));
}

const persistentKV74Shader=`
struct Params { absoluteOffset: u32, count: u32, capacity: u32, reserved: u32 }
@group(0) @binding(0) var<storage, read> sourceK: array<f32>;
@group(0) @binding(1) var<storage, read> sourceV: array<f32>;
@group(0) @binding(2) var<storage, read_write> targetK: array<f32>;
@group(0) @binding(3) var<storage, read_write> targetV: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64)
fn append(@builtin(global_invocation_id) id: vec3u) {
  let valuesPerHead = 64u * params.count;
  let total = 4u * valuesPerHead;
  if (id.x >= total) { return; }
  let head = id.x / valuesPerHead;
  let local = id.x - head * valuesPerHead;
  let dimension = local / params.count;
  let position = local - dimension * params.count;
  let slot = (params.absoluteOffset + position) % params.capacity;
  let sourceKIndex = head * valuesPerHead + dimension * params.count + position;
  let targetKIndex = head * 64u * params.capacity + dimension * params.capacity + slot;
  targetK[targetKIndex] = sourceK[sourceKIndex];
  let sourceVIndex = head * valuesPerHead + position * 64u + dimension;
  let targetVIndex = head * params.capacity * 64u + slot * 64u + dimension;
  targetV[targetVIndex] = sourceV[sourceVIndex];
}`;

const persistentKV74Pipeline=new WeakMap();
async function persistentKV74AppendPipeline(device){
  let job=persistentKV74Pipeline.get(device);
  if(!job){
    const module=device.createShaderModule({label:'V7.4 persistent KV append',code:persistentKV74Shader});
    job=device.createComputePipelineAsync({label:'V7.4 persistent KV append',layout:'auto',compute:{module,entryPoint:'append'}})
      .catch(error=>{persistentKV74Pipeline.delete(device);throw error;});
    persistentKV74Pipeline.set(device,job);
  }
  return job;
}

class PersistentKV74{
  constructor(device=null,{heads=4,headDim=64,maxFrames=240}={}){
    this.device=device;this.heads=heads;this.headDim=headDim;this.maxFrames=maxFrames;
    this.layers=new Map();
    for(const spec of persistentKV74Layers())this.layers.set(`${spec.stage}/${spec.layer}`,new PersistentKVLayer74(this,spec));
  }
  layer(stage,layer){
    const result=this.layers.get(`${stage}/${layer}`);
    if(!result)throw Error(`Unknown V7.4 KV layer ${stage}/${layer}`);
    return result;
  }
  reset(){for(const layer of this.layers.values())layer.reset();}
  destroy(){for(const layer of this.layers.values())layer.destroy();this.layers.clear();}
  metadata(){return [...this.layers.values()].map(layer=>layer.metadata());}
}

class PersistentKVLayer74{
  constructor(owner,{stage,layer,scale,window}){
    this.owner=owner;this.stage=stage;this.layer=layer;this.scale=scale;this.capacity=window;
    this.heads=owner.heads;this.headDim=owner.headDim;this.offset=0;this.length=0;
    this.kCPU=new Float32Array(this.heads*this.headDim*this.capacity);
    this.vCPU=new Float32Array(this.heads*this.capacity*this.headDim);
    this.kBuffer=null;this.vBuffer=null;this.params=null;this.bindGroup=null;this.pipeline=null;
  }
  metadata(){
    return {stage:this.stage,layer:this.layer,scale:this.scale,capacity:this.capacity,
      offset:this.offset,length:this.length,windowStart:Math.max(0,this.offset-this.length)};
  }
  reset(){this.offset=0;this.length=0;}
  _check(count,absoluteOffset,key,value){
    if(!Number.isInteger(count)||count<=0)throw Error('V7.4 KV append count must be positive');
    if(!Number.isInteger(absoluteOffset)||absoluteOffset<0)throw Error('V7.4 KV offset must be a non-negative integer');
    if(absoluteOffset!==this.offset)throw Error(`V7.4 KV offset ${absoluteOffset} does not follow ${this.offset}`);
    const values=this.heads*this.headDim*count;
    if(!(key instanceof Float32Array)||!(value instanceof Float32Array)||key.length!==values||value.length!==values)
      throw Error('V7.4 KV append data has the wrong shape');
    if(count>this.capacity)throw Error('V7.4 KV append exceeds the attention window');
  }
  appendCPU({key,value,count,absoluteOffset=this.offset}){
    this._check(count,absoluteOffset,key,value);
    for(let head=0;head<this.heads;head++)for(let dimension=0;dimension<this.headDim;dimension++){
      for(let position=0;position<count;position++){
        const slot=(absoluteOffset+position)%this.capacity;
        this.kCPU[(head*this.headDim+dimension)*this.capacity+slot]=key[(head*this.headDim+dimension)*count+position];
        this.vCPU[(head*this.capacity+slot)*this.headDim+dimension]=value[(head*count+position)*this.headDim+dimension];
      }
    }
    this.offset+=count;this.length=Math.min(this.capacity,this.length+count);
    return this.metadata();
  }
  async appendGPU({keyBuffer,valueBuffer,count,absoluteOffset=this.offset}){
    if(!this.owner.device)throw Error('V7.4 GPU KV storage has no device');
    if(!keyBuffer||!valueBuffer)throw Error('V7.4 GPU KV append requires source buffers');
    if(!Number.isInteger(count)||count<=0||count>this.capacity)throw Error('V7.4 KV append count is outside the window');
    if(absoluteOffset!==this.offset)throw Error(`V7.4 KV offset ${absoluteOffset} does not follow ${this.offset}`);
    const device=this.owner.device,pipeline=await persistentKV74AppendPipeline(device);
    this._ensureGPU(device,pipeline,keyBuffer,valueBuffer);
    device.queue.writeBuffer(this.params,0,Uint32Array.of(absoluteOffset,count,this.capacity,0));
    const encoder=device.createCommandEncoder({label:'V7.4 persistent KV append'});
    const pass=encoder.beginComputePass({label:`V7.4 KV ${this.stage}/${this.layer}`});
    pass.setPipeline(pipeline);
    pass.setBindGroup(0,this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(this.heads*this.headDim*count/64));
    pass.end();device.queue.submit([encoder.finish()]);
    this.offset+=count;this.length=Math.min(this.capacity,this.length+count);
    return this.metadata();
  }
  _ensureGPU(device,pipeline,keyBuffer,valueBuffer){
    if(this.kBuffer){
      if(this._sourceK!==keyBuffer||this._sourceV!==valueBuffer)throw Error('V7.4 KV source buffers changed during an append sequence');
      return;
    }
    const storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST;
    this.kBuffer=device.createBuffer({label:`V7.4 K ${this.stage}/${this.layer}`,size:this.kCPU.byteLength,usage:storage});
    this.vBuffer=device.createBuffer({label:`V7.4 V ${this.stage}/${this.layer}`,size:this.vCPU.byteLength,usage:storage});
    this.params=device.createBuffer({label:`V7.4 KV params ${this.stage}/${this.layer}`,size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    this._sourceK=keyBuffer;this._sourceV=valueBuffer;
    this.bindGroup=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:{buffer:keyBuffer}},
      {binding:1,resource:{buffer:valueBuffer}},
      {binding:2,resource:{buffer:this.kBuffer}},
      {binding:3,resource:{buffer:this.vBuffer}},
      {binding:4,resource:{buffer:this.params}}
    ]});
  }
  segments(){
    const start=Math.max(0,this.offset-this.length),first=start%this.capacity;
    if(!this.length)return [];
    const count=Math.min(this.length,this.capacity-first);
    return count===this.length?[{absoluteStart:start,slotStart:first,count}]:[
      {absoluteStart:start,slotStart:first,count},
      {absoluteStart:start+count,slotStart:0,count:this.length-count}
    ];
  }
  cpuViews(){
    return {key:this.kCPU,value:this.vCPU,segments:this.segments(),metadata:this.metadata()};
  }
  async readGPU(){
    if(!this.kBuffer||!this.vBuffer)throw Error('V7.4 GPU KV has not been appended');
    const device=this.owner.device,readK=device.createBuffer({size:this.kCPU.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const readV=device.createBuffer({size:this.vCPU.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const encoder=device.createCommandEncoder({label:'V7.4 persistent KV verification readback'});
    encoder.copyBufferToBuffer(this.kBuffer,0,readK,0,this.kCPU.byteLength);
    encoder.copyBufferToBuffer(this.vBuffer,0,readV,0,this.vCPU.byteLength);
    device.queue.submit([encoder.finish()]);
    await Promise.all([readK.mapAsync(GPUMapMode.READ),readV.mapAsync(GPUMapMode.READ)]);
    const key=new Float32Array(readK.getMappedRange().slice(0));
    const value=new Float32Array(readV.getMappedRange().slice(0));
    readK.unmap();readV.unmap();readK.destroy();readV.destroy();
    return {key,value,segments:this.segments(),metadata:this.metadata()};
  }
  destroy(){this.kBuffer?.destroy();this.vBuffer?.destroy();this.params?.destroy();this.kBuffer=this.vBuffer=this.params=this.bindGroup=this._sourceK=this._sourceV=null;}
}

function persistentKV74Contract(){
  return {format:'v7.4-persistent-kv-contract',heads:4,headDim:64,layers:persistentKV74Layers(),
    note:'The V7.3 variable-length ONNX graph still requires a ring-aware attention consumer.'};
}
