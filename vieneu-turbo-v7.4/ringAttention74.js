// First ring-aware attention candidate for V7.4. It is intentionally a
// standalone kernel until it has passed stage-by-stage decoder parity.
const ringAttention74Shader=`
struct Params {
  absoluteQueryOffset: u32,
  queryCount: u32,
  length: u32,
  capacity: u32,
  historyStart: u32,
  window: u32,
  scale: f32,
  reserved: u32,
}
@group(0) @binding(0) var<storage, read> queries: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

fn score(head: u32, query: u32, key: u32) -> f32 {
  var dot = 0.0;
  for (var dimension = 0u; dimension < 64u; dimension++) {
    let queryIndex = head * params.queryCount * 64u + query * 64u + dimension;
    let keyIndex = (head * 64u + dimension) * params.capacity + key;
    dot += queries[queryIndex] * keys[keyIndex];
  }
  return dot * params.scale;
}

@compute @workgroup_size(64)
fn attend(@builtin(global_invocation_id) id: vec3u) {
  let total = 4u * params.queryCount * 64u;
  if (id.x >= total) { return; }
  let head = id.x / (params.queryCount * 64u);
  let remainder = id.x - head * params.queryCount * 64u;
  let query = remainder / 64u;
  let dimension = remainder - query * 64u;
  let queryAbsolute = params.absoluteQueryOffset + query;
  var maximum = -3.402823466e+38;
  for (var logical = 0u; logical < params.length; logical++) {
    let absolute = params.historyStart + logical;
    if (absolute <= queryAbsolute && queryAbsolute - absolute < params.window) {
      let slot = absolute % params.capacity;
      maximum = max(maximum, score(head, query, slot));
    }
  }
  var denominator = 0.0;
  for (var logical = 0u; logical < params.length; logical++) {
    let absolute = params.historyStart + logical;
    if (absolute <= queryAbsolute && queryAbsolute - absolute < params.window) {
      let slot = absolute % params.capacity;
      denominator += exp(score(head, query, slot) - maximum);
    }
  }
  var result = 0.0;
  for (var logical = 0u; logical < params.length; logical++) {
    let absolute = params.historyStart + logical;
    if (absolute <= queryAbsolute && queryAbsolute - absolute < params.window) {
      let slot = absolute % params.capacity;
      let weight = exp(score(head, query, slot) - maximum) / denominator;
      result += weight * values[(head * params.capacity + slot) * 64u + dimension];
    }
  }
  output[id.x] = result;
}`;

const ringAttention74Pipelines=new WeakMap();
async function ringAttention74Pipeline(device){
  let job=ringAttention74Pipelines.get(device);
  if(!job){
    const module=device.createShaderModule({label:'V7.4 ring attention',code:ringAttention74Shader});
    job=device.createComputePipelineAsync({label:'V7.4 ring attention',layout:'auto',compute:{module,entryPoint:'attend'}})
      .catch(error=>{ringAttention74Pipelines.delete(device);throw error;});
    ringAttention74Pipelines.set(device,job);
  }
  return job;
}

function ringAttention74CPU({query,key,value,absoluteQueryOffset,historyStart,length,capacity,window,scale=1/8}){
  const result=new Float32Array(query.length),queryCount=query.length/(4*64);
  for(let head=0;head<4;head++)for(let q=0;q<queryCount;q++){
    const scores=[];let maximum=-Infinity;
    for(let logical=0;logical<length;logical++){
      const absolute=historyStart+logical;
      if(absolute>absoluteQueryOffset+q||absoluteQueryOffset+q-absolute>=window)continue;
      const slot=absolute%capacity;let dot=0;
      for(let d=0;d<64;d++)dot+=query[(head*queryCount+q)*64+d]*key[(head*64+d)*capacity+slot];
      const score=dot*scale;scores.push([slot,score]);if(score>maximum)maximum=score;
    }
    let denominator=0;for(const [,score] of scores)denominator+=Math.exp(score-maximum);
    for(let d=0;d<64;d++){
      let output=0;
      for(const [slot,score] of scores)output+=Math.exp(score-maximum)/denominator*value[(head*capacity+slot)*64+d];
      result[(head*queryCount+q)*64+d]=output;
    }
  }
  return result;
}

async function ringAttention74GPU(device,{query,key,value,absoluteQueryOffset,historyStart,length,capacity,window,scale=1/8}){
  const pipeline=await ringAttention74Pipeline(device),bytes=value.byteLength;
  const storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST;
  const output=device.createBuffer({size:bytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
  const buffers=[
    device.createBuffer({size:query.byteLength,usage:storage}),
    device.createBuffer({size:key.byteLength,usage:storage}),
    device.createBuffer({size:value.byteLength,usage:storage}),output,
    device.createBuffer({size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST})
  ];
  device.queue.writeBuffer(buffers[0],0,query);device.queue.writeBuffer(buffers[1],0,key);device.queue.writeBuffer(buffers[2],0,value);
  device.queue.writeBuffer(buffers[4],0,new Uint32Array([absoluteQueryOffset,query.length/(4*64),length,capacity,historyStart,window]));
  device.queue.writeBuffer(buffers[4],24,new Float32Array([scale]));
  const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
  const encoder=device.createCommandEncoder({label:'V7.4 ring attention'}),pass=encoder.beginComputePass({label:'V7.4 ring attention'});
  pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(Math.ceil(value.length/64));pass.end();device.queue.submit([encoder.finish()]);
  const read=device.createBuffer({size:bytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const copy=device.createCommandEncoder();copy.copyBufferToBuffer(output,0,read,0,bytes);device.queue.submit([copy.finish()]);
  await read.mapAsync(GPUMapMode.READ);const result=new Float32Array(read.getMappedRange().slice(0));read.unmap();
  for(const buffer of buffers)buffer.destroy();read.destroy();
  return result;
}
