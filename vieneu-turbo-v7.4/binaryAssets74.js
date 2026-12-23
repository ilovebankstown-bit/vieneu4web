// V7.4 opt-in VTB1 loader. Directory validation and GPU tiling stay aligned
// with V7.3; only decoded-section CRC uses binaryChecksum74().
async function readBinarySection74(container,id,type,width){
  const section=container.sections.get(id);
  if(!section||section.type!==type||section.width!==width)throw Error('Unexpected VieNeu binary section type');
  const {offset,stored,decoded,crc}=section;
  const local=container.file.slice(offset,offset+stored);
  const buffer=type===1
    ?await new Response(local.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
    :await local.arrayBuffer();
  if(buffer.byteLength!==decoded||binaryChecksum74(new Uint8Array(buffer))!==crc)throw Error('VieNeu binary section failed its V7.4 integrity check');
  return buffer;
}

async function readMixedBinary74(container,tiled){
  const [table,weights]=await Promise.all([
    readBinarySection74(container,1,4,4),
    readBinarySection74(container,2,container.kind===1?1:0,1)
  ]);
  const values=new Uint32Array(table),data=new Uint8Array(weights);
  if(values.length!==336||data.length!==49648640)throw Error('Unexpected model dimensions');
  const meta=[];
  for(let i=0;i<values.length;i+=4){
    const entry=Array.from(values.subarray(i,i+4));
    const [book,offset,k,n]=entry;
    if(![256,768,3072].includes(n)||![768,3072].includes(k)||book%4||offset%4||
      book+524288>data.length||offset+1024+n*k/16+n*k*((i/4)%7>=4?3:4)/8>data.length)
      throw Error('Invalid model layout');
    meta.push(entry);
  }
  if(tiled&&container.kind!==3)tileForGPU(meta,data);
  return [meta,data];
}

async function loadVoice74(name,file){
  if(!file){voices[name]=packagedVoices73[name];return;}
  const container=await voiceBinary73(file),index=Object.keys(voices).indexOf(name);
  const anchorID=1+index*2,codesID=anchorID+1,type=container.sections.get(anchorID)?.type;
  if(type!==3&&type!==5)throw Error('Unexpected voice embedding format');
  const [anchor,codes]=await Promise.all([
    readBinarySection74(container,anchorID,type,768),
    readBinarySection74(container,codesID,2,16)
  ]);
  if(type===5&&typeof Float16Array==='undefined')throw Error('FP16 voice profiles require a browser with Float16Array support');
  const values=type===3?new Float32Array(anchor):Float32Array.from(new Float16Array(anchor));
  const tokens=new Uint16Array(codes);
  if(values.length!==768||!values.every(Number.isFinite)||tokens.some(value=>value>1024))throw Error('Invalid binary voice profile');
  voices[name]=[values,Array.from({length:tokens.length/16},(_,row)=>tokens.subarray(row*16,row*16+16))];
}
