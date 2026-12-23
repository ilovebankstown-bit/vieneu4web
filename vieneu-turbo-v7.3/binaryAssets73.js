// VTB1 container: 16-byte header, 32-byte section records, little endian.
// Each record stores ID, type, row width, element count, offset, stored length,
// decoded length and CRC32 of the decoded data. Sections start on 256-byte boundaries.
const binaryCRC73=Uint32Array.from({length:256},(_,i)=>{
 for(let bit=0;bit<8;bit++)i=(i>>>1)^((i&1)?0xedb88320:0);
 return i;
});
function binaryChecksum73(bytes){
 let crc=0xffffffff;
 for(const byte of bytes)crc=(crc>>>8)^binaryCRC73[(crc^byte)&255];
 return (crc^0xffffffff)>>>0;
}

async function openBinary73(file,kind){
 const fixed=new DataView(await file.slice(0,16).arrayBuffer());
 if(fixed.byteLength!==16||fixed.getUint32(0,true)!==0x31425456||fixed.getUint32(4,true)!==1||fixed.getUint32(8,true)!==kind)throw Error('Unexpected VieNeu binary asset format');
 const count=fixed.getUint32(12,true),end=16+count*32;
 if(count!==(kind===4?50:2)||end>file.size)throw Error('Invalid VieNeu binary directory');
 const directory=new DataView(await file.slice(16,end).arrayBuffer());
 const sections=new Map();
 let lastEnd=end;
 for(let i=0;i<count;i++){
  const fields=Array.from({length:8},(_,j)=>directory.getUint32(i*32+j*4,true));
  const [id,type,width,length,offset,stored,decoded,crc]=fields;
  const elementBytes=[1,1,2,4,4,2][type]; // bytes, gzip bytes, UINT16, FP32, UINT32, FP16
  if(sections.has(id)||!elementBytes||!width||!length||length%width||decoded!==length*elementBytes||
    (type!==1&&stored!==decoded)||!stored||offset%256||offset<lastEnd||offset+stored>file.size)throw Error('Invalid VieNeu binary section');
  lastEnd=offset+stored;
  sections.set(id,{type,width,length,offset,stored,decoded,crc});
 }
 if(lastEnd!==file.size)throw Error('Unexpected bytes after VieNeu binary sections');
 return {kind,sections,key:`${file.size}/${binaryChecksum73(new Uint8Array(directory.buffer))}`,file};
}

async function readBinarySection73(container,id,type,width){
 const section=container.sections.get(id);
 if(!section||section.type!==type||section.width!==width)throw Error('Unexpected VieNeu binary section type');
 const {offset,stored,decoded,crc}=section;
 const local=container.file.slice(offset,offset+stored);
 const buffer=type===1?await new Response(local.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer():await local.arrayBuffer();
 if(buffer.byteLength!==decoded||binaryChecksum73(new Uint8Array(buffer))!==crc)throw Error('VieNeu binary section failed its integrity check');
 return buffer;
}

const mixedFiles73=new WeakMap();
function mixedBinary73(file){
 if(!mixedFiles73.has(file))mixedFiles73.set(file,(async()=>{
  const header=new DataView(await file.slice(0,12).arrayBuffer());
  if(header.byteLength!==12)throw Error('Incomplete model container');
  const kind=header.getUint32(8,true);
  if(![1,2,3].includes(kind))throw Error('Select a VieNeu mixed model container');
  return openBinary73(file,kind);
 })());
 return mixedFiles73.get(file);
}

async function readMixedBinary73(container,tiled){
 const [table,weights]=await Promise.all([readBinarySection73(container,1,4,4),readBinarySection73(container,2,container.kind===1?1:0,1)]);
 const values=new Uint32Array(table),data=new Uint8Array(weights);
 if(values.length!==336||data.length!==49648640)throw Error('Unexpected model dimensions');
 const meta=[];
 for(let i=0;i<values.length;i+=4){
  const entry=Array.from(values.subarray(i,i+4));
  const [book,offset,k,n]=entry;
  if(![256,768,3072].includes(n)||![768,3072].includes(k)||book%4||offset%4||book+524288>data.length||
    offset+1024+n*k/16+n*k*((i/4)%7>=4?3:4)/8>data.length)throw Error('Invalid model layout');
  meta.push(entry);
 }
 if(tiled&&container.kind!==3)tileForGPU(meta,data);
 return [meta,data];
}

const voiceFiles73=new WeakMap();
const packagedVoices73={...voices};
function voiceBinary73(file){
 if(!voiceFiles73.has(file))voiceFiles73.set(file,openBinary73(file,4));
 return voiceFiles73.get(file);
}
async function loadVoice73(name,file){
 if(!file){voices[name]=packagedVoices73[name];return;}
 const container=await voiceBinary73(file),index=Object.keys(voices).indexOf(name);
 const anchorID=1+index*2,codesID=anchorID+1,type=container.sections.get(anchorID)?.type;
 if(type!==3&&type!==5)throw Error('Unexpected voice embedding format');
 const [anchor,codes]=await Promise.all([readBinarySection73(container,anchorID,type,768),readBinarySection73(container,codesID,2,16)]);
 if(type===5&&typeof Float16Array==='undefined')throw Error('FP16 voice profiles require a browser with Float16Array support');
 const values=type===3?new Float32Array(anchor):Float32Array.from(new Float16Array(anchor));
 const tokens=new Uint16Array(codes);
 if(values.length!==768||!values.every(Number.isFinite)||tokens.some(value=>value>1024))throw Error('Invalid binary voice profile');
 voices[name]=[values,Array.from({length:tokens.length/16},(_,row)=>tokens.subarray(row*16,row*16+16))];
}
