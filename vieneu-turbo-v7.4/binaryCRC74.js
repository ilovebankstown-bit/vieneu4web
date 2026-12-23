// Slicing-by-eight CRC32 for VTB1 decoded sections.
const binaryCRC74Tables=(()=>{
  const tables=Array.from({length:8},()=>new Uint32Array(256));
  for(let i=0;i<256;i++){
    let value=i;
    for(let bit=0;bit<8;bit++)value=(value>>>1)^((value&1)?0xedb88320:0);
    tables[0][i]=value>>>0;
  }
  for(let table=1;table<8;table++)for(let i=0;i<256;i++){
    const value=tables[table-1][i];
    tables[table][i]=(tables[0][value&255]^(value>>>8))>>>0;
  }
  return tables;
})();

function binaryChecksum74(bytes){
  const tables=binaryCRC74Tables;
  let crc=0xffffffff,index=0;
  while(index+8<=bytes.length){
    const b0=bytes[index],b1=bytes[index+1],b2=bytes[index+2],b3=bytes[index+3];
    const b4=bytes[index+4],b5=bytes[index+5],b6=bytes[index+6],b7=bytes[index+7];
    crc^=(b0|b1<<8|b2<<16|b3<<24)>>>0;
    crc=(tables[7][crc&255]^tables[6][(crc>>>8)&255]^tables[5][(crc>>>16)&255]^tables[4][crc>>>24]^
      tables[3][b4]^tables[2][b5]^tables[1][b6]^tables[0][b7])>>>0;
    index+=8;
  }
  while(index<bytes.length)crc=(crc>>>8)^tables[0][(crc^bytes[index++])&255];
  return (crc^0xffffffff)>>>0;
}
