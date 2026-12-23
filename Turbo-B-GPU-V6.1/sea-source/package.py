from pathlib import Path
import numpy as np,base64,gzip,json,struct
def write(name,meta,b):
 data=gzip.compress(b,compresslevel=6,mtime=0)
 print(name,len(b),len(data),flush=True)
 Path('./'+name+'.js').write_text('globalThis.PAYLOAD=['+json.dumps(meta)+",'"+base64.b64encode(data).decode()+"']")
b=bytearray(Path('vien.bin').read_bytes())
_,_,sc,mc,cc,sop,mp,cp=struct.unpack_from('<8I',b)
for off,n in [(sop,sc),(mp,mc*2),(cp,cc*3)]:
 x=np.frombuffer(b,dtype='<u4',count=n,offset=off)
 x[1:]=np.diff(x)
write('seadict',{},b)
write('seacore',{},Path('target/wasm32-unknown-unknown/release/sea_g2p_rs.wasm').read_bytes())
