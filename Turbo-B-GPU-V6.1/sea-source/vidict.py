from pathlib import Path
from seap import *
m,c,_=load_bin(Path('python/sea_g2p/sea_g2p.bin'))
print(len(m),len(c))
write_bin_v2(Path('vien.bin'),m,c,{})
