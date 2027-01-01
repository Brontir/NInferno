import tarfile
from pathlib import Path
from collections import Counter
import math,struct,re
s=tarfile.open(Path(__file__).parent/'kits/both.tgz').extractfile('src/ops/generic/ggml_iq_tables.cuh').read().decode().split('kIq3xxsGrid[256] = {')[1].split('};')[0]
grid=[int(v,16) for v in re.findall(r'0x[0-9a-f]{8}',s)]
assert len(grid)==256
tests=0
for mag in grid:
    pos=0x40404040+mag
    neg=0x40404040-mag
    for t in range(128):
        p=t|((t.bit_count()&1)<<7)
        for side in range(2):
            nib=(p>>(4*side))&15
            mask=nib*0x00204081&0x01010101
            biased=(pos^(mask*127))+mask
            bits=(pos&~(mask*255))|(neg&(mask*255))
            sel=0x3210
            for j in range(4):sel|=((nib>>j)&1)<<(4*j+2)
            v=(pos.to_bytes(4,'little')+neg.to_bytes(4,'little'))
            packed=bytes(v[(sel>>(4*j))&15]for j in range(4))
            assert packed==biased.to_bytes(4,'little')==bits.to_bytes(4,'little')
            for j,b in enumerate(packed):
                m=(mag>>(8*j))&255
                assert (b-64)==(-m if nib&(1<<j)else m)
            tests+=1
print(tests,'quadruplets verified across X,D,E,P,Z')
for b in range(65536):
    h=struct.unpack('<e',struct.pack('<H',b))[0]
    if not math.isfinite(h):continue
    for i in range(16):
        g=struct.unpack('<f',struct.pack('<I',0x41000000|(i<<19)))[0]-7.75
        assert struct.pack('<f',h*(i+.5)*.5)==struct.pack('<f',h*g)
print('All 63488 finite binary16 inputs x 16 scale nibbles preserve FP32 scaling')
for extra,swap in [(0,True),(2,False),(8,False),(0,False)]:
    w=Counter()
    for warp in range(8+extra):
        for side in range(2):
            if warp>=8 and side==0:continue
            if warp<extra and side==1:continue
            w[side,(warp^2 if swap and side and warp<4 else warp&7)]+=1
    assert len(w)==16 and set(w.values())=={1}
print('Ownership unique for all eight K partitions, both Gate and Up')
