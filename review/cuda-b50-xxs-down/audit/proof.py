from pathlib import Path
import math,re,struct,sys
def array(path,name):
    text=path.read_text().split(name+'[')[1].split('};')[0]
    return [int(x[2:],16)for x in re.findall(r'0x[0-9a-fA-F]+',text)]
def perm(a,b,sel):
    u=a+(b<<32)
    assert not sel&0x8888
    return sum(((u>>(8*((sel>>(4*j))&7)))&255)<<(8*j) for j in range(4))
def f32(bits):return struct.unpack('<f',struct.pack('<I',bits))[0]
def code(x):return struct.pack('<f',x)
root=Path(sys.argv[1]if len(sys.argv)>1 else 'stock')
levels=array(root/'src/ops/moe/moe_iq2_levels.cuh','kIq2xxsLevels')
grid=array(next((root/'src').rglob('ggml_iq_tables.cuh')),'kIq2xxsGrid')
assert len(levels)==256 and len(grid)==512
for digit in range(32768):
    lev=levels[digit&255];sg=digit>>8
    sg|=(sg.bit_count()&1)<<7
    for side in range(2):
        s=perm(0x00524140,0,lev>>(16*side))|((((sg>>(4*side))&15)*0x204081 & 0x1010101)<<5)
        u=grid[(digit&255)*2+side]
        converted=0x40404040 | ((u>>4)&0x03030303) | ((u&0x20202020)>>1)
        assert converted==perm(0x00524140,0,lev>>(16*side))
        for j in range(2):
            word=perm(0x002cc800,0xc2c14241,s>>(16*j))
            for k in range(2):
                v=(grid[(digit&255)*2+side]>>(8*(2*j+k)))&255
                if sg>>(4*side+2*j+k)&1:v=-v
                assert (word>>(16*k))&65535==int.from_bytes(code(v)[2:],'little')
print('PASS 262144 BF16 operand words')
for hf in range(65536):
    d=struct.unpack('<e',struct.pack('<H',hf))[0]
    if not math.isfinite(d): continue
    for n in range(16):
        q=f32(0x40800000 | n<<19)
        a=d*(n+.5)*.25
        b=d*(q-3.875)
        assert code(a)==code(b)
print('PASS all finite half scales for direct multiplication')
