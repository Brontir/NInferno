"""Prove the paired 4-bit lookups and full-quad lane exchange by enumeration."""
from pathlib import Path
import math,re,struct,sys
def perm(a,b,sel):
    u=a+(b<<32)
    return sum(((u>>(8*((sel>>(4*j))&7)))&255)<<(8*j) for j in range(4))
def f32(bits):return struct.unpack('<f',struct.pack('<I',bits))[0]
def code(x):return int.from_bytes(struct.pack('<f',x)[2:],'little')
root=Path(sys.argv[1]if len(sys.argv)>1 else 'stock')
src=(root/'src/ops/generic/ggml_iq_tables.cuh').read_text()
def const(n):return [int(s,16) for s in re.findall(r'kIq4nl'+n+r'\d\s*=\s*(0x[0-9a-fA-F]+)',src)]
lo,hi=const('Low'),const('High')
assert len(lo)==len(hi)==4
def bf(q):
    c=perm(q|(q>>4),0,0x4420)
    s=c&0x7777
    sel=((c&0x8888)>>1)|0x3210
    def extract(a,b,c,d):return perm(perm(a,b,s),perm(c,d,s),sel)
    l,h=extract(*lo),extract(*hi)
    return perm(l,h,0x5140),perm(l,h,0x7362)
tab=[]
for p in range(0,256,2):
    q=(p&15)|((p>>4)<<8)
    tab.extend(bf(q|((q+1)<<16)))
assert len(tab)==256
levels=[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]
for key in range(65536):
    c=[key>>(4*i)&15 for i in range(4)]
    q=sum(c[i]<<(8*i) for i in range(4))
    x=q|(q>>4)
    a=bf(q)
    b=(tab[x&255],tab[(x>>16)&255])
    d=[code(levels[j])for j in c]
    assert a==b==(d[0]|(d[1]<<16),d[2]|(d[3]<<16))
print('PASS 65536 IQ4_NL quartets')
for row in range(64):
    expected=[(22*row+i,l)for i in range(22)for l in range(4)]
    for visit in range(11):
        p=[((l&1)<<1)|(l>>1)for l in range(4)]
        v=[expected[(8*visit+2*src):(8*visit+2*src+2)]for src in p]
        for q in range(4):
            w=v[q^1][q&1]
            pair=(w,v[q][1]) if q&1 else (v[q][0],w)
            assert pair==(expected[8*visit+q],expected[8*visit+4+q])
print('PASS all pair words at K704, 64 rows')
