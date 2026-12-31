"""Independent CPU selector map tests. No CUDA runtime or model files needed."""
def perm(x,y,c):
    pair=(y<<32)|x
    return sum(((pair>>(8*((c>>(4*b))&7)))&255)<<(8*b) for b in range(4))
checked=0
for side in (0,1):
    for j in range(8):
        shift=8*(j%4)
        for byte in range(256):
            adjacent=0x5ca7ed1
            word=(adjacent&~(255<<shift))|(byte<<shift)
            signs=((word>>(4*side))>>shift)&15
            mask=(signs*0x04081020)&0x20202020
            expect=sum(((byte>>(4*side+i))&1)<<(8*i+5) for i in range(4))
            assert mask==expect
            checked+=1
print('PASS independent selector signs',checked)
checked=0
for lane_pair in (0,1):
    for j in range(8):
        shift=8*(j%4)
        selector=[0x5240,0x5341,0x5240,0x5341,0x7260,0x7361,0x7260,0x7361][j]
        for qbyte in range(256):
            position=8*(j//2)
            high=((0x5cffd113&~(255<<position))|(qbyte<<position))>>(2*lane_pair)
            h=high>>(4*(j%2))
            v=perm(0x475efd19,h,selector)&0x03ff03ff
            hi=(v>>(16*((j//2)%2)+8))&3
            want=(qbyte>>(2*lane_pair+4*(j%2)))&3
            assert hi==want
        for low in range(256):
            word=(0x475efd19&~(255<<shift))|(low<<shift)
            v=perm(word,0x5cffd113,selector)&0x03ff03ff
            lo=(v>>(16*((j//2)%2)))&255
            assert lo==low
            checked+=1
print('PASS indices',checked,'low and same count high, changing one byte at a time')
