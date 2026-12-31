"""Independent check of logical split ranks against sorted set-bit positions."""
from random import Random

def rank_map(words,chosen):
    # Simulate the 128-thread partition and the CTA count/exclusive scan.
    per=(len(words)+127)//128
    ranges=[]
    place=0
    for tid in range(128):
        p=tid*per
        q=min(p+per,len(words))
        own=sum(bin(words[i]).count("1") for i in range(p,q))
        ranges.append((p,q,place,own))
        place+=own
    assert place==len(chosen)<=513
    for lo in range(0,len(chosen),32):
        held=min(32,len(chosen)-lo)
        marks=[-1]*32
        masks=[0]*32
        for p,q,place,own in ranges:
            if place+own<=lo or place>=lo+held:continue
            for w in range(p,q):
                if place>=lo+held:break
                x=words[w]
                end=place+bin(x).count("1")
                if x and end>lo:
                    slot=max(place-lo,0)
                    assert marks[slot]<0 and 0<=slot<held and lo-place<=31
                    marks[slot]=(w<<5)|max(lo-place,0)
                    masks[slot]=x
                place=end
        leaders=sum(1<<i for i in range(32) if marks[i]>=0)
        assert leaders&1
        for lane in range(32):
            slot=lane if lane<held else 0
            owner=(leaders&(((2<<slot)-1)&0xffffffff)).bit_length()-1
            id_=marks[owner]
            word=masks[owner]
            # __fns(x,0,k) selects the k-th set bit, 1-based.
            for _ in range((id_&31)+slot-owner):
                word&=word-1
            assert word
            pool=(id_&~31)+(word&-word).bit_length()-1
            assert pool==chosen[lo+slot]

def check(x,count):
    words=[0]*count
    for i in x:words[i//32]|=1<<(i&31)
    rank_map(words,sorted(x))

if __name__=='__main__':
    rng=Random(1703)
    cases=0
    for skip in range(32):
        for take in range(1,33):
            # A split with a first word already partly consumed by its predecessor.
            x=list(range(32-skip))+list(range(32*63,32*63+skip+take))
            check(x,129)
            cases+=1
    for n in (1,33,64,65,127,128,129,255,257,513,1025,2049,4097):
        for m in (0,1,2,7,8,9,15,16,17,31,32,33,511,512,513):
            if m>n*32:continue
            for x in (list(range(m)),list(range(32*n-m,32*n)),rng.sample(range(32*n),m)):
                check(x,n)
                cases+=1
    print('PASS',cases,'split rank cases')
