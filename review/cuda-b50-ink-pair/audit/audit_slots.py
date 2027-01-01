"""Independent address and contiguous-pair membership checks for all cache geometries."""
def slots():
    count=0
    for capacity in (1,2,3,7,8,15,16,19,23,63,64,65,67,113,1024,1061):
        for p in range(3*capacity+1):
            first=p%capacity
            for two in (False,True):
                wanted=(p+two)%capacity
                calculated=(0 if first+1==capacity else first+1) if two else first
                assert calculated==wanted
                count+=1
    for table in ([3,0,5,1,4,2],[0,2,0,2,0,2],[1,1,0,0],[0]):
        def slot(p):return table[p>>6]*64+(p&63)
        for p in range(len(table)*64):
            for two in (False,True):
                if p+two>=len(table)*64:continue
                first=slot(p)
                calculated=(slot(p+1)if p&63==63 else first+1) if two else first
                assert calculated==slot(p+two)
                count+=1
    print('PASS adjacent rows',count)
def visits():
    count=0
    for n in list(range(1,270))+[511,512,1023,1024,1025,2049,8193]:
        for splits in range(1,17):
            low=73
            span=(n+splits-1)//splits
            seen=[]
            for s in range(splits):
                k0=low+s*span
                k1=min(k0+span,low+n)
                for w in range(4):
                    start=k0+2*w
                    pairs=list(range(start,k1,8))
                    lead=[start]if start<k1 else []
                    for key in pairs:
                        assert lead[-1]==key
                        seen.append(key)
                        if key+1<k1:seen.append(key+1)
                        if key+8<k1:lead.append(key+8)
                    assert lead==pairs
            assert sorted(seen)==list(range(low,low+n))
            count+=1
    print('PASS warp walks',count)
if __name__=="__main__":
    slots()
    visits()
