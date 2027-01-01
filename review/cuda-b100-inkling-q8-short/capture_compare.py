#!/usr/bin/env python3
"""Compare the three captured, unreplayed model pass graphs and write launch counts."""
import csv,sys,re
from collections import Counter,defaultdict
from pathlib import Path
root=Path(__file__).parent
def read(path):
    out=defaultdict(Counter)
    with path.open(encoding='ascii')as f:
        for line in f:
            exact,t,index,*params=line.strip().split(',',9)
            x,y,z,bx,by,bz=map(int,params[:6])
            # Drop the compiler-local object discriminator only from the Inkling TU.
            local=re.match(r'__nv_static_\d+__(\w+_inkling2_cu_[0-9a-f]+_\d+)__ZN',params[6])
            if local:
                prefix=local[1].rsplit('_',1)[0]
                params[6]=params[6].replace(local[1],prefix+'_OBJ')
            out[int(exact),int(t)][x,y,z,bx,by,bz,params[6]]+=1
    return out
a,b,c=[read(root/(x+'.csv'))for x in ('before','full','after')]
assert a.keys()==b.keys()==c.keys()=={(e,t)for e in range(2)for t in (1,3,4,8)}
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('exact t nodes old_24 full_24 final_24 old_64 full_64 final_64 other_removed_full other_added_full other_removed_final other_added_final'.split())
def sel(counter,q,old):
    return Counter({k:v for k,v in counter.items()if k[:6]==(q,1,1,512,1,1) and
                   (('rmma_kernel'in k[-1]and 'Q8Decoder'in k[-1] and 'RmmaScheduleILi1ELi16ELi1ELi1ELi1E'in k[-1])if old else 'q8_short_store'in k[-1])})
def size(x):return sum(x.values())
for key in sorted(a):
    old,full,final=a[key],b[key],c[key]
    assert size(old)==size(full)==size(final)
    row=[*key,size(old)]
    active=not key[0] and key[1]>1
    exp_full=exp_final=old
    for q,n in [(24,48),(64,96)]:
        oa,ob,oc=sel(old,q,True),sel(full,q,False),sel(final,q,False)
        assert size(ob)==(n if active else 0)
        assert size(oc)==(n if active and q==24 else 0)
        if ob:
            assert size(oa)==n
            exp_full=exp_full-oa+ob
        if oc:exp_final=exp_final-oa+oc
        row.extend([size(oa),size(ob),size(oc)])
    rest=[size(exp_full-full),size(full-exp_full),size(exp_final-final),size(final-exp_final)]
    out.writerow(row+rest)
