#!/usr/bin/env python3
"""Compare the two captured, unreplayed model pass graphs and write launch counts."""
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
a,b=read(root/'before.csv'),read(root/'after.csv')
assert a.keys()==b.keys()=={(e,t)for e in range(2)for t in (1,3,4,8)}
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('exact t old_nodes new_nodes old_sink new_sink old_grid_x new_grid_x threads other_removed other_added'.split())
for key in sorted(a):
    old,new=a[key],b[key]
    wk=8 if key[0]else 16
    def select(counter,q):
        return Counter({k:v for k,v in counter.items()if k[:6]==(q,1,1,32*wk,1,1) and
                   (('rmma_kernel'in k[-1]and 'Bf16Decoder'in k[-1] and f'RmmaScheduleILi1ELi{wk}ELi1ELi1ELi1E'in k[-1])if q==2 else f'sink_rowsILi{wk}E'in k[-1])})
    oa,ob=select(old,2),select(new,3)
    assert sum(oa.values())==sum(ob.values())==48 and not select(old,3) and not select(new,2)
    a0,b0=old-oa,new-ob
    out.writerow([*key,sum(old.values()),sum(new.values()),sum(oa.values()),sum(ob.values()),2,3,32*wk,sum((a0-b0).values()),sum((b0-a0).values())])
