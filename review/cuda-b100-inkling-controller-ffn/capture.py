#!/usr/bin/env python3
"""Compare packed and separate captured, unreplayed model pass graphs and write launch counts."""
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
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('packed exact t old_nodes new_nodes old_expand old_control fused wk other_removed other_added'.split())
def size(x):return sum(x.values())
for prefix in ('','separate'):
    if prefix:
        a,b=[read(root/(w+'_separate.csv'))for w in ('old','new')]
    else:
        a,b=[read(root/(w+'.csv'))for w in ('before','after')]
    assert a.keys()==b.keys()=={(e,t)for e in range(2)for t in (1,3,4,8)}
    for key in sorted(a):
        e,t=key
        old,new=a[key],b[key]
        def count(obs,select):return Counter({k:v for k,v in obs.items()if select(k)})
        wk=1 if e else 4
        x=72 if e else 288
        if prefix:x//=2
        expand=count(old,lambda k:k[:6]==(x,1,1,128,1,1) and 'Bf16Decoder'in k[-1] and 'rmma_kernel'in k[-1])
        ctrl=count(old,lambda k:k[:6]==(9*t,1,1,256,1,1) and 'control_kernel'in k[-1])
        fused=count(new,lambda k:k[:6]==(36,1,1,128,1,1) and f'update_ffnILi{wk}E'in k[-1])
        assert size(expand)==(48 if prefix else 24) and size(ctrl)==24
        assert size(fused)==(0 if prefix else 24)
        exp=old if prefix else old-expand-ctrl+fused
        out.writerow([int(not prefix),e,t,size(old),size(new),size(expand),size(ctrl),size(fused),wk,size(exp-new),size(new-exp)])
