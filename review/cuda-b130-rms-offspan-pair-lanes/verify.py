#!/usr/bin/env python3
from pathlib import Path
import math,csv,sys,hashlib,tarfile,json,statistics as st
from collections import defaultdict
root=Path(__file__).parent
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit set gpu d t arm reps old_us new_us speedup'.split())
for h in csv.DictReader((root/'kits.csv').open()):
    fn=root/'kits'/h['file']
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==h['sha256']
    k=fn.stem
    layer,arms,seed,reps,checks={'rga':(9,'BCDFP',76631,7,600),'rgb':(15,'BP',76679,9,414)}[k]
    with tarfile.open(fn)as f:
        m=json.load(f.extractfile('manifest.json'))
        assert [x['revision']for x in m]==['8078d149286eec7193795413b9e0643da6d11fa1','f2d3fe3694501008786e81e5f20360cbf715496a','c099eb48e663fd284577b04978a94ffccb261841']
        for r,d in zip(m,[2304,2688,2816],strict=True):
            assert r['name']==f'blk.{layer}.attn_norm.weight'
            assert r['dims']==[d]and r['bytes']==d*4 and r['type']==0
    grid=[1,2,3,4,6,8,12,16]+([32,64,128,256]if k=='rga'else [])
    cells={(d,t,a)for a in arms for t in grid for d in [2052,2112,2304,2432,2556,2564,2688,2816,2880,3068]if d in [2304,2688,2816]or t in [1,8,32]}
    for rc in sorted((root/'samples'/k).glob('*/*/test.rc')):
        p=rc.parent
        assert int(rc.read_text())==0
        assert f'PASS checks={checks}'in(p/'test.log').read_text()
        v=defaultdict(dict)
        for r in csv.DictReader((p/'run.csv').open()):
            assert int(r['seed'])==seed
            t,d,i=map(int,(r['t'],r['d'],r['rep']))
            cell=d,t,r['arm']
            times=[float(r[j])for j in ('a0','a1','b0','b1')]
            assert i not in v[cell]and all(x>0 and math.isfinite(x)for x in times)
            v[cell][i]=sum(times[:2])/2,sum(times[2:])/2
        assert set(v)==cells
        for key in sorted(v):
            assert set(v[key])==set(range(reps))
            x,y=zip(*v[key].values())
            out.writerow([k,p.parent.name,p.name,*key,reps,*[f'{z:.9f}'for z in [st.median(x),st.median(y),st.median(a/b for a,b in zip(x,y))]]])
