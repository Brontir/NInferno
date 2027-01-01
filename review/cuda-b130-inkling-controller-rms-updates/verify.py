#!/usr/bin/env python3
from pathlib import Path
import math,csv,sys,hashlib,tarfile,json,statistics as st
from collections import defaultdict
root=Path(__file__).parent
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit set gpu kind t active arm reps old_us new_us speedup'.split())
for h in csv.DictReader((root/'kits.csv').open()):
    fn=root/'kits'/h['file']
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==h['sha256']
    k=fn.stem
    layer,seed={'cn1':(9,76879),'cn2':(15,76917)}[k]
    with tarfile.open(fn)as f:
        m=json.load(f.extractfile('manifest.json'))
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        r,=m['ranges']
        assert r['name']==f'blk.{layer}.attn_norm.weight'
        assert r['dims']==[2304] and r['bytes']==9216 and r['type']==0
    for rc in sorted((root/'samples'/k).glob('*/*/test.rc')):
        p=rc.parent
        assert int(rc.read_text())==0
        if k=='cn1':
            cells={(b,t,0,a)for a in 'BFDEWXY'for t in (1,2,3,4,6,8,12,16,32)for b in (1,3)}
        else:
            log=(p/'test.log').read_text()
            sm=int(log.split('PASS captured 72 guarded and fallback symbols sms=')[1].split()[0])
            cells=set()
            for b in (1,3):
                for t in range(1,10):
                    active=int(t<=8 and t*3<=sm)
                    for a in ('BFEWX' if active else 'X'):cells.add((b,t,active,a))
        assert f'PASS checks={len(cells)}'in(p/'test.log').read_text()
        v=defaultdict(dict)
        for r in csv.DictReader((p/'run.csv').open()):
            assert int(r['seed'])==seed
            t,kind,w,i=map(int,(r['t'],r['kind'],r['wk'],r['rep']))
            cell=kind,t,w,r['arm']
            times=[float(r[j])for j in ('a0','a1','b0','b1')]
            assert i not in v[cell]and all(x>0 and math.isfinite(x)for x in times)
            v[cell][i]=sum(times[:2])/2,sum(times[2:])/2
        assert set(v)==cells
        for key in sorted(v):
            assert set(v[key])==set(range(7))
            x,y=zip(*v[key].values())
            out.writerow([k,p.parent.name,p.name,*key,7,*[f'{z:.9f}'for z in [st.median(x),st.median(y),st.median(a/b for a,b in zip(x,y))]]])
