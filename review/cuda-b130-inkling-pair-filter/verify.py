#!/usr/bin/env python3
"""Check raw events against the full grid of successful byte tests."""
from collections import defaultdict
import csv,math,json,sys,hashlib,tarfile,statistics as st
from pathlib import Path
p=Path(__file__).parent
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit set gpu t batch mode arm reps old_us new_us speedup'.split())
for h in csv.DictReader((p/'kits.csv').open()):
    fn=p/'kits'/h['file']
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==h['sha256']
    k=fn.stem
    with tarfile.open(fn)as f:
        m=json.load(f.extractfile('manifest.json'))
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        r=m['range']
        assert r['name']==('blk.9.ffn_post_conv.weight' if k=='fc' else 'blk.16.ffn_post_conv.weight')and r['dims']==[4,2304] and r['type']==0
        assert r['sha256']==('0182a9ce2f9b1b2e059ce2d8737995c43d7d1f3b71ac83cdd9e96fb1864c8e68' if k=='fc' else '4ab56c38f6348f90c3d6959919e9fe6d602e343f58568cff2cc07130d4784c53')
    arms,reps,seed,cases={'fc':('BCDEFG',9,76309,80),'fc2':('P',13,76319,100)}[k]
    cells={(t,b,m,a)for a in arms for t in range(1,9)for b in (1,2,4)if t*b<=16 for m in ((0,1,4)if k=='fc2'else(0,1))if m!=1 or b==1}
    for rc in sorted((p/'samples'/k).glob('*/*/test.rc')):
        d=rc.parent
        assert int(rc.read_text())==0
        assert f'PASS groups={cases} checks={cases*len(arms)}'in(d/'test.log').read_text()
        v=defaultdict(dict)
        for r in csv.DictReader((d/'run.csv').open()):
            assert int(r['seed'])==seed
            t,b,m,i=[int(r[j])for j in ('t','batch','mode','rep')]
            c=t,b,m,r['arm']
            times=[float(r[j])for j in ('a0','a1','b0','b1')]
            assert i not in v[c] and all(x>0 and math.isfinite(x)for x in times)
            v[c][i]=(sum(times[:2])/2,sum(times[2:])/2)
        assert set(v)==cells
        for c in sorted(v):
            assert set(v[c])==set(range(reps))
            x,y=zip(*v[c].values())
            out.writerow([k,d.parent.name,d.name,*c,reps,*[f'{z:.9f}'for z in [st.median(x),st.median(y),st.median(a/b for a,b in zip(x,y))]]])
