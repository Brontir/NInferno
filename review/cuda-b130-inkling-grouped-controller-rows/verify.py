#!/usr/bin/env python3
from pathlib import Path
import math,csv,sys,hashlib,tarfile,json,statistics as st
from collections import defaultdict
root=Path(__file__).parent
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit set gpu kind t wk arm reps old_us new_us speedup'.split())
for h in csv.DictReader((root/'kits.csv').open()):
    fn=root/'kits'/h['file']
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==h['sha256']
    k=fn.stem
    layer,arms,seed={'dn1':(16,'HPFQRWL',76711),'dn2':(9,'BCHF',76767),'dn4':(9,'BCHF',76837)}[k]
    with tarfile.open(fn)as f:
        m=json.load(f.extractfile('manifest.json'))
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        assert [x['name']for x in m['ranges'] if 'down' in x['name']]==[f'blk.{layer}.loop_{i}_ctrl_down.weight'for i in 'qkv']
        for r in m['ranges']:
            if 'down' in r['name']:
                assert r['dims']==[4608,64]and r['bytes']==4608*64*4 and r['type']==0
            else:
                assert r['dims']==[64,2304]and r['bytes']==64*2304*4 and r['type']==0
    tt=(1,3,4,8)if k=='dn1'else range(1,9)
    cells={(kind,t,w,a)for a in arms for t in tt for kind in (1,24)for w in (8,16)}
    if k!='dn1':cells.update((124,t,w,'B')for t in (1,3,4,8)for w in (8,16))
    for rc in sorted((root/'samples'/k).glob('*/*/test.rc')):
        p=rc.parent
        assert int(rc.read_text())==0
        if k!='dn1':assert 'PASS route guard symbols and bytes 18 cases' in (p/'test.log').read_text()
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
