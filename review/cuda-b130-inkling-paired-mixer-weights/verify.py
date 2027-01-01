#!/usr/bin/env python3
from pathlib import Path
import math,csv,sys,hashlib,tarfile,json,statistics as st
from collections import defaultdict
root=Path(__file__).parent
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit set gpu layer t h producer arm reps old_us new_us speedup'.split())
for h in csv.DictReader((root/'kits.csv').open()):
    fn=root/'kits'/h['file']
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==h['sha256']
    k=fn.stem
    if k=='dp':
        layers,arms,cols,seed=(6,7,11,13,17),'FPWDN',(1,3,4,8,16),76747
        mark='PASS 30 cases, 300 byte comparisons, 400896 FP64 checks'
    elif k=='dp2':
        layers,arms,cols,seed=(6,10,11,16,17),'BF',(1,2,3,4,6,8,12,16),76811
        mark='PASS 117 cases, 324 byte comparisons, 1089792 FP64 checks'
    with tarfile.open(fn)as f:
        m=json.load(f.extractfile('manifest.json'))
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        assert {x['name']for x in m['ranges']}=={f'blk.{layer}.{tag}.weight'for layer in layers for tag in ('attn_res_query','loop_msg_query')}
        for r in m['ranges']:
            assert r['dims'][0]==2304 and r['bytes']==math.prod(r['dims'])*4 and r['type']==0
    cells={(layer,t,2304,p,a)for a in arms for t in cols for layer in layers for p in (0,1)}
    if k=='dp2':cells.update((l,t,h,p,'B')for l in (10,17)for h in range(256,2304,256)for t in (1,8)for p in (0,1))
    for rc in sorted((root/'samples'/k).glob('*/*/test.rc')):
        p=rc.parent
        assert int(rc.read_text())==0
        assert mark in (p/'test.log').read_text()
        v=defaultdict(dict)
        for r in csv.DictReader((p/'run.csv').open()):
            assert int(r['seed'])==seed
            layer,t,producer,i=map(int,(r['layer'],r['t'],r['producer'],r['round']))
            assert int(r['states'])==(2 if layer==6 else 3 if layer<13 else 4)
            assert int(r['queries'])==(3 if layer%6==5 else 1)
            cell=layer,t,int(r.get('h',2304)),producer,r['arm']
            times=[float(r[j])for j in ('a1_us','a2_us','b1_us','b2_us')]
            assert i not in v[cell]and all(x>0 and math.isfinite(x)for x in times)
            v[cell][i]=sum(times[:2])/2,sum(times[2:])/2
        assert set(v)==cells
        for key in sorted(v):
            assert set(v[key])==set(range(7))
            x,y=zip(*v[key].values())
            out.writerow([k,p.parent.name,p.name,*key,7,*[f'{z:.9f}'for z in [st.median(x),st.median(y),st.median(a/b for a,b in zip(x,y))]]])
