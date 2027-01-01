#!/usr/bin/env python3
from pathlib import Path
import math,csv,sys,hashlib,tarfile,json,statistics as st,re
from collections import defaultdict
root=Path(__file__).parent
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit set gpu phase t b len window layout fixed splits arm reps old_us new_us speedup'.split())
for h in csv.DictReader((root/'kits.csv').open()):
    fn=root/'kits'/h['file']
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==h['sha256']
    k=fn.stem
    length,arms,seed,reps,groups={'jnew':(5137,'BCPUV',76549,7,107),'j2':(6833,'BCPUV',76589,7,117),'j3':(7179,'P',76657,9,133)}[k]
    with tarfile.open(fn)as f:
        m=json.load(f.extractfile('manifest.json'))
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        layers=[0,14]if k=='jnew'else[18,23]
        assert [x['name']for x in m['ranges']]==[f'blk.{b}.attn_rel_bias.weight'for b in layers]
        for r in m['ranges']:
            assert r['dims']==[16,1024]and r['bytes']==65536 and r['type']==0
    inputs={(t,1,length,w,m,0)for t in range(1,9)for w in (0,1024)for m in ('rp'if k=='j3'else 'r')}
    inputs|={(t,2,2431,0 if t==2 else 1024,'p',0)for t in (2,3,6,8)}
    if k=='jnew':inputs|={(4,1,n,0 if n==8192 else 1024,'r',sp)for n in [128,1024,8192]for sp in [0,16]if n!=8192 or sp}
    else:inputs|={(4,1,1024,1024,'r',sp)for sp in range(2,17)}
    assert len(inputs)+82==groups
    for rc in sorted((root/'samples'/k).glob('*/*/test.rc')):
        p=rc.parent
        assert int(rc.read_text())==0
        log=(p/'test.log').read_text()
        ok=re.search(fr'PASS groups={groups} checks=(\d+) cpu_values={groups*128} worst=([.0-9e+-]+)',log)
        assert ok and float(ok[2])<0.005
        v=defaultdict(dict)
        sms=None
        for r in csv.DictReader((p/'run.csv').open()):
            if sms is None:sms=int(r['sms'])
            assert int(r['seed'])==seed and sms==int(r['sms'])
            cell=(int(r['phase']),int(r['t']),int(r['batch']),int(r['len']),int(r['window']),r['mode'],int(r['fixed']),int(r['splits']),r['arm'])
            times=[float(r[j])for j in ('a0','a1','b0','b1')]
            i=int(r['rep'])
            assert i not in v[cell]and all(x>0 and math.isfinite(x)for x in times)
            v[cell][i]=sum(times[:2])/2,sum(times[2:])/2
        expected=set()
        count=66+44+16+15
        for t,b,n,w,m,sp in inputs:
            splits=sp or min(16,math.ceil(sms*2/(8*t*b)))
            count+=1+(splits>1)
            if splits==1:continue
            phases={0}
            if ((k=='jnew'and t in (1,4))or(k=='j2'and sp==0 and t in (1,3,4))or(k=='j3'and sp==0)):phases.add(1)
            if k=='jnew'and t in (3,8):phases.add(2)
            expected|={(ph,t,b,n,w,m,sp,splits,a)for a in arms for ph in phases}
        assert count*len(arms)==int(ok[1]),(count,ok[1])
        assert set(v)==expected,(rc,list(set(v)^expected)[:4])
        for key in sorted(v):
            assert set(v[key])==set(range(reps))
            x,y=zip(*v[key].values())
            out.writerow([k,p.parent.name,p.name,*key,reps,*[f'{z:.9f}'for z in [st.median(x),st.median(y),st.median(a/b for a,b in zip(x,y))]]])
