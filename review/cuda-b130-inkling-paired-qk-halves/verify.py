#!/usr/bin/env python3
"""Check all timings against the experimental matrix and print paired medians."""
import csv,sys,hashlib,math,json,tarfile,re,statistics as st
from collections import defaultdict
from pathlib import Path
p=Path(__file__).parent
trials={'qk':(8192,76247,7,'BCDF',[1,3,4,8]),'qk2':(7777,76301,7,'BRUVW',[1,2,4,8]),'qk3':(8221,76313,9,'BJKMN',[1,2,3,4,6,8])}
trials['qk4']=(6011,76331,11,'B',list(range(1,9)))
trials['qk5']=(7013,76369,9,'BPU',list(range(1,9)))
trials['qk7']=(7013,76391,9,'BPUXV',list(range(1,9)))
def read(k,src):
    length,seed,reps,arms,widths=trials[k]
    with tarfile.open(p/'kits'/(k+'.tgz'))as f:
        layers=[]
        for prefix in ('','global/'):
            m=json.load(f.extractfile(prefix+'manifest.json'))
            assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
            for r in m['ranges']:
                assert r['dims']==[16,1024]and r['type']==0 and r['bytes']==65536
                layers.append(r['name'])
        assert layers==[f'blk.{b}.attn_rel_bias.weight'for b in (0,14,17)]
    log=(src/'test.log').read_text()
    if int((src/'test.rc').read_text())==2:
        assert 'L172 unknown error'in log and (src/'run.csv').stat().st_size==0
        return
    assert int((src/'test.rc').read_text())==0
    n=127 if k in ('qk4','qk5','qk7')else 119 if k=='qk3'else 111
    result=re.search(fr'PASS groups={n} checks=(\d+) cpu_values={n*128} worst=([.0-9e+-]+)',log)
    assert result and int(result[1])>=n*len(arms) and float(result[2])<0.005
    plan={(t,1,length,w,m,0)for t in widths for m in 'rp' for w in [1024,0]}
    plan|={(4,1,n,1024 if n!=8192 else 0,'r',sp)for n in [128,1024,8192]for sp in [0,16]if n!=8192 or sp}
    plan|={(t,2,2431,0 if t in ((2,6) if k=='qk4'else (2,12))else 1024,m,0)for t in((2,3,6,8)if k=='qk4'else (2,4,12,16))for m in 'rp'}
    expected={(*q,a,j)for q in plan for a in arms for j in (['prod','nr']if k=='qk4'else['prod'])}
    obs=defaultdict(dict)
    shape={}
    for r in csv.DictReader((src/'run.csv').open()):
        sms,t,b,L,w,s,f,rep,rot,graphs=map(int,[r[v]for v in ['sms','t','batch','len','window','splits','fixed','rep','rot','graphs']])
        key=t,b,L,w,r['mode'],f,r['arm'],r.get('compile','prod')
        assert s==(f or min(16,math.ceil(2*sms/(8*t*b))))and int(r['seed'])==seed
        assert rep not in obs[key]and shape.setdefault(key,(sms,s,rot,graphs))==(sms,s,rot,graphs)
        a,b=[(float(r[z+'0'])+float(r[z+'1']))*.5 for z in 'ab']
        assert math.isfinite(a+b)and min(a,b)>0
        obs[key][rep]=a,b,a/b
    assert obs.keys()==expected,(src,obs.keys()^expected)
    for key in sorted(expected):
        assert obs[key].keys()==set(range(reps))
        v=list(obs[key].values())
        yield [k,src.parent.name,src.name,*key,*shape[key],reps,*(f'{st.median(col):.7f}' for col in zip(*v)),sum(row[2]>=1.05 for row in v)]
for row in csv.DictReader((p/'kits.csv').open()):
    assert hashlib.sha256((p/'kits'/row['file']).read_bytes()).hexdigest()==row['sha256']
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit batch gpu t b len window mode fixed arm compile sms splits rot graphs reps old_us new_us paired rep_ge5'.split())
for k in trials:
    for root in sorted((p/'samples'/k).glob('*/RTX_*')):out.writerows(read(k,root))
