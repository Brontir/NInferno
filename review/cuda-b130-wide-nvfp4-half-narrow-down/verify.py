#!/usr/bin/env python3
"""Verify complete runs, retain the incomplete early screen separately, print one row per comparison."""
import csv,sys,hashlib,math,json,tarfile,re,statistics as st
from collections import defaultdict
from pathlib import Path
p=Path(__file__).parent
trials={'wide':(8,76127,7,'BDRS'),'w2':(8,76127,7,'BDRS'),'w3':(9,76193,7,'STUVW'),'w4':(16,76229,9,'P')}
def read(k,src):
    layer,seed,reps,arms=trials[k]
    with tarfile.open(p/'kits'/(k+'.tgz'))as f:
        m=json.load(f.extractfile('manifest.json'))
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        assert m['range']['name']==f'blk.{layer}.ffn_down_exps.weight'
        assert m['range']['dims']==[1152,2304,128] and m['range']['type']==40
        rd=f.extractfile('build.sh').read()
        assert (b'-rdc=false'if k=='w4'else b'-rdc=true')in rd
    log=(src/'test.log').read_text()
    if int((src/'test.rc').read_text())==1:
        assert 'range fetch failed' in log and not (src/'run.csv').stat().st_size
        return
    for w in [m['range']]+m.get('side',[]):assert w['sha256']in log
    rc=int((src/'test.rc').read_text())
    if rc!=0:
        assert k=='wide' and rc==3 and 'cpu 'in log
        return
    assert re.search(r'PASS checks=\d+ cpu_values=\d+',log)
    widths=([17,32,64,96,128,160,192]if k in('wide','w2')else
           [17,32,48,64,96,128,160,192]if k=='w3'else[17,24,32,43,48,64,96,128,135,160,192])
    n=3 if k=='w4'else 2
    expected={(t,s,a)for t in widths for s in range(n)for a in arms}
    assert f'PASS checks={len(expected)} 'in log
    obs=defaultdict(dict)
    shape={}
    for r in csv.DictReader((src/'run.csv').open()):
        t,s,rep,grid,jobs,eights=map(int,[r[v]for v in ['t','spread','rep','grid','jobs','eights']])
        key=t,s,r['arm']
        assert grid==128+(t*8+15)//16 and 0<=eights<=jobs<=grid and int(r['seed'])==seed
        assert rep not in obs[key]and shape.setdefault(key,(grid,jobs,eights))==(grid,jobs,eights)
        a,b=[(float(r[z+'0'])+float(r[z+'1']))*.5 for z in 'ab']
        assert math.isfinite(a+b)and min(a,b)>0
        obs[key][rep]=a,b,a/b
    assert obs.keys()==expected
    for key in sorted(expected):
        assert obs[key].keys()==set(range(reps))
        v=list(obs[key].values())
        yield [k,src.parent.name,src.name,*key,*shape[key],reps,*(f'{st.median(col):.7f}' for col in zip(*v)),sum(row[2]>=1.05 for row in v)]
for row in csv.DictReader((p/'kits.csv').open()):
    assert hashlib.sha256((p/'kits'/row['file']).read_bytes()).hexdigest()==row['sha256']
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit batch gpu t spread arm grid jobs eights reps old_us new_us paired rep_ge5'.split())
for k in trials:
    for root in sorted((p/'samples'/k).glob('*/RTX_*')):out.writerows(read(k,root))
