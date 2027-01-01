#!/usr/bin/env python3
"""Verify complete runs, retain the incomplete early screen separately, print one row per comparison."""
import csv,sys,hashlib,math,json,tarfile,re,statistics as st
from collections import defaultdict
from pathlib import Path
p=Path(__file__).parent
trials={'nfp':(8,[76103],7,'BCDEF'),'n2':(16,[76143],7,'BCPRUV'),'n3':(9,[76189,76249],9,'P'),'n4':(9,[76211],7,'PHJLG')}
def read(k,src):
    layer,seeds,reps,arms=trials[k]
    with tarfile.open(p/'kits'/(k+'.tgz'))as f:
        m=json.load(f.extractfile('manifest.json'))
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        assert m['range']['name']==f'blk.{layer}.ffn_down_exps.weight'
        assert m['range']['dims']==[1152,2304,128] and m['range']['type']==40
        assert b'-rdc=true'in f.extractfile('build.sh').read()
    log=(src/'test.log').read_text()
    if int((src/'test.rc').read_text())==1:
        assert 'range fetch failed' in log and not (src/'run.csv').stat().st_size
        return
    for w in [m['range']]+m.get('side',[]):assert w['sha256']in log
    assert int((src/'test.rc').read_text())==0
    pilot=k in ('nfp','n2')
    if not pilot:assert 'PASS scale=256 code=65536 positions=4'in log
    n=18 if k=='nfp'else 24 if k=='n2'else 48
    assert re.search(fr'PASS checks={n*len(arms)} cpu_values=\d+',log)
    expected=set()
    for wk in [4,8]:
        for t in ((1,3,4,8)if pilot else(1,2,3,4,5,6,7,8,12,16,24,32)):
            if wk==4 and t>16:continue
            for s in (0,1,2):
                if pilot and ((s==2 and(k=='nfp'or t not in (1,4)))or(s==0 and t==1)):continue
                if not pilot and ((s==2 and t>8)or(s==0 and t not in(3,4,8))):continue
                for move in(0,1):
                    if move and (t!=4 if pilot else (s!=1 or t not in(4,8))):continue
                    for a in arms:expected.add((wk,t,s,move,a))
    assert len(expected)==n*len(arms)
    obs=defaultdict(dict)
    shape={}
    for r in csv.DictReader((src/'run.csv').open()):
        wk,t,s,move,rep,grid,jobs,seed=map(int,[r[v]for v in ['wk','t','spread','move','rep','grid','jobs','seed']])
        key=wk,t,s,move,r['arm']
        assert grid==(8*t if t<=16 else 128+t) and 0<jobs<=grid and seed in seeds
        assert rep not in obs[key]and shape.setdefault(key,(grid,jobs,seed))==(grid,jobs,seed)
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
out.writerow('kit batch gpu wk t spread move arm grid jobs seed reps old_us new_us paired rep_ge5'.split())
for k in trials:
    for root in sorted((p/'samples'/k).glob('*/RTX_*')):out.writerows(read(k,root))
