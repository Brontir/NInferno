#!/usr/bin/env python3
"""Check all archived runs, including the failed first upload. Write one row per timing cell."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import hashlib, json, csv, io, math, sys, tarfile
root=Path(__file__).parent
kits={
    'ctrl1':('68c1c26155f60714a22bb7bb4af72125b1d982be483980d9adebc2f7b76eaaae',65711,7,0,0),
    'ctrl1sync':('8f1ea7f33668d85192b7e5cfb8f43f84fa552f16895b9e423debb4b9152d1149',65711,7,240,3240),
    'ctrl2sync':('d369b753b3411a408fd3974aef6ea069ba990d1bb9895c095e12ad53a260fabc',65773,9,184,3528),
    'ctrl3':('6a8836b6b4f2a1c81a9b27612fd44ca347de29f39254d78b718e12ead4621270',65921,9,144,5832)}
def plans(kit):
    for wk in (8,16):
        for t in range(1,9):
            for copies in (1,24):
                for arm in {'ctrl1sync':'WSG','ctrl2sync':'GD','ctrl3':'D'}[kit]:
                    yield (0,wk,t,copies,arm)
            if kit=='ctrl3' or (kit=='ctrl2sync' and t in (1,3,4,8)):
                for arm in 'RGD' if kit=='ctrl2sync' else 'D':
                    yield (1,wk,t,24,arm)
def read(kit,path):
    _,seed,reps,checks,cpu=kits[kit]
    log=(path/'test.log').read_text()
    rc=int((path/'test.rc').read_text())
    rows=list(csv.DictReader((path/'run.csv').open()))
    if kit=='ctrl1':
        assert rc==3 and not rows and 'cpu ' in log and ' vs ' in log,path
        return
    assert rc==0 and f'PASS checks={checks} cpu_values={cpu} worst=' in log,(path,log[-100:])
    points=defaultdict(dict)
    for r in rows:
        key=(int(r.get('phase',0)),int(r['wk']),int(r['t']),int(r['copies']),r['arm'])
        assert (int(r['seed']),int(r['k']),int(r['n']),int(r['visits']))==(seed,4608,64,24),r
        rep=int(r['rep'])
        assert rep not in points[key],(path,key,rep)
        a,b=[(float(r[c+'0'])+float(r[c+'1']))/2 for c in 'ab']
        assert all(math.isfinite(x)and x>0 for x in (a,b))
        points[key][rep]=(a,b,a/b)
    assert set(plans(kit))==points.keys(),(kit,path,points.keys())
    for key in sorted(points):
        assert set(range(reps))==points[key].keys()
        v=list(points[key].values())
        m=[median(q)for q in zip(*v)]
        yield (kit,path.name,*key,reps,*(f'{x:.7f}' for x in m),sum(r[2]>1 for r in v))
def emit():
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('kit,gpu,phase,wk,t,copies,arm,reps,old_us,new_us,paired_ratio,wins'.split(','))
    for kit in kits:
        tape=root/'kits'/(kit+'.tgz')
        assert hashlib.sha256(tape.read_bytes()).hexdigest()==kits[kit][0]
        with tarfile.open(tape)as ar:
            m=json.load(ar.extractfile('manifest.json'))
            assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
            assert len(m['ranges'])==(3 if kit.startswith('ctrl1')else 9)
            assert all(i['type']==0 and i['dims'] in ([4608,64],[64,2304])for i in m['ranges'])
        assert len(list((root/'samples'/kit).glob('RTX_*')))=={'ctrl1':4,'ctrl1sync':3,'ctrl2sync':5,'ctrl3':5}[kit]
        for path in sorted((root/'samples'/kit).glob('RTX_*')):
            writer.writerows(read(kit,path))
if __name__=='__main__':emit()
