#!/usr/bin/env python3
"""Check timings and proof coverage, then reconstruct the complete table."""
from pathlib import Path
import math,csv,sys,hashlib,tarfile,json
from statistics import median
from collections import defaultdict
root=Path(__file__).parent
trials={
 'mnorm':('dd09304453715bcd39a3b089d14e771349470043c29e2619b5643879742f48f8',69313,7,'WDPJF',[3,6,13,19],200,107520),
 'mhld':('e9858d097c7cbde54c9ebcddb009bf5634efd578425361ed6c9736ba7ccc3938',69413,7,'LPCRG',[1,7,14,20,24],225,120960),
 'mproof':('9f6271af28323723b5e543560544cd39d441b297e4e9bf323c33b91f9eefb78e',69531,9,'WZGB',[3,6,13,19,24],648,463680)
}
def scan(k,p):
    digest,seed,reps,arms,layers,checks,oracles=trials[k]
    test=(p/'test.log').read_text()
    assert int((p/'test.rc').read_text())==0 and f'PASS checks={checks} cpu_values={oracles} ' in test,(k,p)
    expected={(norm,ff,l,5 if l==24 else 2+(l-1+ff)//6,t,c)
              for norm in ([0,1]if k=='mproof'else[1])
              for l in layers for ff in ([0] if l==24 else [0,1])
              for t in (1,3,4,8,16) for c in arms}
    data=defaultdict(dict)
    for r in csv.DictReader((p/'run.csv').open()):
        assert int(r['seed'])==seed and int(r['visits'])==24
        key=int(r.get('norm',1)),*(int(r[i])for i in ('ff','layer','count','t')),r['arm']
        rep=int(r['rep'])
        assert rep not in data[key]
        a,b=[(float(r[z+'0'])+float(r[z+'1']))*.5 for z in 'ab']
        assert math.isfinite(a+b)and min(a,b)>0
        data[key][rep]=(a,b,a/b)
    assert data.keys()==expected,(k,p,expected-data.keys())
    for key in sorted(data):
        assert data[key].keys()==set(range(reps))
        vals=list(data[key].values())
        yield [k,p.parent.name,p.name,*key,reps,*(f'{median(col):.7f}' for col in zip(*vals)),sum(v[2]>=1.05 for v in vals)]
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit batch gpu norm ff layer count t arm reps old_us new_us paired gm5'.split())
for k in trials:
    path=root/'kits'/(k+'.tgz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==trials[k][0]
    with tarfile.open(path)as a:
        m=json.load(a.extractfile('manifest.json'))
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        assert len(m['ranges'])==(16 if k=='mnorm'else 18)
        assert all(w['type']==0 and w['dims']==[2304] and w['bytes']==9216 for w in m['ranges'])
    for p in sorted((root/'samples'/k).glob('*/RTX_*')):out.writerows(scan(k,p))
