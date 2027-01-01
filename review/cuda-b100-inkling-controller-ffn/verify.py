#!/usr/bin/env python3
"""Check all control comparisons and output one observation per timing cell."""
from pathlib import Path
import math,csv,sys,hashlib,tarfile,json
from statistics import median
from collections import defaultdict
root=Path(__file__).parent
trials={
 'ffc':('5460e5423b8e46f1e8cd03c9b60a4755e13a0614e3a4389a80c39b087ec46710',69501,7,9,120,63360),
 'ffch':('2ca982e9a399ad2b6a1e70a30f0a3ee317dbb68784f0f2926ec1484e2c063f54',69597,9,16,0,0),
 'ffch2':('2bad41bafeb74c266b1c49dbcbfe766a2562149419c183833aced95c6bb73a6c',69597,9,16,672,832896)}
def scan(k,p):
    digest,seed,reps,layer,checks,oracles=trials[k]
    test=(p/'test.log').read_text()
    if k=='ffch':
        assert int((p/'test.rc').read_text())==8 and len((p/'run.csv').read_text().splitlines())==1
        return
    assert int((p/'test.rc').read_text())==0 and f'PASS checks={checks} cpu_values={oracles} ' in test,(k,p)
    if k=='ffch2':assert ('dependency=1'if p.name.startswith('RTX_50')else'dependency=0')in test
    pilot=k=='ffc'
    expected={(phase,t,wk,copies,arm)
              for phase in ([1]if pilot else[0,1,2])
              for t in ((1,3,4,8)if pilot else range(1,9)) for wk in [1,2,4]
              for copies in ([12]if phase==2 else[1,12])
              for arm in ('SUVPQ'if pilot else'SP' if phase==0 else'SUVP')}
    data=defaultdict(dict)
    for r in csv.DictReader((p/'run.csv').open()):
        assert int(r['seed'])==seed and int(r['visits'])==24 and int(r['k'])==64 and int(r['n'])==2304
        key=*(int(r[i])for i in ('phase','t','wk','copies')),r['arm']
        rep=int(r['rep'])
        assert rep not in data[key]
        a,b=[(float(r[z+'0'])+float(r[z+'1']))*.5 for z in 'ab']
        assert math.isfinite(a+b)and min(a,b)>0
        data[key][rep]=(a,b,a/b)
    assert data.keys()==expected,(k,p)
    for key in sorted(data):
        assert data[key].keys()==set(range(reps))
        vals=list(data[key].values())
        yield [k,p.parent.name,p.name,*key,reps,*(f'{median(col):.7f}' for col in zip(*vals)),sum(v[2]>=1.05 for v in vals)]
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit batch gpu phase t wk copies arm reps old_us new_us paired rep_ge5'.split())
for k in trials:
    path=root/'kits'/(k+'.tgz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==trials[k][0]
    with tarfile.open(path)as a:
        m=json.load(a.extractfile('manifest.json'))
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        assert len(m['ranges'])==4 and all(w['type']==0 and w['name'].startswith('blk.'+str(trials[k][3])+'.') for w in m['ranges'])
    for p in sorted((root/'samples'/k).glob('*/RTX_*')):out.writerows(scan(k,p))
