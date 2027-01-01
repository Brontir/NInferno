#!/usr/bin/env python3
"""Materialize every event cell, one row per GPU, arm and workload."""
import csv,hashlib,itertools,json,math,re,sys,tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parent
design={'conv':('BCDEFHJ',7,64735,24,162,1134),'trial':('DEGKPQU',7,64777,24,189,1323),'proof':('PQ',11,64857,32,249,498)}
design['again']=('PQ',11,64891,32,249,498)
design['secure']=('P',9,64947,32,249,249)
def expected(k):
    if k=='conv':
        return [(l,x,int(x==2 or x==1 and l==9),int(x==0 and l==11),t,b)
            for l,x,t,b in itertools.product((9,11),(0,1,2),(1,2,3,4,5,7),(1,4,8))
            if not (x==2 and l==11)]
    return [(l,x,int(x==2 or x==1 and l==17),int(x==0 and l==17),t,b)
        for l,x,t,b in itertools.product((12,17),(0,1,2),range(1,8),(1,4,8))
        if not (x==0 and l==17)]
def read(k,folder):
    l=(folder/'test.log').read_text()
    assert int((folder/'test.rc').read_text())==0 and 'FAIL' not in l
    arms,n,seed,length,oracles,checks=design[k]
    assert f'PASS {checks} byte comparisons, {oracles} oracle calls' in l
    assert f'seed={seed} reps={n}' in l
    with tarfile.open(root/'kits'/(('proof'if k=='again'else k)+'.tgz'))as kit:
        doc=json.loads(kit.extractfile('manifest.json').read())
        assert len(doc['data'])==8 and sum(a['bytes']for a in doc['data'])==212992
        for a in doc['data']:
            assert 'verified {} {} {}'.format(a['file'],a['bytes'],a['sha256'])in l
    seen=defaultdict(dict)
    for row in csv.DictReader(open(folder/'run.csv',newline='')):
        assert int(row['seed'])==seed and int(row['n'])==length
        job=tuple(int(row[z])for z in ('layer','kind','add','dynamic','t','b'))+(row['arm'],)
        r=int(row['round'])
        assert r not in seen[job]
        a,b,c,d=(float(row[z+'_us'])for z in ('a1','b1','b2','a2'))
        assert all(math.isfinite(x)and x>0 for x in(a,b,c,d))
        seen[job][r]=((a+d)/2,(b+c)/2)
    assert set(seen)=={e+(arm,)for e in expected(k)for arm in arms}
    for job in sorted(seen):
        assert set(seen[job])==set(range(n))
        ab=list(seen[job].values())
        v=median(a for a,b in ab),median(b for a,b in ab),median(a/b for a,b in ab),median(a-b for a,b in ab)
        yield (*job,n,*[format(x,'.8f')for x in v],sum(a>b for a,b in ab))
plain=csv.writer(sys.stdout,lineterminator='\n')
plain.writerow('case,gpu,layer,kind,add,dynamic,t,b,arm,n,a_us,b_us,ratio,saved_us,won'.split(','))
total=0
for k in design:
    for folder in sorted((root/'samples'/k).iterdir()):
        if not folder.is_dir():continue
        for row in read(k,folder):
            plain.writerow([k,folder.name,*row])
        total+=design[k][-1]
print('PASS',total,'complete comparisons',file=sys.stderr)
