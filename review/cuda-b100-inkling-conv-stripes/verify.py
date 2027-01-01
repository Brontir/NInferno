#!/usr/bin/env python3
"""Materialize every event cell, one row per GPU, arm and workload."""
import csv,hashlib,itertools,json,math,re,sys,tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parent
design={'joint':('OSJ',7,65011,24,70,210),'combination':('J',11,65103,32,78,78)}
design['order']=('RGS',9,65153,32,78,234)
design['recheck']=('J',9,65241,24,148,148)
def expected(k):
    return [(l,0,0,0,t,b)for l,t,b in itertools.product((9,12)if k=='joint'else (15,20),range(1,8),(1,2,3,4,6,8,12,16)if k=='recheck'else (1,4,8))]
def read(k,folder):
    l=(folder/'test.log').read_text()
    assert int((folder/'test.rc').read_text())==0 and 'FAIL' not in l
    arms,n,seed,length,oracles,checks=design[k]
    assert f'PASS {checks} byte comparisons, {oracles} CPU ring' in l
    if k!='joint':
        assert 'PASS seven rejected calls, empty graph' in l and 'CPU ring + FP64 checks' in l
    assert f'seed={seed} reps={n}' in l
    with tarfile.open(root/'kits'/(k+'.tgz'))as kit:
        doc=json.loads(kit.extractfile('manifest.json').read())
        assert len(doc['data'])==8 and sum(a['bytes']for a in doc['data'])==93184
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
