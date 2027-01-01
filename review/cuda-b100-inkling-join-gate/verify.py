#!/usr/bin/env python3
"""Regenerate all per-cell measurements and reject missing or extra samples."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import hashlib,json,csv,math,sys,tarfile
root=Path(__file__).parent
kits={'join1':('5b33b11e6ac0e54ee9996ca3be5973874a0cc9c68f62471248491af441395fc7',65411,7,100,300),
      'join2':('496883f06581dce9d71fe3b9030047151eda742fa0687a0af22ed5144d9f4b36',65531,9,106,212)}
def expected(name,sms):
    production=name=='join2'
    ts=(1,2,3,4,6,8)if production else(1,3,4,8)
    base=[(t,1,1199 if production else 1531,1024,'r') for t in ts]
    base+=[(t,1,2183 if production else 2049,0,'p')for t in (3,4)]
    base+=[(4,b,791 if production else 932,1024,'r')for b in (2,4,8)]
    for t,b,length,w,mode in base:
        for fix in (0,16):
            s=fix or min(16,math.ceil(sms*2/(8*t*b)))
            if s==1 and not production:continue
            for phase in ((0,1,2)if production else (0,1)):
                if s==1 and phase!=1:continue
                for arm in (('O'if phase==2 else 'F')if production else 'SFE'):
                    yield phase,t,b,length,w,s,mode,fix,arm
def read(k,folder):
    digest,seed,n,groups,checks=kits[k]
    log=(folder/'test.log').read_text()
    assert int((folder/'test.rc').read_text())==0
    assert f'PASS groups={groups} checks={checks} cpu_values={128*groups}'in log
    assert ('V13.4.59'in log or 'V12.8.93'in log)
    data=defaultdict(dict)
    sms=set()
    for r in csv.DictReader(open(folder/'run.csv')):
        sms.add(int(r['sms']))
        assert int(r['seed'])==seed
        key=tuple(int(r[c])for c in 'chain t batch len window splits'.split())+(r['mode'],int(r['fixed']),r['arm'])
        rep=int(r['rep'])
        assert rep not in data[key]
        a,b,c,d=[float(r[x])for x in ('a0','b0','b1','a1')]
        assert all(math.isfinite(x)and x>0 for x in(a,b,c,d))
        if k=='join2'and key[0]!=1:assert int(r['graphs'])==24
        data[key][rep]=((a+d)/2,(b+c)/2)
    assert len(sms)==1
    count,=sms
    assert set(data)==set(expected(k,count)),(folder.name,set(data)^set(expected(k,count)))
    for key in sorted(data):
        assert set(data[key])==set(range(n))
        ab=data[key].values()
        v=median(a for a,b in ab),median(b for a,b in ab),median(a/b for a,b in ab),median(a-b for a,b in ab)
        yield (k,folder.name,count,*key,n,*[format(x,'.8f')for x in v],sum(a>b for a,b in ab))
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('stage gpu sms phase t b length window splits mode fixed arm reps a_us b_us ratio saved_us won'.split())
total=0
for k in kits:
    path=root/'kits'/(k+'.tgz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==kits[k][0]
    with tarfile.open(path)as a:
        files=['manifest.json']+(['global/manifest.json']if k=='join1'else[])
        banks=[r for f in files for r in json.loads(a.extractfile(f).read())['ranges']]
        assert len(banks)==2 and all(r['type']==0 and r['dims']==[16,1024]and r['bytes']==65536 for r in banks)
    folders=sorted((root/'samples'/k).iterdir())
    assert len(folders)>=2
    for folder in folders:
        for row in read(k,folder):w.writerow(row)
        total+=kits[k][-1]
print('PASS',total,'complete comparisons',file=sys.stderr)
