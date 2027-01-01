#!/usr/bin/env python3
"""Verify inputs and paired timing records, then write the complete cells table."""
from pathlib import Path
import csv,math,hashlib,sys,tarfile,json
from statistics import median
from collections import defaultdict
root=Path(__file__).parent
kits={'qeight':('877dd660701bfa375c0842690a8ac3b77ce27396344e0d3144d61e5ac36c8a39',7,68113,192,9),
      'qproof':('966204a5701ed993b98eededa6636ee7f067820d293f4238d49689147a1d543a',9,68453,349,16),
      'qchain':('7114f95175df86c7b2f87bdedf5a0bb9f0fcc4ee9e5a3c91efd6cc525426e5b3',9,68731,397,16),
      'qguard2':('6902d67f4666874c34bcbf4ed521cd6391a0379d0ea5849c56272b26c6a4d96a',9,68947,256,16)}
def grid(k):
    if k=='qeight':
        for n in (384,1024,3072):
            for t in (1,3,4,8):
                for copies in (1,24):
                    for arm in 'LHMDSYWP':
                        yield 0,2304,n,t,8 if n==3072 else 16,copies,arm
    else:
        for arm in ('LPRUW' if k=='qguard2' else 'LPRU'):
            for n,role in ((384,1),(1024,2),(1024,3),(2432,4)):
                if role==4 and k=='qproof':continue
                for t in range(1,9):
                    for copies in (1,24):
                        yield role,2304,n,t,16,copies,arm
            if k=='qguard2':continue
            for t in (1,4,8):
                for h in (1024,2048,3072,4096):
                    for n in (128,512,1024):
                        yield 0,h,n,t,16,1,arm
def read(k,d):
    _,n,seed,checks,_=kits[k]
    log=(d/'test.log').read_text()
    expected=set(grid(k))
    assert int((d/'test.rc').read_text())==0 and f'PASS checks={checks} cpu_values=' in log,(k,d,log[-100:])
    if k=='qguard2':assert 'sms=' in log
    if k in ('qchain','qguard2'):assert ('dependency=1' if d.name.startswith('RTX_50') else 'dependency=0') in log
    pts=defaultdict(dict)
    for r in csv.DictReader((d/'run.csv').open()):
        assert int(r['seed'])==seed and int(r['visits'])==24,r
        key=*(int(r[z])for z in ('phase','k','n','t','wk','copies')),r['arm']
        rep=int(r['rep'])
        assert rep not in pts[key]
        a,b=[(float(r[q+'0'])+float(r[q+'1']))*.5 for q in 'ab']
        assert all(math.isfinite(x)and x>0 for x in(a,b))
        pts[key][rep]=(a,b,a/b)
    assert set(pts)==expected
    for key in sorted(pts):
        assert pts[key].keys()==set(range(n))
        samples=list(pts[key].values())
        m=[median(col)for col in zip(*samples)]
        yield k,d.name,*key,n,*(f'{x:.7f}' for x in m),sum(r[2]>1 for r in samples)
def emit():
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('kit gpu phase k n t wk copies arm reps old_us new_us paired_ratio wins'.split())
    for k in kits:
        kit=root/'kits'/(k+'.tgz')
        assert hashlib.sha256(kit.read_bytes()).hexdigest()==kits[k][0]
        with tarfile.open(kit)as ar:
            m=json.load(ar.extractfile('manifest.json'))
            assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
            assert len(m['ranges'])==3 and all(p['type']==8 and p['name'].startswith(f'blk.{kits[k][4]}.attn_') for p in m['ranges'])
        for d in sorted((root/'samples'/k).glob('RTX_*')):out.writerows(read(k,d))
if __name__=='__main__':emit()
