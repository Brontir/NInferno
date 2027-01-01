#!/usr/bin/env python3
"""Verify inputs and paired timing records, then write the complete cells table."""
from pathlib import Path
import csv,math,hashlib,sys,tarfile,json
from statistics import median
from collections import defaultdict
root=Path(__file__).parent
kits={'gain':('9066c6cc8e397edf48a2cc539eade791540452460ccbb66c013021ef370e6245',7,66917,176,6),
      'gsix':('8878649ccf187d45a843d3bdee170ed028b1b7ccc9db8584c73db420111fcb31',9,67013,840,9)}
def grid(k):
    for wk in (1,2,4):
        if k=='gain':
            for t in (1,3,4,8):
                for copies in (1,24):
                    for arm in ('BCDSWXYZ' if wk==1 else 'BCSWXYZ'):
                        yield 0,2304,t,wk,copies,arm
        else:
            for arm in ('BCSY' if wk==4 else 'BSY'):
                for t in range(1,9):
                    for phase,copies in ((0,1),(0,12),(1,12)):
                        yield phase,2304,t,wk,copies,arm
                for h in (1024,2048,3072,4096):
                    for t in (1,4,8):
                        yield 0,h,t,wk,12,arm
def read(k,d):
    _,n,seed,checks,_=kits[k]
    log=(d/'test.log').read_text()
    expected=set(grid(k))
    assert int((d/'test.rc').read_text())==0 and f'PASS checks={checks} cpu_values=' in log,(k,d,log[-100:])
    pts=defaultdict(dict)
    for r in csv.DictReader((d/'run.csv').open()):
        assert int(r['seed'])==seed and int(r['visits'])==24 and int(r['k'])==64,r
        key=*(int(r[z])for z in ('phase','n','t','wk','copies')),r['arm']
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
    out.writerow('kit gpu phase hidden t wk copies arm reps old_us new_us paired_ratio wins'.split())
    for k in kits:
        kit=root/'kits'/(k+'.tgz')
        assert hashlib.sha256(kit.read_bytes()).hexdigest()==kits[k][0]
        with tarfile.open(kit)as ar:
            m=json.load(ar.extractfile('manifest.json'))
            assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
            assert len(m['ranges'])==kits[k][4] and all(p['type']==0 for p in m['ranges'])
        for d in sorted((root/'samples'/k).glob('RTX_*')):out.writerows(read(k,d))
if __name__=='__main__':emit()
