#!/usr/bin/env python3
"""Verify inputs and paired timing records, then write the complete cells table."""
from pathlib import Path
import csv,math,hashlib,sys,tarfile,json
from statistics import median
from collections import defaultdict
root=Path(__file__).parent
kits={'dual':('0066a6ed5b4d954f236a11200ce2e8fbfa285a372a26372556ac710d73a029a8',7,66541,'TRPV',[6,7,11,13,17]),
      'dcheck':('f33f060293fe694ce42a1a0040fa849fd31767eae2c10afa4577b6763fc19cdf',9,66631,'TFP',[6,10,11,16,17]),
      'dfinal':('499c7984a2acc98ea6397c8bffa7abee6e573aac93867fafca7eae33b463b94a',9,66891,'TFP',[6,10,11,16,17])}
def grid(k):
    for h in range(256 if k!='dual'else 2304,2305,256):
        for l in kits[k][4]:
            for t in ((1,8,16) if h<2304 else range(1,17) if k!='dual' else (1,3,4,8,16,32)):
                yield h,l,t
def read(k,d):
    _,n,seed,arms,layers=kits[k]
    log=(d/'test.log').read_text()
    expected=set(grid(k))
    cnt=len(expected)+len(layers)
    checks=cnt*2*len(arms)
    assert int((d/'test.rc').read_text())==0 and f'PASS {cnt} cases, {checks} byte comparisons,' in log,(k,d,log[-100:])
    pts=defaultdict(dict)
    for r in csv.DictReader((d/'run.csv').open()):
        h,t,l=int(r.get('h',2304)),int(r['t']),int(r['layer'])
        arm=r['arm']
        assert arm in arms and int(r['seed'])==seed
        assert int(r['states'])==(2 if l==6 else 3 if l<13 else 4)
        assert int(r['queries'])==(3 if l in (11,17)else 1)
        rep=int(r['round'])
        key=h,l,t,arm
        assert rep not in pts[key]
        a,b=[(float(r[q+'1_us'])+float(r[q+'2_us']))*.5 for q in 'ab']
        assert all(math.isfinite(x)and x>0 for x in(a,b))
        pts[key][rep]=(a,b,a/b)
    assert set(pts)=={(*key,c)for key in expected for c in arms}
    for key in sorted(pts):
        assert pts[key].keys()==set(range(n))
        samples=list(pts[key].values())
        m=[median(col)for col in zip(*samples)]
        yield k,d.name,*key,n,*(f'{x:.7f}' for x in m),sum(r[2]>1 for r in samples)
def emit():
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('kit gpu hidden layer t arm reps old_us new_us paired_ratio wins'.split())
    for k in kits:
        kit=root/'kits'/(k+'.tgz')
        assert hashlib.sha256(kit.read_bytes()).hexdigest()==kits[k][0]
        with tarfile.open(kit)as ar:
            m=json.load(ar.extractfile('manifest.json'))
            assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
            assert len(m['ranges'])==10 and all(p['type']==0 for p in m['ranges'])
        for d in sorted((root/'samples'/k).glob('RTX_*')):out.writerows(read(k,d))
if __name__=='__main__':emit()
