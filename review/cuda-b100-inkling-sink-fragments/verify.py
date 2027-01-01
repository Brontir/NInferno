#!/usr/bin/env python3
"""Verify inputs and paired timing records, then write the complete cells table."""
from pathlib import Path
import csv,math,hashlib,sys,tarfile,json
from statistics import median
from collections import defaultdict
root=Path(__file__).parent
kits={'sink':('b555f007cac38fe8c86f2af76f350c78c03a6f235eabe1b31f7501b8dd02ce46',7,67613,144,9),
      'sink2':('52fa3d6d245221262a7f6bb424db56f5a494d43bbf70e21bb10662e3308d3fcb',9,67853,560,18)}
def grid(k):
    for wk in (8,16):
        for t in ((1,3,4,8)if k=='sink'else range(1,9)):
            for copies in (1,24):
                for arm in ('LDHFPTQXV' if k=='sink' else 'LDRU'):
                    yield 2304,24,t,wk,copies,arm
        if k=='sink2':
            for t in (1,4,8):
                for h in (1024,1344,2048,3072,4096):
                    for n in (8,24,64):
                        for arm in 'LDRU':
                            yield h,n,t,wk,1,arm
def read(k,d):
    _,n,seed,checks,_=kits[k]
    log=(d/'test.log').read_text()
    expected=set(grid(k))
    assert int((d/'test.rc').read_text())==0 and f'PASS checks={checks} cpu_values=' in log,(k,d,log[-100:])
    pts=defaultdict(dict)
    for r in csv.DictReader((d/'run.csv').open()):
        assert int(r['seed'])==seed and int(r['visits'])==48 and int(r['phase'])==0,r
        key=*(int(r[z])for z in ('k','n','t','wk','copies')),r['arm']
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
    out.writerow('kit gpu k n t wk copies arm reps old_us new_us paired_ratio wins'.split())
    for k in kits:
        kit=root/'kits'/(k+'.tgz')
        assert hashlib.sha256(kit.read_bytes()).hexdigest()==kits[k][0]
        with tarfile.open(kit)as ar:
            m=json.load(ar.extractfile('manifest.json'))
            assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
            assert len(m['ranges'])==1 and all(p['type']==30 and p['name']==f'blk.{kits[k][4]}.attn_sink_proj.weight' for p in m['ranges'])
        for d in sorted((root/'samples'/k).glob('RTX_*')):out.writerows(read(k,d))
if __name__=='__main__':emit()
