#!/usr/bin/env python3
"""Verify all source kits and ordered event samples, then print cells.csv."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import hashlib,json,csv,math,sys,tarfile
root=Path(__file__).parent
kits={
    'append1':('e3c930a49a7aa58d40b23c5953c00c7ab08a1f40c9c23513d65f5941894b94da',66041,7,'ID'),
    'append2':('b82d66037feadb229035d86f51d587ab030a5f8d20f6f55e44728c9cc456ac1d',66119,7,'IDFNPZ'),
    'append3':('7d10fdd0f7e9839f93b12c4d62e2117e9fe31c349e0acf4319f3efc08aa61205',66213,9,'PZ'),
    'append4':('05594585fe5e2998765e816d63ab4a1fc54ed33e0ea134b51666b216bbf108a5',66321,7,'PZ'),
    'append5':('c48f458d4b44212c8bd2b0ce8a20ea3188e6fa6ed4a73f851f4566e91f35fd05',66449,9,'PZ')}
def grid(kit):
    if kit=='append4':
        for k in (1,2):
            for t in (129,256,512,1024,2048):
                for b in (1,2):
                    if t*b<=2048:
                        for c in 'PZ': yield (16 if k==1 else 17,k,t,b,c)
        return
    if kit=='append5':
        for k in range(3):
            for t in (1,3,4,7,8,32,128,129,256,512,1024,2048):
                for b in (1,4,8,-3):
                    if (not k and t>7) or (k==1 and t<8) or (t<=128 and t*abs(b)>128) or (t>128 and b!=1):continue
                    for c in ('Z'if t>128 else 'PZ'):yield (17 if k==2 else 16,k,t,b,c)
        return
    final=kit=='append3'
    for k in range(3):
        layer=(17 if k==2 else 16)if final else (15 if kit=='append1' else 20)
        for t in ((1,2,3,4,5,6,7,8,16,32,64,128)if final else(1,3,4,7,8,16,32)):
            for b in ((1,2,4,8,-3)if final else (1,4,8,-3)):
                if not k and t>7 or final and k==1 and t<8 or t*abs(b)>128:continue
                for arm in kits[kit][3]:yield (layer,k,t,b,arm)
def read(kit,path):
    _,seed,reps,arms=kits[kit]
    log=(path/'test.log').read_text()
    cases=set(grid(kit))
    assert int((path/'test.rc').read_text())==0 and f'PASS {len(cases)} byte comparisons, {len({i[:4] for i in cases})} ' in log,(kit,path,log[-100:])
    pts=defaultdict(dict)
    for r in csv.DictReader((path/'run.csv').open()):
        key=(*[int(r[field])for field in ('layer','kind','t','b')],r['arm'])
        assert (int(r['n']),int(r['seed']))==((4 if key[2]>128 else 12 if kit in ('append3','append5')else 16),seed),r
        rep=int(r['round'])
        assert rep not in pts[key]
        a,b=[(float(r[c+'1_us'])+float(r[c+'2_us']))/2 for c in 'ab']
        assert all(math.isfinite(x)and x>0 for x in(a,b))
        pts[key][rep]=(a,b,a/b)
    assert {k for k in cases if k[3]>0}==pts.keys(),(kit,path,len(pts))
    for key in sorted(pts):
        assert pts[key].keys()==set(range(reps))
        v=list(pts[key].values())
        m=[median(q)for q in zip(*v)]
        yield (kit,path.name,*key,reps,*(f'{x:.7f}' for x in m),sum(r[2]>1 for r in v))
def emit():
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('kit,gpu,layer,kind,t,b,arm,reps,old_us,new_us,paired_ratio,wins'.split(','))
    for kit in kits:
        tape=root/'kits'/(kit+'.tgz')
        assert hashlib.sha256(tape.read_bytes()).hexdigest()==kits[kit][0]
        with tarfile.open(tape)as ar:
            m=json.load(ar.extractfile('manifest.json'))
            assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
            assert len(m['data'])==8 and all(i['ggml_type']==0 for i in m['data'])
        for path in sorted((root/'samples'/kit).glob('RTX_*')):
            writer.writerows(read(kit,path))
if __name__=='__main__':emit()
