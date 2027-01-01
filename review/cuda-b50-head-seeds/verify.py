"""Reproduce the seed-selection experiments using Python 3.10+ without a GPU."""
from pathlib import Path
from statistics import median, geometric_mean as gm
from collections import defaultdict
import csv, hashlib, math, sys, tarfile
root=Path(__file__).resolve().parent
def verify(kit, gpu, d):
    with tarfile.open(root/'kits'/(kit+'.tgz')) as z:
        f={m.name:z.extractfile(m).read() for m in z if m.isfile()}
        hashes={l[66:]:l[:64] for l in f['files.sha256'].decode().splitlines()}
        assert {k:hashlib.sha256(v).hexdigest() for k,v in f.items() if k!='files.sha256'}==hashes
    assert (d/'test.rc').read_text().strip()=='0'
    logs=(d/'test.log').read_text()
    n,trials,seed,total={'screen':(6,7,10297,120),'compare':(10,7,10821,120),
        'final':(5,9,13147,628),'holdout':(5,13,14279,628),'pipeline':(2,15,14483,60),'chain':(2,15,13657,60)}[kit]
    suffix=(f'OK {total} bar and norm comparisons x {n} arms' if kit not in ('chain','pipeline')
            else f'OK {total} complete logit and bound checks')
    assert suffix in logs and 'mismatch' not in logs
    cells=defaultdict(lambda:defaultdict(dict))
    kept={}
    for r in csv.DictReader((d/'run.csv').open()):
        key=tuple(int(r[k])for k in ('rows','h','t','mode'))+(int(r.get('cache','0')),)
        a,b=float(r['forward_us']),float(r['reverse_us'])
        j,k=int(r['trial']),int(r['arm'])
        assert min(a,b)>0 and math.isfinite(a*b) and int(r['seed'])==seed
        assert k not in cells[key][j]
        cells[key][j][k]=math.sqrt(a*b)
        if kit in ('chain','pipeline'):
            c=int(r['kept'])
            assert 0<=c<=key[0] and kept.setdefault(key,c)==c
    shapes=[(151936,3584),(248320,2048),(262144,2816),(262144,3840),(196608,5120)]
    modes,filters,widths=5,2,[1,3,4,7,8,13,16,24,32]
    if kit=='screen':
        shapes=[(151936,3584),(248320,4096),(262144,5376)]
    if kit=='compare':
        shapes=[(151936,5120),(248320,2048),(262144,2816)]
    if kit in ('screen','compare'):modes,filters,widths=4,1,[1,4,8,16,32]
    if kit in ('chain','pipeline'):shapes,filters,widths=shapes[1:4],1,[3,4,8,16]
    assert set(cells)=={(r,h,t,m,c)for r,h in shapes for t in widths for m in range(modes)for c in range(filters)},kit
    for key,tr in sorted(cells.items()):
        assert sorted(tr)==list(range(trials))
        assert all(sorted(v)==list(range(n)) for v in tr.values())
        r,h,t,m,c=key
        v=list(tr.values())
        for arm in range(1,n):
            yield dict(kit=kit,gpu=gpu,rows=r,h=h,t=t,mode=m,pressure=c,arm=arm,
                stock_us=median(p[0] for p in v),candidate_us=median(p[arm] for p in v),
                paired=median(p[0]/p[arm] for p in v),save_us=median(p[0]-p[arm] for p in v),
                vs_controls=median(min(p[i] for i in range(n)if i!=arm)/p[arm] for p in v),
                wins=sum(p[0]>p[arm] for p in v),trials=trials,kept=kept.get(key,''))
rows=[]
for d in sorted((root/'samples').glob('*/*')):
    if d.is_dir():rows.extend(verify(d.parent.name,d.name,d))
expected={'screen':{'RTX_3090','RTX_4060_Ti','RTX_5090'},'compare':{'RTX_3090','RTX_4090','RTX_5080'}}
for k in ('chain','final'):expected[k]=expected['compare']
for k in ('holdout','pipeline'):expected[k]=expected['compare']|{'RTX_3070','RTX_4060_Ti'}
assert set((r['kit'],r['gpu']) for r in rows)=={(k,x)for k,ss in expected.items()for x in ss}
with tarfile.open(root/'kits'/'holdout.tgz')as a:
    s=a.extractfile('bar.cuh').read().decode().split('namespace newbar {')[1]
    src=s[s.index('__global__ __launch_bounds__(kBarThreads)'):s.index('\n}',s.index('below_logit(bar, a.reading.softcap);'))+2]
    assert hashlib.sha256(src.encode()).hexdigest()=='b3fa9820fab8061bfaea376b816997eea358dafafa8cb43fc1e373772d6aa8e6'
with tarfile.open(root/'kits'/'pipeline.tgz')as a:
    assert src in a.extractfile('bar.cuh').read().decode()
for p in sorted(set((r['kit'],r['gpu'],r['pressure'],r['arm']) for r in rows)):
    kit,gpu,c,a=p
    if kit in ('screen','compare')or (kit not in ('chain','pipeline')and a!=4):continue
    group=[r for r in rows if (r['kit'],r['gpu'],r['pressure'],r['arm'])==p]
    rel=[r['paired']for r in group]
    print(kit,gpu,c,len(group),'%.3f→%.3f, %.4fx, worst %.4fx, over controls %.4fx, save %.2f µs'%(
         gm(r['stock_us']for r in group),gm(r['candidate_us']for r in group),gm(rel),min(rel),
         gm(r['vs_controls']for r in group),median(r['save_us']for r in group)),
         sum(v>=1.05 for v in rel),sum(v<1 for v in rel),file=sys.stderr)
w=csv.DictWriter(sys.stdout,list(rows[0]),lineterminator='\n')
w.writeheader()
for r in rows:w.writerow({k:f'{v:.8f}' if type(v)==float else v for k,v in r.items()})
