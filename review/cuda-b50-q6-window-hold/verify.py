"""Reproduce the four-step copy experiments using Python 3.10+ without a GPU."""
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
    n,trials,seed,total={'copy':(5,7,14921,64),'decode':(9,7,14993,64),'lanes':(9,7,15113,48),
        'pick':(5,9,15403,80),'av':(2,9,101911,176),'wide':(2,9,102111,80),'api':(2,9,107073,272),'split':(8,7,10573,44),'splitrdc':(8,7,10573,44)}[kit]
    suffix=(f'OK {total} Q6 copy cells, logits + seed vectors' if kit not in ('wide','api')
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
        if kit in ('wide','api'):
            c=int(r['kept'])
            assert 0<=c<=key[0] and kept.setdefault(key,c)==c
    hs=[2048,2560,2816,3584,3840,4096,5120,6144]
    widths=[1,3,4,8,13,16,24,32]
    if kit=='lanes':widths=[17,20,24,27,30,32]
    if kit=='pick':widths=[17,18,20,21,24,27,28,30,31,32]
    if kit=='av':widths=list(range(17,33));hs+=[2688,3072,3456]
    if kit.startswith('split'):widths=[17,23,26,32];hs+=[2688,3072,3456]
    if kit=='wide':widths=[17,23,26,32];hs=[2048,2688,3840,5120]
    shapes=[(248320 if kit=='wide' and h==2048 else 262144,h)for h in hs]
    modes,filters=(5 if kit=='wide'else 1),1
    if kit=='api':
        direct={(248320 if h==2048 else 262144,h,t,5,0)for h in hs+[2688,3072,3456,4608]for t in range(17,33)}
        chain={(248320 if h==2048 else 262144,h,t,m,0)for h in (2048,2688,3840,5120)for t in (17,23,26,32)for m in range(5)}
        assert set(cells)==direct|chain
    else:assert set(cells)=={(r,h,t,m,c)for r,h in shapes for t in widths for m in range(modes)for c in range(filters)},kit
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
assert rows
matched={k:sorted({r['gpu'] for r in rows if r['kit']==k})for k in sorted({r['kit']for r in rows})}
assert matched=={'copy': ['RTX_3090', 'RTX_4060_Ti', 'RTX_4090', 'RTX_5080'], 'decode': ['RTX_3060', 'RTX_3070', 'RTX_3080', 'RTX_3090', 'RTX_4080S', 'RTX_5080'], 'lanes': ['RTX_3070', 'RTX_3090', 'RTX_4080S', 'RTX_5080'], 'pick': ['RTX_3060', 'RTX_4080S'], 'av': ['RTX_4060_Ti', 'RTX_4080S', 'RTX_5070_Ti', 'RTX_5080'], 'wide': ['RTX_4060_Ti', 'RTX_4080S', 'RTX_5070_Ti', 'RTX_5080'], 'split': ['RTX_3090', 'RTX_4060_Ti', 'RTX_4080S'], 'splitrdc': ['RTX_4060_Ti', 'RTX_4080S'], 'api': ['RTX_4060_Ti', 'RTX_4080S', 'RTX_5070_Ti', 'RTX_5080', 'RTX_5080_repeat']}
for k in ('copy_only','pipeline'):
    direct=k=='copy_only'
    for card in ['all']+matched.get('api',[]):
        q=[r for r in rows if r['kit']=='api' and (r['mode']==5)==direct and (r['gpu']==card or card=='all' and not r['gpu'].endswith('_repeat'))]
        if not q:continue
        ratios=[r['paired']for r in q]
        print(k,card,len(q),*(round(median(r[n]for r in q),3) for n in ('stock_us','candidate_us')),
              round(gm(ratios),5),round(median(ratios),5),
              sum(x>=1.05 for x in ratios),sum(x<1 for x in ratios),round(min(ratios),5),file=sys.stderr)
writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
writer.writeheader()
writer.writerows(rows)
