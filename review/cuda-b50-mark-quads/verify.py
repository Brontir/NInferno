"""Reproduce the row compaction experiments using Python 3.10+ without a GPU."""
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
    k=kit.removesuffix('rdc')
    n,trials,seed,total={'mark':(7,7,10573,108),'marks':(10,7,51507,112),'mini':(12,7,51721,112),
        'qmark':(2,13,51883,288),'pipe':(2,13,51881,120)}[k]
    suffix=(f'OK {total} mark checks x 7 arms' if k=='mark' else f'OK {total} mark cells, kept sets + overwritten logits' if k!='pipe'
            else f'OK {total} complete logit and bound checks')
    assert suffix in logs and 'mismatch' not in logs
    cells=defaultdict(lambda:defaultdict(dict))
    kept={}
    for r in csv.DictReader((d/'run.csv').open()):
        key=tuple(int(r.get(k,0))for k in ('rows','h','t','mode'))+(int(r.get('cache','0')),)
        a,b=float(r['forward_us']),float(r['reverse_us'])
        j,k=int(r['trial']),int(r['arm'])
        assert min(a,b)>0 and math.isfinite(a*b) and int(r['seed'])==seed
        assert k not in cells[key][j]
        cells[key][j][k]=math.sqrt(a*b)
        if 'kept' in r:
            c=int(r['kept'])
            assert 0<=c<=key[0] and kept.setdefault(key,c)==c
    job=kit.removesuffix('rdc')
    sizes=[151936,248320,262144]
    widths=[1,3,4,8,13,16,24,32]
    if job=='mark':
        widths=[1,3,4,7,8,12,16,24,32]
        expect={(r,0,t,m,0)for r in sizes for t in widths for m in range(2)}
    elif job=='pipe':
        widths=[1,3,7,8,12,16,24,32]
        expect={(248320 if h==2048 else 262144,h,t,m,0)for h in (2048,2816,3840)for t in widths for m in range(5)}
    else:
        if job=='qmark':
            sizes+=[196608]
            widths=[1,2,3,4,5,7,8,9,11,13,16,17,23,26,31,32]
        expect={(r,0,t,m,0)for r in sizes+[32840]for t in widths for m in range(6)if (r==32840)==(m>=4)}
    assert set(cells)==expect,(kit,len(cells),len(expect))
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
assert matched=={'mark': ['RTX_3090', 'RTX_4090', 'RTX_5080'], 'marks': ['RTX_3090', 'RTX_4060_Ti', 'RTX_4080S', 'RTX_5070_Ti'], 'minirdc': ['RTX_3090', 'RTX_4060_Ti', 'RTX_4080S'], 'mini': ['RTX_5080'], 'qmarkrdc': ['RTX_3090', 'RTX_4080S'], 'qmark': ['RTX_5070_Ti', 'RTX_5080'], 'pipe': ['RTX_3090', 'RTX_4080S', 'RTX_5070_Ti', 'RTX_5080']}
for k in ('qmark','pipe'):
    for card in ['all']+sorted({r['gpu'] for r in rows if r['kit'].removesuffix('rdc')==k}):
        q=[r for r in rows if r['kit'].removesuffix('rdc')==k and r['rows']>32840 and (r['gpu']==card or card=='all')]
        if not q:continue
        ratios=[r['paired']for r in q]
        print(k,card,len(q),*(round(median(r[n]for r in q),3) for n in ('stock_us','candidate_us')),
              round(gm(ratios),5),round(median(ratios),5),
              sum(x>=1.05 for x in ratios),sum(x<1 for x in ratios),round(min(ratios),5),file=sys.stderr)
writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
writer.writeheader()
writer.writerows(rows)
