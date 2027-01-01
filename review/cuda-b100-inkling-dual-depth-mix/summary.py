#!/usr/bin/env python3
"""Pair-level A/B and per-shape estimates for the 24 repeated visits."""
from pathlib import Path
import math,csv,statistics
root=Path(__file__).parent
raw_rows=list(csv.DictReader((root/'cells.csv').open()))
def read(k,real):
    cells={}
    for r in raw_rows:
        if r['kit']!=k or real!=(int(r['hidden'])==2304):continue
        i=(r['gpu'],int(r['hidden']),int(r['layer']),int(r['t']))
        cells.setdefault(i,{})[r['arm']]=r
    out=[]
    for (gpu,h,l,t),arms in cells.items():
        p=arms['P']
        a=float(p['old_us'])
        b=float(p['new_us'])
        strong=min([a]+[float(r['new_us'])for k,r in arms.items()if k in 'TRF'])
        ratio=float(p['paired_ratio'])
        copies={6:2,7:10,10:10,11:2,13:8,16:8,17:2}[l]
        out.append(dict(gpu=gpu,h=h,t=t,l=l,a=a,b=b,s=strong,ratio=ratio,control=strong/b,
                        copies=copies,variants={k:float(r['paired_ratio'])for k,r in arms.items()}))
    return out
def gm(rows,key):
    return statistics.geometric_mean(r[key]for r in rows)
def grouped(rows):
    for gpu in sorted({p['gpu']for p in rows}):
        yield gpu,[p for p in rows if p['gpu']==gpu]
def estimates(rows):
    grid={}
    for p in rows:
        key=p['gpu'],p['h'],p['t']
        acc=grid.setdefault(key,dict(a=0,b=0,s=0,n=0))
        for x in ('a','b','s'):acc[x]+=p[x]*p['copies']
        acc['n']+=p['copies']
    for (gpu,h,t),r in sorted(grid.items()):
        assert r['n']==24
        yield dict(gpu=gpu,h=h,t=t,a=r['a'],b=r['b'],save=r['a']-r['b'],ratio=r['a']/r['b'],control=r['s']/r['b'])
if __name__=='__main__':
    for k in ('dual','dcheck','dfinal'):
        for real in (True,False):
            rows=read(k,real)
            if not rows:continue
            for gpu,m in grouped(rows):
                print(k,'real' if real else 'synthetic',gpu,len(m),'P/A %.3fx min %.3fx' %
                  (gm(m,'ratio'),min(x['ratio']for x in m)),'P/best %.3fx min %.3fx' %
                  (gm(m,'control'),min(x['control']for x in m)),
                  'all arms '+', '.join('%s %.3fx'%(c,statistics.geometric_mean(p['variants'][c]for p in m))for c in sorted(m[0]['variants'])))
                for x in estimates(m):
                    if x['h']==2304 and x['t']in(1,3,4,8,16,32):
                        print('  T%(t)2d 24-pair estimate %(a).2f -> %(b).2f us (%(ratio).3fx, %(control).3fx vs best)' %x)
