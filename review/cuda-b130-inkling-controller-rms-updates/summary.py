#!/usr/bin/env python3
import csv,math,sys,statistics as st
from pathlib import Path
from collections import defaultdict
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit gpu mode arm count old_us new_us gm min ge5 saved_us'.split())
agg=defaultdict(list)
grid=defaultdict(dict)
for r in csv.DictReader((Path(__file__).parent/'cells.csv').open()):
    t,active,kind=map(int,(r['t'],r['active'],r['kind']))
    if r['kit']=='cn1':
        groups=['screen','short'if t<=8 else'long']
    elif active:
        groups=['direct','common'if kind==1 else'separate','T34'if t in (3,4) else'otherT']
        grid[r['set'],r['gpu'],r['t'],kind][r['arm']]=float(r['speedup'])
    else:groups=['fallback']
    for typ in groups:
        for gpu in [r['gpu'],'pooled']:
            agg[r['kit'],gpu,typ,r['arm']].append(tuple(float(r[s])for s in ('old_us','new_us','speedup')))
for (_,gpu,t,kind),ratios in grid.items():
    for text,ref in [('best_ABF',max(1,ratios['B'],ratios['F'])),('best_ABFEW',max(1,ratios['B'],ratios['F'],ratios['E'],ratios['W']))]:
        for who in [gpu,'pooled']:
            agg['cn2',who,text,'X'].append((float('nan'),float('nan'),ratios['X']/ref))
for k,v in sorted(agg.items()):
    x,y,z=zip(*v)
    out.writerow([*k,len(v),*[(f'{q:.6f}'if math.isfinite(q)else'')for q in (st.median(x),st.median(y),st.geometric_mean(z),min(z))],sum(t>=1.05 for t in z),f'{st.median(a-b for a,b in zip(x,y)):.6f}'if math.isfinite(x[0])else''])
