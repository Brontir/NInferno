#!/usr/bin/env python3
import csv,math,sys,statistics as st
from pathlib import Path
from collections import defaultdict
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit gpu mode arm count old_us new_us gm min ge5 saved_us'.split())
agg=defaultdict(list)
for r in csv.DictReader((Path(__file__).parent/'cells.csv').open()):
    t,d=map(int,(r['t'],r['d']))
    groups=['all', 'short'if t<=16 else 'long']
    if d in (2304,2688,2816):
        groups+=['live'if t<=16 else 'live-long']
        if t<=16:groups+=['D'+str(d)]
    else:groups+=['synthetic']
    for typ in groups:
        for gpu in [r['gpu'],'pooled']:
            agg[r['kit'],gpu,typ,r['arm']].append(tuple(float(r[s])for s in ('old_us','new_us','speedup')))
for k,v in sorted(agg.items()):
    x,y,z=zip(*v)
    out.writerow([*k,len(v),*[f'{q:.6f}'for q in (st.median(x),st.median(y),st.geometric_mean(z),min(z))],sum(t>=1.05 for t in z),f'{st.median(a-b for a,b in zip(x,y)):.6f}'])
