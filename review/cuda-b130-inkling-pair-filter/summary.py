#!/usr/bin/env python3
import csv,math,sys,statistics as st
from pathlib import Path
from collections import defaultdict
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit gpu mode arm count old_us new_us gm min ge5 saved_us'.split())
agg=defaultdict(list)
for r in csv.DictReader((Path(__file__).parent/'cells.csv').open()):
    t,b,m=map(int,(r['t'],r['batch'],r['mode']))
    groups=['all', {0:'full',1:'limited',4:'wrap'}[m]]
    if m==0 and b==1:groups+=['single',f'T{t}']
    for typ in groups:
        for gpu in [r['gpu'],'pooled']:
            agg[r['kit'],gpu,typ,r['arm']].append(tuple(float(r[s])for s in ('old_us','new_us','speedup')))
for k,v in sorted(agg.items()):
    x,y,z=zip(*v)
    out.writerow([*k,len(v),*[f'{q:.6f}'for q in (st.median(x),st.median(y),st.geometric_mean(z),min(z))],sum(t>=1.05 for t in z),f'{st.median(a-b for a,b in zip(x,y)):.6f}'])
