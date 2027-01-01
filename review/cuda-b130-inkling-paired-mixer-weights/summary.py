#!/usr/bin/env python3
import csv,math,sys,statistics as st
from pathlib import Path
from collections import defaultdict
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit gpu mode arm count old_us new_us gm min ge5 saved_us'.split())
agg=defaultdict(list)
for r in csv.DictReader((Path(__file__).parent/'cells.csv').open()):
    t,h,prod,l=map(int,(r['t'],r['h'],r['producer'],r['layer']))
    part='chain' if prod else 'output'
    width='eligible'if h==2304 else 'boundary'
    groups=[width+'_'+part]
    if h==2304:groups+=[('new'if l in (10,16)else'repeat')+'_'+part,('T34'if t in (3,4)else'other')+'_'+part]
    for typ in groups:
        for gpu in [r['gpu'],'pooled']:
            agg[r['kit'],gpu,typ,r['arm']].append(tuple(float(r[s])for s in ('old_us','new_us','speedup')))
for k,v in sorted(agg.items()):
    x,y,z=zip(*v)
    out.writerow([*k,len(v),*[f'{q:.6f}'for q in (st.median(x),st.median(y),st.geometric_mean(z),min(z))],sum(t>=1.05 for t in z),f'{st.median(a-b for a,b in zip(x,y)):.6f}'])
