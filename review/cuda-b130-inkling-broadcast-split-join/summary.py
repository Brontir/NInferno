#!/usr/bin/env python3
import csv,math,sys,statistics as st
from pathlib import Path
from collections import defaultdict
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit gpu mode arm count old_us new_us gm min ge5 saved_us'.split())
agg=defaultdict(list)
for r in csv.DictReader((Path(__file__).parent/'cells.csv').open()):
    t,s,f,ph,b=map(int,(r['t'],r['splits'],r['fixed'],r['phase'],r['b']))
    groups=[['join','chain','ungated'][ph]]
    if ph==0:
        groups+=['S2-5'if s<=5 else'S6-10' if s<=10 else'S11-16']
        groups+=['natural'if not f else 'forced']
        if not f and t in (3,4):groups+=['T34']
    if ph==1:
        groups+=['sliding'if int(r['window'])else 'global']
        if not f and t in (3,4):groups+=['chainT34']
    for typ in groups:
        for gpu in [r['gpu'],'pooled']:
            agg[r['kit'],gpu,typ,r['arm']].append(tuple(float(r[s])for s in ('old_us','new_us','speedup')))
for k,v in sorted(agg.items()):
    x,y,z=zip(*v)
    out.writerow([*k,len(v),*[f'{q:.6f}'for q in (st.median(x),st.median(y),st.geometric_mean(z),min(z))],sum(t>=1.05 for t in z),f'{st.median(a-b for a,b in zip(x,y)):.6f}'])
