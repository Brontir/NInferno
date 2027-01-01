#!/usr/bin/env python3
import csv,math,sys,statistics as st
from pathlib import Path
from collections import defaultdict
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit gpu mode arm count old_us new_us gm min ge5 saved_us'.split())
agg=defaultdict(list)
grid=defaultdict(dict)
orders=defaultdict(dict)
for r in csv.DictReader((Path(__file__).parent/'cells.csv').open()):
    if r['kit']!='dn1'and int(r['kind'])<100:
        grid[r['kit'],r['set'],r['gpu'],r['t'],r['kind'],r['wk']][r['arm']]=float(r['speedup'])
    t,w,kind=map(int,(r['t'],r['wk'],r['kind']))
    if r['kit']!='dn1'and kind<100 and r['arm']=='B':
        orders[r['kit'],r['set'],r['gpu'],t,kind][w]=(float(r['old_us']),float(r['new_us']))
    groups=['chain']if kind==124 else ['direct','wk'+str(w),'hot'if kind==1 else'rotate','T34'if t in (3,4) else'otherT']
    for typ in groups:
        for gpu in [r['gpu'],'pooled']:
            agg[r['kit'],gpu,typ,r['arm']].append(tuple(float(r[s])for s in ('old_us','new_us','speedup')))
for (kit,_,gpu,t,kind,w),ratios in grid.items():
    for text,ref in [('best_AH',max(1,ratios['H'])),('best_AHC',max(1,ratios['H'],ratios['C'])),('pilot_F',ratios['F']),('best_AHCF',max(1,ratios['H'],ratios['C'],ratios['F']))]:
        for who in [gpu,'pooled']:
            agg[kit,who,text,'B'].append((float('nan'),float('nan'),ratios['B']/ref))
for (kit,_,gpu,t,kind),pairs in orders.items():
    assert set(pairs)=={8,16}
    x=min(a for a,b in pairs.values())
    for y in [min(b for a,b in pairs.values())]:
        for who in [gpu,'pooled']:
            agg[kit,who,'best_both','B'].append((x,y,x/y))
    for w,(a,b) in pairs.items():
        for who in [gpu,'pooled']:
            agg[kit,who,'best_old','B'].append((x,b,x/b))
for k,v in sorted(agg.items()):
    x,y,z=zip(*v)
    out.writerow([*k,len(v),*[(f'{q:.6f}'if math.isfinite(q)else'')for q in (st.median(x),st.median(y),st.geometric_mean(z),min(z))],sum(t>=1.05 for t in z),f'{st.median(a-b for a,b in zip(x,y)):.6f}'if math.isfinite(x[0])else''])
