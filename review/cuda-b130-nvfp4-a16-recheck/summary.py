#!/usr/bin/env python3
import csv,sys,statistics as st
from collections import defaultdict
from pathlib import Path
p=Path(__file__).parent
groups=defaultdict(list)
short=defaultdict(list)
for r in csv.DictReader((p/'cells.csv').open()):
    x,y,v=map(float,(r['old_us'],r['new_us'],r['paired']))
    modes=['all','W'+r['wk'],('relocated'if r['move']=='1'else ['repeat','router','rotate'][int(r['spread'])])]
    if int(r['t'])<=8 and r['move']=='0'and r['spread']=='1':
        modes+=['short','shortW'+r['wk']]
        if r['kit']in('ned',)and r['arm']=='P':
            short[r['gpu'],r['seed'],r['t'],r['batch']].append((x,y,v))
    for mode in modes:
        for d in (r['gpu'],'pooled'):
            groups[r['kit'],d,mode,r['arm']].append((x,y,v,x-y))
            if r['kit']in('ned',)and r['arm']=='P':
                groups['confirmed',d,mode,r['arm']].append((x,y,v,x-y))
for (g,seed,t,batch),v in short.items():
    assert len(v)==2
    x=min(row[0]for row in v)
    y=min(row[1]for row in v)
    for d in (g,'pooled'):groups['confirmed',d,'cross-order','P'].append((x,y,x/y,x-y))
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit gpu mode arm count old_us new_us gm min ge5 saved_us'.split())
for key,rows in sorted(groups.items()):
    x,y,v,z=zip(*rows)
    out.writerow([*key,len(v),*(f'{n:.6f}'for n in(st.median(x),st.median(y),st.geometric_mean(v),min(v))),sum(k>=1.05 for k in v),f'{st.median(z):.6f}'])
