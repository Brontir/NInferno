#!/usr/bin/env python3
import csv,sys,statistics as st
from collections import defaultdict
from pathlib import Path
p=Path(__file__).parent
groups=defaultdict(list)
for r in csv.DictReader((p/'cells.csv').open()):
    x,y,v=map(float,(r['old_us'],r['new_us'],r['paired']))
    modes=['all',('sliding'if r['window']=='1024'else 'global')]
    if r['b']=='1' and r['fixed']=='0'and int(r['len'])>5000:
        modes+=['single','single_'+modes[1]]
    for mode in modes:
        for d in (r['gpu'],'pooled',('sm120'if 'RTX_5'in r['gpu']else 'sm86-89')):
            groups[(r['kit']if r['compile']=='prod' else 'nr'),d,mode,r['arm']].append((x,y,v,x-y))
            if r['arm']=='B'and r['compile']=='prod':groups['all',d,mode,r['arm']].append((x,y,v,x-y))
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit gpu mode arm count old_us new_us gm min ge5 saved_us'.split())
for key,rows in sorted(groups.items()):
    x,y,v,z=zip(*rows)
    out.writerow([*key,len(v),*(f'{n:.6f}'for n in(st.median(x),st.median(y),st.geometric_mean(v),min(v))),sum(k>=1.05 for k in v),f'{st.median(z):.6f}'])
