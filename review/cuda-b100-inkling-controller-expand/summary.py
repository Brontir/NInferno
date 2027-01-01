#!/usr/bin/env python3
from pathlib import Path
import csv,sys
from statistics import median,geometric_mean as gm
from collections import defaultdict
root=Path(__file__).parent
records=defaultdict(dict)
for r in csv.DictReader((root/'cells.csv').open()):
    key=r['kit'],r['gpu'],*(int(r[z])for z in ('phase','hidden','t','wk','copies'))
    records[key][r['arm']]=tuple(float(r[z])for z in ('old_us','new_us','paired_ratio'))
data=defaultdict(list)
for (k,d,p,h,t,w,c),s in sorted(records.items()):
    a,y,ab=s['Y']
    best=min([q[0]for q in s.values()]+[q[1] for z,q in s.items() if z in 'BCD'])
    tag='edge' if h!=2304 else 'chain' if p else 'hot' if c==1 else 'rot'
    for name in {d,'pooled'}:
        for wk in {0,w}:
            data[(k,name,tag,wk)].append((a,y,ab,best/y,s['S'][1]/y,a-y))
print('kit    gpu          tag    wk   n     A_us    Y_us  A:Y   best:Y  min   S:Y   >1.05  saved_us')
for (k,name,tag,wk),vals in sorted(data.items()):
    if wk and (name!='pooled' or tag=='edge') and '--all' not in sys.argv:continue
    a,y,ab,b,s,t=zip(*vals)
    print(f'{k:<6} {name:13} {tag:6} {wk:2} {len(a):3} {median(a):8.3f} {median(y):7.3f} {gm(ab):5.3f} {gm(b):6.3f} {min(b):6.3f} {gm(s):5.3f} {sum(q>1.05 for q in b):4} {median(t):8.3f}')
