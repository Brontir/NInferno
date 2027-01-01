#!/usr/bin/env python3
from pathlib import Path
import csv,sys
from statistics import geometric_mean as gm,median
from collections import defaultdict
root=Path(__file__).parent
records=defaultdict(dict)
for r in csv.DictReader((root/'cells.csv').open()):
    key=tuple(r[i]for i in 'kit batch gpu norm ff layer count t'.split())
    records[key][r['arm']]=tuple(float(r[i])for i in 'old_us new_us paired'.split())
data=defaultdict(list)
for (k,b,d,n,f,l,c,t),obs in sorted(records.items()):
    for arm,(a,y,p) in obs.items():
        best=min([a]+list(obs.get('W',())[:2]))
        other=obs['G'][1]/y if 'G' in obs else 1.
        for batch,device in [(b,d),('all','pooled')]:
            data[k,batch,device,int(n),arm].append((a,y,p,best/y,a-y,other))
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit batch gpu norm arm cells old_us new_us paired best_gm min ge5 saved_us G_over_arm'.split())
for key,v in sorted(data.items()):
    a,y,p,s,t,o=zip(*v)
    out.writerow([*key,len(v),*(f'{x:.6f}'for x in(median(a),median(y),gm(p),gm(s),min(s))),sum(x>=1.05 for x in s),f'{median(t):.6f}',f'{gm(o):.6f}'])
