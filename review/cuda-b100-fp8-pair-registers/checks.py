from collections import defaultdict
import csv, sys, statistics as stats
from pathlib import Path
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['gpu','stage','scope','k','arm','cells','base_us','new_us','geomean','min','max','at_least_5pct','losses'])
cells=defaultdict(list)
for r in csv.DictReader(open(Path(__file__).with_name('cells.csv'))):
    for k in (r['k'],'all'):
        cells[r['gpu'],r['stage'],r['scope'],k,r['arm']].append(r)
for key,rows in sorted(cells.items()):
    x=[float(r['speedup']) for r in rows]
    gm=lambda field: stats.geometric_mean(float(r[field]) for r in rows)
    w.writerow([*key,len(rows), *[f'{a:.6f}' for a in (gm('base_us'),gm('new_us'),stats.geometric_mean(x),min(x),max(x))],sum(a>=1.05 for a in x),sum(a<1 for a in x)])
