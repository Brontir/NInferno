from pathlib import Path
import csv,sys
from statistics import median,geometric_mean as gm
from collections import defaultdict
root=Path(__file__).parent
records=defaultdict(dict)
for r in csv.DictReader((root/'cells.csv').open()):
    if r['kit']!='qguard2':continue
    key=r['gpu'],*(int(r[z])for z in ('phase','t','copies'))
    records[key][r['arm']]=tuple(float(r[z])for z in ('old_us','new_us','paired_ratio'))
data=defaultdict(list)
for (d,r,t,c),s in sorted(records.items()):
    for z in 'PW':
        a,y,ab=s[z]
        best=min(a,*s['L'][:2],s['R'][1],s['U'][1])
        for tags in [str(r),'kv' if r in [2,3]else None]:
            if tags:data[d,tags,z].append((a,y,ab,best/y))
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('gpu role arm n A_us arm_us paired_gm best_gm best_min ge5'.split())
for (d,t,z),v in sorted(data.items()):
    a,y,ab,b=zip(*v)
    out.writerow([d,t,z,len(v),*(f'{x:.5f}'for x in(median(a),median(y),gm(ab),gm(b),min(b))),sum(x>=1.05 for x in b)])
