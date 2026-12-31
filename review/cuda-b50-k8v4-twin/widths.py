"""Primary measurement by continuation width. Equal weight to cells, separate misses."""
from pathlib import Path
from statistics import geometric_mean as gm
from collections import defaultdict
from verify import records
groups=defaultdict(list)
for phase,path,rows in records(Path(__file__).parent/'samples'):
    if phase not in ('twin0','joint0'):continue
    for r in rows:
        if r['arm']=='C':
            groups[phase,r['width'],'history' if r['prior'] else 'cold'].append(r)
for key,rows in sorted(groups.items()):
    x=[r for r in rows if r['route']=='workers']
    all_speed=gm(r['over_current'] for r in rows)
    msg=f'{len(x):2}/{len(rows):2} admitted, full-distribution {all_speed:.4f}x'
    if x:msg+=f", admitted {gm(r['over_current'] for r in x):.4f}x vs current, min {min(r['over_current'] for r in x):.4f}x"
    print(*key,msg)
