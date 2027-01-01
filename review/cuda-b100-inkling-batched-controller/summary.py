#!/usr/bin/env python3
"""Geometric means of balanced per-shape ratios. Absolute times use separate medians."""
from pathlib import Path
import math,csv,statistics
root=Path(__file__).parent
rows=list(csv.DictReader((root/'cells.csv').open()))
for kit in ['ctrl1sync','ctrl2sync','ctrl3']:
    for gpu in sorted({r['gpu']for r in rows if r['kit']==kit}):
        pts=[r for r in rows if r['kit']==kit and r['gpu']==gpu]
        arms=sorted({r['arm']for r in pts})
        for phase in sorted({r['phase']for r in pts}):
            for wk in ['8','16']:
                stats={}
                for arm in arms:
                    group=[r for r in pts if r['phase']==phase and r['wk']==wk and r['arm']==arm]
                    if not group:continue
                    ratios=[float(r['paired_ratio'])for r in group]
                    label=f'{kit} {gpu} P{phase} WK{wk:>2s} {arm}'
                    g=statistics.geometric_mean
                    old,new=(g(float(r[k])for r in group)for k in ('old_us','new_us'))
                    print(f'{label}   {old:.3f} -> {new:.3f} us    {g(ratios):.3f}x    min {min(ratios):.3f}x')
                    stats[arm]={(r['copies'],r['t']):float(r['paired_ratio'])for r in group}
                if len(stats)>1:
                    candidate='G' if kit=='ctrl1sync' else 'D'
                    vs_best=[r/max([1]+[stats[a][i]for a in stats if a!=candidate])for i,r in stats[candidate].items()]
                    print(f'  normalized vs strongest control by cell {g(vs_best):.3f}x, minimum {min(vs_best):.3f}x')
