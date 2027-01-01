#!/usr/bin/env python3
"""Geometric means across complete timing cells, reported by case and arm."""
from pathlib import Path
import math,csv,statistics
root=Path(__file__).parent
rows=list(csv.DictReader((root/'cells.csv').open()))
def group(m):
    return [statistics.geometric_mean(float(r[k])for r in m)for k in ('old_us','new_us','paired_ratio')]
def report():
    for kit in sorted({r['kit']for r in rows}):
        for gpu in sorted({r['gpu']for r in rows if r['kit']==kit}):
            pts=[r for r in rows if r['kit']==kit and r['gpu']==gpu]
            for k,arm in sorted({(r['kind'],r['arm'])for r in pts}):
                g=[r for r in pts if r['kind']==k and r['arm']==arm]
                a,b,p=group(g)
                t=[float(r['paired_ratio'])for r in g if int(r['t'])in (3,4)]
                small=f' T3-4 {statistics.geometric_mean(t):.3f}x' if t else ''
                worst=min(float(r['paired_ratio'])for r in g)
                print(f'{kit} {gpu} K{k} {arm}    {a:.3f} -> {b:.3f} us    {p:.3f}x    min {worst:.3f}x'+small)
if __name__=='__main__':report()
