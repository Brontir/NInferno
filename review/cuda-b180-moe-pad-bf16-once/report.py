#!/usr/bin/env python3
"""Regenerate the per-cell and per-GPU summaries from the raw graph timing rows."""
import csv
import statistics as ss
from pathlib import Path
from collections import defaultdict

def summarize(p):
    rows = list(csv.DictReader(p.open()))
    assert rows
    key_fields = ('order', 'k', 'tokens', 'alias') if 'order' in rows[0] else ('format', 'k', 'rows')
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = tuple(row[k] for k in key_fields)
        a = (float(row['a1_us']) + float(row['a2_us'])) / 2
        b = (float(row['b1_us']) + float(row['b2_us'])) / 2
        assert min(a,b)>0
        groups[key][row['arm']].append((a,b))
    for key,arms in sorted(groups.items()):
        avg = {arm:ss.median(b for a,b in samples) for arm,samples in arms.items()}
        old = ss.median(a for samples in arms.values() for a,b in samples)
        fastest = min([old,avg['R']] + ([avg['W']] if 'W' in avg else []) + ([avg['S']] if 'S' in avg else []))
        for arm,samples in sorted(arms.items()):
            if arm in ('R','W','S'):
                continue
            ratio = ss.median(a/b for a,b in samples)
            yield dict(gpu=p.stem,work=key[0],k=key[1],rows=key[2],
                       alias=key[3] if len(key)>3 else '0',seed=rows[0]['seed'],arm=arm,
                       samples=len(samples),stock_us=old,best_us=fastest,new_us=avg[arm],
                       paired=ratio,strict=min(ratio,fastest/avg[arm]))

def group(rows):
    assert rows
    gm = ss.geometric_mean
    metric = [r['strict'] for r in rows]
    return (len(rows),gm(r['stock_us'] for r in rows),gm(r['best_us'] for r in rows),
            gm(r['new_us'] for r in rows),gm(r['paired'] for r in rows),gm(metric),
            sum(q>=1.05 for q in metric),sum(q<1 for q in metric),min(metric))

def emit(folder):
    cells = [r for p in sorted(folder.glob('raw/*.csv')) for r in summarize(p)]
    with (folder/'cells.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cells[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(cells)
    batches=defaultdict(list)
    for r in cells:
        batches[r['gpu'],r['work'] if r['work'] in ('A4','MX','XW','TP128','TP256','INT','CTA','DSM','skew','uniform','flat','pad','stride') else (r['work'] if r['work'].startswith(('pad','offset','plan','use')) or len(r['work'])>=2 else 'FP16'),r['arm']].append(r)
    for key,batch in sorted(batches.items()):
        print(folder.name,*key,*[round(x,4) for x in group(batch)])
    return cells

if __name__=='__main__':
    data=Path(__file__).resolve().parent
    for folder in sorted(data.iterdir()):
        if (folder/'raw').is_dir():
            emit(folder)

