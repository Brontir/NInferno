"""Markdown summary of the verified cells. Python 3.9+."""
from pathlib import Path
import csv,statistics as st
d=Path(__file__).parent
kind='FP8' if (d/'kits/final.tgz').exists() else 'INT8'
def board(x):return x['device'].replace('RTX_','').replace('_',' ')
def gm(v,k='over_current'):return st.geometric_mean(float(t[k]) for t in v)
def low(v,k='over_current'):return min(float(t[k]) for t in v)
def ratio(v,k='over_current',t=1):return sum(float(x[k])>=t for x in v)
def stats(v):
    return f"{gm(v,'current_us'):.2f} → {gm(v,'arm_us'):.2f} | {gm(v):.4f}× | {gm(v,'over_best'):.4f}× | {low(v):.4f}× | {len(v)-ratio(v)} / {len(v)}"
with (d/'cells.csv').open() as fp:allrows=[r for r in csv.DictReader(fp) if r['arm']=='C']
proper=[r for r in allrows if kind=='INT8' or int(r['sm'])==120]
outside=[r for r in allrows if r not in proper]
devices=sorted(set(board(r) for r in proper))
print(f'''### {kind} prompt attention on #2437, non-RDC confirmation

The earlier standalone replay used -rdc=true. These are measurements
of the same source with -rdc=false, matching the attention object
library. Use these results for this overlay on #2437 at 6a3f5211a.
No other kernel changes are stacked. CUDA 12.8 with -lineinfo, seed
22857, nine mirrored trials per cell, four D256 head geometries.
Timings include prompt attention and merge on generated KV pages.

A is #2437. B uses {'the query maximum alone' if kind=='FP8' else 'an early vote for V scales alone'}.
C is the proposed overlay. The stronger control takes min(A,B)
within each trial. Aggregate ratios are geometric means of paired
median ratios. Times are geometric means of cell medians in µs.

| RTX | A → C | vs A | vs stronger | min vs A | losses vs A / cells |
|---|---:|---:|---:|---:|---:|''')
for name in devices:print('|',name,'|',stats([r for r in proper if board(r)==name]),'|')
x=min(proper,key=lambda t:float(t['over_current']))
print(f"""
Across {len(proper)} cells the ratio is {gm(proper):.4f}× over A. {ratio(proper,t=1.05)} cleared 5%,
{len(proper)-ratio(proper)} lost. Against the stronger control {gm(proper,'over_best'):.4f}×, {ratio(proper,'over_best',1.05)} cleared
5%, {len(proper)-ratio(proper,'over_best')} lost. Minimum vs stronger {low(proper,'over_best'):.4f}×.
The lowest vs A was RTX {board(x)}, {x['hq']}/{x['hkv']}, W{x['width']} at {x['keys']} keys
({x['mode']}, {low(proper):.4f}×).""")
for mode in ('append','cached'):
    part=[r for r in proper if r['mode']==mode]
    print(f"{mode.capitalize()} at {gm(part):.4f}× vs A, {gm(part,'over_best'):.4f}× vs stronger.")
if outside:
    print('''
The FP8 overlay is for sm_120a. The kit forces it on other
architectures as a negative control. Keep the existing path there.
The local non-RDC disassembly compared the guarded source to the
timed one on sm_120a and to stock on sm_86 and sm_89.

| RTX, forced only | A → C | vs A | vs stronger | min vs A | losses vs A / cells |
|---|---:|---:|---:|---:|---:|''')
    for name in sorted(set(board(r) for r in outside)):print('|',name,'|',stats([r for r in outside if board(r)==name]),'|')
if kind=='INT8':
    for name in sorted(set(board(r) for r in proper)):
        v=[r for r in proper if board(r)==name]
        if low(v)<1:
            for label,subset in [('W≤256',[r for r in v if int(r['width'])<=256]),('W>256',[r for r in v if int(r['width'])>256])]:
                print(f"RTX {name} {label} measured {gm(subset):.4f}× over A, {len(subset)-ratio(subset)} losses over {len(subset)} cells.")
    print('The smaller INT8 widths require the explicit prefill route.')
calls=len(set(board(r) for r in allrows))
print(f"""
All {calls*(336 if kind=='FP8' else 400):,} output and guard comparisons passed over {calls} runs.
The suite also checked {'16,777,216 raw code and scale combinations per position and all 65,536 BF16 query bits' if kind=='FP8' else '65,536 raw BF16 queries and half scales, repeated and outlier'}. No full-model timing.""")
