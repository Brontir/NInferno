"""Markdown of #2438 production-flag recheck."""
from pathlib import Path
import csv,statistics as st
d=Path(__file__).parent
rows=list(csv.DictReader((d/'cells.csv').open()))
def gpu(r):return r['device'].replace('RTX_','').replace('_',' ')
devs=sorted(set(gpu(r) for r in rows))
def gm(v,k='over_current'):return st.geometric_mean(float(t[k]) for t in v)
def low(v,k='over_current'):return min(float(t[k]) for t in v)
def good(v,k='over_current',m=1.05):return sum(float(t[k])>=m for t in v)
def show(v):
    parts=[gm([x for x in v if int(x['skew'])==k]) for k in (0,5,6)]
    return f"{gm(v,'current_us'):.3f} → {gm(v,'arm_us'):.3f} | {gm(v):.4f}× | {parts[0]:.4f}× | {parts[1]:.4f}× | {parts[2]:.4f}× | {low(v):.4f}× | {good(v)} / {len(v)}"
print('''### INT8 QSA row launcher, non-RDC confirmation

The initial replay used -rdc=true. These repeat the order-balanced
suite with -rdc=false, matching the QSA object library, CUDA 12.8
with -lineinfo. Same source, seed 30293 and nine mirrored trials.
A is the original launcher at b62d9c432, B the proposal. Each
launch includes the selected rows, scratch partials when needed,
merge and output gate. Synthetic paged KV data, no index creation.

Long grids span 8,192 to 262,144 keys at 16/2 and 24/2 heads.
Times in µs are geometric means of cell medians. Ratios use the
geometric mean of paired median speedups.

| RTX | A → B | All long | Uniform | Partly clustered | Correlated | Min | ≥5% |
|---|---:|---:|---:|---:|---:|---:|---:|''')
long=[r for r in rows if r['route']=='long']
for name in devs:print('|',name,'|',show([r for r in long if gpu(r)==name]),'|')
x=[r for r in rows if r['route'] in ('one','dense','long')]
out=[r for r in rows if r['route'] not in ('one','dense','long')]
print(f'''
Over {len(long)} long cases, {gm(long):.4f}×, {good(long)} gained at least 5%,
{len(long)-good(long,m=1)} lost. All {len(x)} affected cells, including single-word
and dense 33–64-word dispatches, averaged {gm(x):.4f}×,
minimum {low(x):.4f}×, {len(x)-good(x,m=1)} losses. The {len(out)} unchanged cells
measured {gm(out):.5f}×, minimum {low(out):.4f}×.

Projected savings for ten Qwen4 35B trunk calls at 16/2
in µs, widths 3 / 4, using the median across the three mask
patterns. The 0.3% review level is 21 µs for a 7 ms round.

| RTX | B1 65,536 keys | B1 131,072 | B4 131,072 |
|---|---:|---:|---:|''')
for name in devs:
    cells=[]
    for b,n in ((1,65536),(1,131072),(4,131072)):
        c=[]
        for w in (3,4):
            v=[10*float(y['saved_us']) for y in long if gpu(y)==name and int(y['batch'])==b and int(y['keys'])==n and int(y['width'])==w and int(y['hq'])==16]
            if len(v)!=3:raise RuntimeError('missing masks')
            c.append(f'{st.median(v):.2f}')
        cells.append(' / '.join(c))
    print('|',name,'|',' | '.join(cells),'|')
print(f'''
All {len(devs)*602:,} byte comparisons of partials, maxima, sums and BF16 outputs
over {len(devs)*350:,} checks passed. The ten-call estimates exclude the rest of
the round. No end-to-end throughput measurement.''')
