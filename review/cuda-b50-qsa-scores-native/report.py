"""Markdown of #2422's production-flag recheck from the verified CSVs."""
from pathlib import Path
import csv,statistics as st
d=Path(__file__).parent
rows=[x for x in csv.DictReader((d/'cells.csv').open()) if x['arm']=='F']
def gpu(r):return r['gpu'].replace('RTX_','').replace('_',' ')
devs=sorted(set(gpu(r) for r in rows))
def gm(v,k='dispatch_x'):return st.geometric_mean(float(t[k]) for t in v)
def low(v,k='dispatch_x'):return min(float(t[k]) for t in v)
def good(v,k='dispatch_x',m=1.05):return sum(float(t[k])>=m for t in v)
def show(v):
    return f"{gm(v,'dispatch_us'):.3f} → {gm(v,'arm_us'):.3f} | {gm(v):.4f}× | {gm(v,'ABC_x'):.4f}× | {gm(v,'extended_x'):.4f}× | {good(v)} / {len(v)}"
print('''### QSA score kernels, non-RDC confirmation

The first standalone builds used -rdc=true. These repeat the
same score kits with -rdc=false, matching the QSA object library.
CUDA 12.8 with -lineinfo, generated BF16 pages and FP32 queries,
sm_120a. Times cover score launches only. The strict replay uses
11 mirrored trials and the verification-width replay uses 21.

Each shape compares F against the original dispatch at 3489c3c43,
then the fastest old tile (A/B/C) and the fastest of five forced
tiles (including the experimental D and E) within a trial.
Some forced controls differ in last-place FP32 rounding. The
dispatched original is the byte reference. Aggregate ratios are
geometric means of paired medians. Time columns are geometric
means of cell medians in µs.

| RTX | Rows | Old → F | vs dispatch | vs best 3 | vs best 5 | ≥5% vs dispatch |
|---|---|---:|---:|---:|---:|---:|''')
for dev in devs:
    for label in ('1-2','3-8','valid'):
        v=[x for x in rows if gpu(x)==dev and (x['phase']=='valid' if label=='valid' else x['phase']=='strict' and x['group']==label)]
        print('|',dev,'|',label if label!='valid' else '3/4 valid','|',show(v),'|')
x=[r for r in rows if r['phase']=='strict' and r['group'] in ('1-2','3-8')]
wide=[r for r in rows if r['phase']=='strict' and r['group']=='wide']
warm=[r for r in rows if r['phase']=='strict' and r['group']=='warm']
v=[r for r in rows if r['phase']=='valid']
m=min(x,key=lambda t:float(t['extended_x']))
print(f'''
On {len(x)} rotating short cases, {gm(x):.4f}× vs dispatch (minimum
{low(x):.4f}×, {len(x)-good(x,m=1)} losses) and {gm(x,'extended_x'):.4f}× vs best five
({len(x)-good(x,'extended_x',1)} losses, minimum {low(x,'extended_x'):.4f}× on RTX {gpu(m)} W{m['w']} B{m['b']}
at {m['keys']} keys). Separate warm controls gave {gm(warm):.4f}× vs dispatch.
The {len(wide)} unchanged wide cells measured {gm(wide):.4f}×, minimum {low(wide):.4f}×.
With non-null valid-column counts and ten distinct score nodes,
{len(v)} verification-width cases gave {gm(v):.4f}× vs dispatch
and {gm(v,'extended_x'):.4f}× vs best five, minimum {low(v,'extended_x'):.4f}×.

The ten Qwen4 35B trunk launches below are projected savings
over dispatch in µs for widths 3 / 4. A 7 ms reference round
has a 21 µs review threshold. This excludes every other stage.

| RTX | B1 65,536 keys | B1 131,072 | B1 262,144 | B4 131,072 |
|---|---:|---:|---:|---:|''')
cost=[r for r in csv.DictReader((d/'price.csv').open()) if r['phase']=='valid']
for dev in devs:
    cells=[]
    for b,n in ((1,65536),(1,131072),(1,262144),(4,131072)):
        v=[float(y['save10_dispatch_us']) for y in cost if gpu(y)==dev and int(y['b'])==b and int(y['keys'])==n]
        if len(v)!=2:raise RuntimeError('missing price')
        cells.append(f'{v[0]:.2f} / {v[1]:.2f}')
    print('|',dev,'|',' | '.join(cells),'|')
print(f'''
The verification-width replay crossed 21 µs in {sum(float(r['save10_dispatch_us'])>21 for r in cost)}/{len(cost)} cells vs
dispatch and {sum(float(r['save10_best5_us'])>21 for r in cost)}/{len(cost)} vs the five controls. No serving claim.

Per board, all 60,446,939 strict and 8,188,995 verification-width
visible scores matched stock, including the full workspace checks.
All 660 API selection bitmaps matched. Local -rdc=false, CUDA
13.4.59 disassembly matched all five timed score kernels after
applying the sm_120 restriction. All three original score kernels
remain identical on each of sm_86 and sm_89.''')
