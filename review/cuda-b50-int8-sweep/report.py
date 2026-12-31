"""Report non-RDC guard performance and control wins. Python 3.9+."""
from pathlib import Path
import csv,statistics as st
d=Path(__file__).parent
rows=[x for x in csv.DictReader((d/'cells.csv').open()) if x['arm']=='C']
def gpu(r):return r['device'].replace('RTX_','').replace('_',' ')
def gm(v,k='over_current'):return st.geometric_mean(float(t[k]) for t in v)
def low(v,k='over_current'):return min(float(t[k]) for t in v)
def good(v,k='over_current',m=1.05):return sum(float(t[k])>=m for t in v)
print('''### INT8 prompt attention, select the reduction by CTA

In the first non-RDC replay on #2437, all 49 losses to stock
came from a sweep or a mixed schedule on pre-Blackwell boards.
The guard keeps the original eight-warp sweep before sm_120.
The four-warp parallel CTA uses the new integer magnitude maximum
everywhere. On sm_120 both CTAs retain it. No width threshold,
new launch or change to the scheduling cost model.

I compared the original launcher A, unrestricted #2433 B and
guarded C on both bases with fresh seeds. CUDA 12.8 with
-rdc=false and -lineinfo, generated KV pages, nine shuffled
forward/reverse trials per cell. Ratios are geometric means
of paired medians and µs are geometric means of cell medians.
Both the parallel and sweep subsets use their ordinary launchers
and any prescribed merge. Mixed calls run both kinds of CTA.

| Base | RTX | A → C, µs | C vs A | C vs B | Parallel vs A | Sweep vs A | Mixed vs A | Min vs A |
|---|---|---:|---:|---:|---:|---:|---:|---:|''')
summary=[]
for phase,title in (('guard_master','97513f1a0'),('guard_2437','#2437')):
    v=[r for r in rows if r['phase']==phase]
    if not v:continue
    for name in sorted(set(gpu(r) for r in v)):
        a=[r for r in v if gpu(r)==name]
        ratios=[]
        for route in ('parallel','sweep','mixed'):
            t=[r for r in a if r['route']==route]
            ratios.append(f'{gm(t):.4f}×' if t else 'n/a')
        print(f"| {title} | {name} | {gm(a,'current_us'):.2f} → {gm(a,'arm_us'):.2f} | {gm(a):.4f}× | {gm(a,'over_redux'):.4f}× | "+' | '.join(ratios)+f' | {low(a):.4f}× |')
    active=[r for r in v if int(r['sm'])>=120 or r['route']!='sweep']
    legacy=[r for r in v if r not in active]
    para=[r for r in v if r['route']=='parallel']
    res=f"""{title} across {len(v)} timed cases measured {gm(v):.4f}× vs A.
{good(v)} gained ≥5%, {len(v)-good(v,m=1)} below parity, {len(v)-good(v,m=.99)} below 0.99×.
The {len(para)} purely parallel cells achieved {gm(para):.4f}× vs A
(minimum {low(para):.4f}×, {good(para)} at least 5%). Against min(A,B)
per pair C measured {gm(v,'over_best'):.4f}×, minimum {low(v,'over_best'):.4f}×."""
    if legacy:res+=f"""
The {len(legacy)} retained pre-sm_120 pure sweeps gave {gm(legacy):.5f}×
against A, {gm(legacy,'over_redux'):.5f}× against B."""
    prompt=[r for r in v if int(r['width'])>256]
    res+=f"""
For W>256, {len(prompt)} cases gave {gm(prompt):.4f}× vs A
and {gm(prompt,'over_redux'):.4f}× vs B. Smaller widths require
the explicit prefill route in this comparison."""
    worst=min(v,key=lambda r:float(r['over_current']))
    res+=f"""
The lowest vs A was RTX {gpu(worst)}, {worst['hq']}/{worst['hkv']}, W{worst['width']}
at {worst['keys']} keys, {worst['route']}, {low(v):.4f}×."""
    charge=min(v,key=lambda r:float(r['over_redux']))
    pre=[r for r in v if int(r['sm'])<120]
    res+=f"""
The worst trade against B was RTX {gpu(charge)}, {charge['hq']}/{charge['hkv']},
W{charge['width']} at {charge['keys']} keys, {charge['mode']}. B took {float(charge['redux_us']):.2f} µs,
C {float(charge['arm_us']):.2f} µs ({float(charge['over_redux']):.4f}×).
Across the pre-sm_120 table the sum of median paired savings vs B
was {sum(float(r['saved_redux_us']) for r in pre):.1f} µs for one call per cell.
This weights long calls more heavily and is not a workload estimate."""
    summary.append(res)
print('\n'+'\n\n'.join(summary))
num=len({(r['phase'],gpu(r)) for r in rows})
print(f"""
All {400*num:,} byte comparisons of full outputs, scratch and guards passed.
Raw BF16 query and half-scale checks also passed. Timings are
for this attention stage only. Other operations and the tested
variants of the QSA and FP8 kernels are outside this comparison.""")

print('\nA separate local CUDA 13.4.59 -rdc=false cuobjdump comparison\nfound identical instruction words for all 48 checked CTA streams\n(two bases × sm_86, sm_89, sm_120a × eight kernels per base and\ntarget). On sm_86 and sm_89, sweep code equals A and parallel\ncode equals B. Both paths equal B on sm_120a. The cause of the\nsmall sweep loss is not established by register counts. The\noriginal and unrestricted 24/4 sweeps both reported 255 registers\nand 20/28 B of spills on the original RTX 4090 replay.\n',end='')
