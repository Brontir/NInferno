"""Reproduce the compact table from cells.csv and facts.csv."""
from collections import defaultdict
import csv
from pathlib import Path
import math
import statistics
import sys
import re

here = Path(__file__).resolve().parent
sys.stdout.reconfigure(newline='')
cells={}
for row in csv.DictReader((here/'cells.csv').open(encoding='ascii')):
    k=(row['phase'],row['gpu'],row['case'],int(row['t']),row['arm'])
    if k in cells:
        raise ValueError(k)
    cells[k]=row
facts={row['gpu'].replace(' ','_'):row for row in csv.DictReader((here/'facts.csv').open(encoding='ascii'))}
def geomean(v):
    return statistics.geometric_mean(v)
def speed(c,t,arm,phase,g):
    return float(cells[phase,g,c,t,arm]['speedup'])
def groups(phase):
    return sorted(set(g for p,g,c,t,a in cells if phase==p))
def admitted(g):
    return facts[g]['nominal_admitted']=='1'
def name(g):
    return g.replace('_',' ')
def us(a):
    return f"{float(a['a_us']):.2f} → {float(a['b_us']):.2f}"
def summary(phase):
    confirm=phase=='confirm'
    print('## '+('Selector confirmation' if confirm else 'Alignment follow-up'))
    print()
    print('Times are median µs for one stock and one candidate launch at the synthetic spread. Other columns are geometric means of the paired speedups. The nominal column uses the full desktop reference configuration.')
    print()
    if confirm:
        print('| GPU | Nominal | T3 | T4 | T3–4 | Rotating | Warm | Relocated U | X / best A,R,U |')
    else:
        print('| GPU | Nominal | T3 | T4 | T3–4 | Rotating | Relocated | Shifted | Shifted synthetic |')
    print('|---|---|---|---|---:|---:|---:|---:|---:|')
    active=[]
    for g in groups(phase):
        keys={(c,t) for p,b,c,t,a in cells if p==phase and b==g and a=='X'}
        def sp(c,t,a='X'):
            return speed(c,t,a,phase,g)
        def band(cases,a='X'):
            return geomean([sp(c,t,a) for c,t in keys if c in cases])
        base=[name(g),'yes' if admitted(g) else 'no',*(us(cells[phase,g,'spread',t,'X']) for t in (3,4))]
        data=[geomean([sp('spread',t) for t in (3,4)]),band(('spread','uniform'))]
        rotating=[(c,t)for c,t in keys if c in ('spread','uniform')]
        if confirm:
            data.extend([band(('warm',)),band(('relocated',),'U'),
                         geomean([sp(c,t)/max(1.,sp(c,t,'R'),sp(c,t,'U')) for c,t in rotating])])
        else:
            data.extend([band(('relocated',)),band(('shifted',)),band(('shift256','shift768'))])
        print('| '+' | '.join(base+[f'{v:.3f}' for v in data])+' |')
        if admitted(g):
            active.extend([(sp(c,t,'U' if confirm and c=='relocated' else 'X'),g,c,t) for c,t in keys])
    worst=min(active)
    print()
    print('For nominally admitted boards, '+str(sum(v>=1.05 for v,*_ in active))+' of '+str(len(active))+' measured cells reached 1.05× and '+str(sum(v<1 for v,*_ in active))+' were below stock. The lowest ratio was '+f'{worst[0]:.3f}× on {name(worst[1])} at {worst[2]} T{worst[3]}.')
    print()
    if confirm:
        print('The strict control column divides the X speedup by the maximum of 1, R and U in the same rotating cell, then takes a geometric mean over spread and uniform rows. R and U are experimental variants. Only A was in production. The relocated column shows U, which retains word-aligned loads. The initial confirmation also measured X on aligned relocated banks and keeps those data in cells.csv.')
        print()
for phase in ('confirm','guarded'):
    if groups(phase):summary(phase)
print('## Coverage and variability')
print()
print('| Phase | GPUs | Cells | ABBA or BAAB pairs | Byte comparisons | Largest median A skew |')
print('|---|---:|---:|---:|---:|---:|')
for phase in ('probe','geometry','selectors','confirm','guarded'):
    obs=[r for k,r in cells.items() if k[0]==phase]
    if not obs: continue
    count=0
    for log in (here/'samples'/phase).glob('*/test.log'):
        count+=sum(int(x) for x in re.findall(r'cases=\d+ checks=(\d+) mismatches=0',log.read_text()))
    print(f"| {phase} | {len(groups(phase))} | {len(obs)} | {sum(int(r['samples']) for r in obs)} | {count} | {max(float(r['a_skew']) for r in obs):.3f} |")
print()
print('A skew compares the slower and faster A observations within each trial. The table gives the largest median over trials in one cell. This is a timing stability check. These logs do not measure clock frequencies during a kernel.')
