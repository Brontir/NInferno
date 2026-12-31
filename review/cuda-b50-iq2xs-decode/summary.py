"""Read the verified cells and emit the review summary."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm

data=defaultdict(dict)
with (Path(__file__).parent/'cells.csv').open() as f:
    for r in csv.DictReader(f):
        data[r['phase'],r['gpu']][r['case'],int(r['t']),r['arm']]=r
real = ('spread','uniform','relocated','warm','hotrel')
def speed(r):
    return float(r['speedup'])
def gain(cells, arm, where, other):
    xs=[]
    for (s,t,c),r in cells.items():
        if c!=arm or not where(s,t):continue
        ref=max([1.]+[speed(cells[s,t,k]) for k in other if (s,t,k) in cells])
        xs.append(speed(r)/ref)
    return gm(xs) if xs else float('nan')
def row(values):
    print('| '+' | '.join(f'{v:.3f}' if isinstance(v,float) else str(v) for v in values)+' |')
def title(head):
    print()
    row(head.split('/'))
    row(['---']+['---:']*head.count('/'))

print('# IQ2_XS short Down')
print('\n## Held-out layer 12, four CTA launch W\n')
print('Strong uses the better of A, O and B independently in each cell. W over X divides their paired speedups against A. All uses A, O, B and X. The 28 real cells have equal weights.')
title('GPU/W over A/W over strong/X over strong/W over X/W over all/T3,4 rotating W over X/worst W over A/worst W over strong')
proof={gpu:cells for (phase,gpu),cells in data.items() if phase=='bound'}
def compare(cells, where):
    return gain(cells,'W',where,'')/gain(cells,'X',where,'')
def actual(s,t):
    return s in real
def important(s,t):
    return s in ('spread','relocated') and t in (3,4)
for gpu,cells in proof.items():
    x=[(speed(r),speed(r)/max(1,speed(cells[s,t,'O']),speed(cells[s,t,'B'])))
       for (s,t,c),r in cells.items() if s in real and c=='W']
    row([gpu,gain(cells,'W',actual,''),*(gain(cells,c,actual,'OB') for c in 'WX'),compare(cells,actual),
         gain(cells,'W',actual,'OBX'),compare(cells,important),*(min(v) for v in zip(*x))])
over=[gain(c,'W',actual,'OB') for c in proof.values()]
vsx=gm(compare(c,actual) for c in proof.values())
imp=gm(compare(c,important) for c in proof.values())
accepted=sum(x>=1.05 for x in over)>=2 and min(over)>=1.0 and vsx>1.0 and imp>=0.97
print(f'\nW over X pooled {vsx:.4f}, T3,4 spread and relocated {imp:.4f}. W meets the four-CTA timing gate = {accepted}.')
print('\n### W per family over strong\n')
print('Synthetic K=256/768 only compares W and A. Locations use equal cell weights within each column.')
title('GPU/T3,4 spread/T3,4 reloc/spread/uniform/relocated/warm/hotrel/K256/K768')
for gpu,cells in proof.items():
    row([gpu,*(gain(cells,'W',lambda s,t:s==k and t in (3,4),'OB') for k in ('spread','relocated')),
         *(gain(cells,'W',lambda s,t:s==k,'OB') for k in real),
         *(gain(cells,'W',lambda s,t:s.endswith(k),'') for k in ['256','768'])])
print('\n### Default-width cells\n')
print('Microseconds for A and W are separate paired-arm medians. Ratios are medians of paired sums. The last column is W paired wins over A out of eleven.')
title('GPU/case/T/A us/W us/W over A/W over strong/X over strong/W wins')
for gpu,cells in proof.items():
    for s in ('spread','relocated'):
        for t in (3,4):
            r=cells[s,t,'W']
            row([gpu,s,t,float(r['a_us']),float(r['b_us']),speed(r),*(gain(cells,c,lambda k,n:k==s and n==t,'OB') for c in 'WX'),r['wins']])
print('\n### Adverse cases and baseline drift\n')
print('Lists every confirmation W/A regression. See cells.csv for all arms. Drift is the highest median larger/smaller A duration in the same quartet across all arms and cells.')
for gpu,cells in proof.items():
    losses=[f'{s} T{t} {speed(r):.3f}' for (s,t,c),r in cells.items() if c=='W' and speed(r)<1]
    worst,key=max((float(r['a_skew']),key) for key,r in cells.items())
    print(f'- {gpu} drift {worst:.3f} ({key[0]} T{key[1]} {key[2]}). ' + (', '.join(losses) if losses else 'No paired-median regression')+'.')

print('\n## Previous asymmetric confirmation on layer 0\n')
print('Real bank only. Geometric means of paired speedups. Strong uses the better of A, O and B independently in each cell. All uses A, O, B, C, F and W. The last three are proposed variants.')
title('GPU/X over A/X over strong/C over strong/F over strong/W over strong/X over all/worst X over A/worst X over strong')
final={gpu:cells for (phase,gpu),cells in data.items() if phase=='final'}
for gpu,cells in final.items():
    where=lambda s,t:s in real
    x=[(speed(r),speed(r)/max(1,speed(cells[s,t,'O']),speed(cells[s,t,'B'])))
       for (s,t,c),r in cells.items() if s in real and c=='X']
    row([gpu,gain(cells,'X',where,''),*(gain(cells,c,where,'OB') for c in 'XCFW'),gain(cells,'X',where,'OBCFW'),*(min(v) for v in zip(*x))])
print('\n### X per family over strong\n')
print('Synthetic K=256/768 only compares X and A. Locations use equal cell weights within each column.')
title('GPU/T3,4 spread/T3,4 reloc/spread/uniform/relocated/warm/hotrel/K256/K768')
for gpu,cells in final.items():
    row([gpu,*(gain(cells,'X',lambda s,t:s==k and t in (3,4),'OB') for k in ('spread','relocated')),
         *(gain(cells,'X',lambda s,t:s==k,'OB') for k in real),
         *(gain(cells,'X',lambda s,t:s.endswith(k),'') for k in ['256','768'])])
print('\n### Default-width cells\n')
print('Microseconds for A and X are separate paired-arm medians. Ratios are medians of paired sums. W is the four-CTA ablation. The last column is X paired wins over A out of nine.')
title('GPU/case/T/A us/X us/X over A/X over strong/W over strong/X wins')
for gpu,cells in final.items():
    for s in ('spread','relocated'):
        for t in (3,4):
            r=cells[s,t,'X']
            row([gpu,s,t,float(r['a_us']),float(r['b_us']),speed(r),*(gain(cells,c,lambda k,n:k==s and n==t,'OB') for c in 'XW'),r['wins']])
print('\n### Adverse cases and baseline drift\n')
print('Lists every confirmation X/A regression. See cells.csv for all arms. Drift is the highest median larger/smaller A duration in the same quartet across all arms and cells.')
for gpu,cells in final.items():
    losses=[f'{s} T{t} {speed(r):.3f}' for (s,t,c),r in cells.items() if c=='X' and speed(r)<1]
    worst,key=max((float(r['a_skew']),key) for key,r in cells.items())
    print(f'- {gpu} drift {worst:.3f} ({key[0]} T{key[1]} {key[2]}). ' + (', '.join(losses) if losses else 'No paired-median regression')+'.')
print('\n## Exploratory screens\n')
print('Each number is the geometric mean against the existing A over 20 cells. Letters are phase-local. See the corresponding invoke.cuh and variants.cuh.')
for target in ('pilot','second'):
    cases={gpu:cells for (phase,gpu),cells in data.items() if phase==target}
    print('\n### '+target)
    title('Arm/'+'/'.join(cases))
    for arm in sorted({c for s,t,c in next(iter(cases.values()))}):
        row([arm,*(gain(cells,arm,lambda s,t:True,'') for cells in cases.values())])
