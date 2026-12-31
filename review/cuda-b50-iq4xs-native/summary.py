from collections import defaultdict
import csv
from pathlib import Path
from statistics import geometric_mean as gm
import sys

here=Path(__file__).parent
by=defaultdict(dict)
with (here/'cells.csv').open() as f:
    for r in csv.DictReader(f):
        by[r['gpu']][r['case'],int(r['t']),r['arm']]=r

def row(vs):
    print('| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in vs)+' |')
def head(cols):
    print()
    row(cols.split('/'))
    row(['---']+['---:']*cols.count('/'))

is2=any(k[2]=='W' for d in by.values()for k in d)
target='W' if is2 else 'X'
strong='OB' if is2 else 'RU'
def val(d,s,t,c):
    return float(d[s,t,c]['speedup']) if (s,t,c) in d else 1.
def gain(d,s,t,ctrl):
    return val(d,s,t,target)/max([1.]+[val(d,s,t,c)for c in ctrl])
print('# Native 120a supplementary test\n')
print('Matched quartets. A = current launch. Strong = maximum of 1 and available normalized control speedups per cell. Ratios above 1 favor the candidate.')
if not is2: print('\nTiming forces the bandwidth guard to the boundary. The 5080 is an exclusion check. Direct rows compare R, U and A. Relocated and misaligned rows compare A only.')
head('Board/Subset/Cells/Over A/Over strong/Min over A/Min over strong/5% over A/5% over strong')
for gpu,d in by.items():
    real=('spread','uniform','warm','relocated')+ (('hotrel',) if is2 else ('shifted',))
    subsets={
        'rotating T3,4':lambda s,t:s=='spread' and t in [3,4],
        'relocated T3,4':lambda s,t:s=='relocated' and t in [3,4],
        'rotating direct':lambda s,t:s in ('spread','uniform'),
        'warm direct':lambda s,t:s=='warm',
        'direct':lambda s,t:s in ('spread','uniform','warm'),
        'relocated':lambda s,t:s=='relocated',
        ('hotrel' if is2 else 'shifted'):lambda s,t:s==('hotrel' if is2 else 'shifted'),
        'all real':lambda s,t:s in real,
        'synthetic':lambda s,t:s not in real,
    }
    for name,pred in subsets.items():
        a,b=zip(*((gain(d,s,t,''),gain(d,s,t,strong))for s,t,c in d if c==target and pred(s,t)))
        row([gpu,name,len(a),gm(a),gm(b),min(a),min(b),sum(r>=1.05 for r in a),sum(r>=1.05 for r in b)])
print('\n## Microseconds\n')
head('Board/Case/T/A us/'+target+' us/Over A/Over strong/Wins')
for gpu,d in by.items():
    for s in ['spread','relocated']:
        for t in (3,4):
            r=d[s,t,target]
            row([gpu,s,t,float(r['a_us']),float(r['b_us']),val(d,s,t,target),gain(d,s,t,strong),r['wins']])
print('\n## Cautions\n')
for gpu,d in by.items():
    drift,k=max((float(r['a_skew']),k)for k,r in d.items())
    print(f'- {gpu} maximum median baseline drift {drift:.4f} ({k[0]} T{k[1]} {k[2]}).')
    for controls,n in [('', 'A'),(strong,'strong')]:
        losses=[f'{s} T{t} {gain(d,s,t,controls):.4f}'for s,t,c in d if c==target and gain(d,s,t,controls)<1]
        print('  - Below '+n+' in '+(', '.join(losses) if losses else 'zero cells')+'.')
    if is2:
        print(f"  - W over alternative X = {gm(val(d,s,t,'W')/val(d,s,t,'X') for s,t,c in d if c=='W' and (s,t,'X') in d):.4f}.")
