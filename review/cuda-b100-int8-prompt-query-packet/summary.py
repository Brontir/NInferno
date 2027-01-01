"""Reconcile per-cell medians with the sum of the same call durations."""
import csv
from pathlib import Path
from statistics import median
root=Path(__file__).parent
allrows=list(csv.DictReader((root/'cells.csv').open()))
tested=[r for r in allrows if r['kit']=='proof' and r['arm']=='C']
data=[r for r in tested if r['kind']!='sweep']
def heading(msg):
    print('\n### '+msg+'\n')
    print('|Slice|Cells|Before us|After us|Median|Sum gain|>=5%|Slower|Worst|vs all other arms|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
def show(name,rows):
    if not rows:return
    column=lambda key:[float(r[key])for r in rows]
    x,y,v,t=map(column,['before_us','after_us','gain_pct','trial_pct'])
    print(f'|{name}|{len(rows)}|{median(x):.3f}|{median(y):.3f}|{median(v):+.2f}%|'
          f'{100*(sum(x)/sum(y)-1):+.2f}%|{sum(z>=5 for z in v)}|{sum(z<0 for z in v)}|'
          f'{min(v):+.2f}%|{median(t):+.2f}%|')
def group(rows,key):
    for k in sorted(set(map(key,rows))):
        show(k,[r for r in rows if key(r)==k])
print('# Full INT8 prompt attention')
print('\nOne vote per shape and board. Sum gain compares sums of corresponding cell medians. Positive means faster. Other arms include experimental implementations.')
heading('Production C vs A when any parallel launch runs')
show('All active',data)
group(data,lambda r:r['gpu'])
heading("Parallel only, including any merge after the key blocks")
parallel = [r for r in data if r["kind"] == "parallel"]
show("All parallel", parallel)
group(parallel, lambda r:r["gpu"])
group(parallel, lambda r:"prior " + r["prior"])
heading("Complete measured calls at selected boundaries")
for h, kv, w, n in [(16,2,17,0), (16,2,257,8192), (24,4,512,0), (24,4,4096,8192)]:
    group([r for r in tested if tuple(int(r[k]) for k in ("hq","hkv","tokens","prior")) == (h,kv,w,n)],
          lambda r: f"{h}/{kv} T{w} prior {n} " + r["gpu"] + " " + r["kind"])
heading('Shape breakdown of those active calls')
group(data,lambda r:r['hq']+'/'+r['hkv']+' heads')
group(data,lambda r:r['kind'])
group(data,lambda r:'prior '+r['prior'])
group(data,lambda r:'T>256' if int(r['tokens'])>256 else 'Prefill T<=256')
for w in sorted(set(int(r['tokens'])for r in data)):
    show('T'+str(w),[r for r in data if int(r['tokens'])==w])
heading('After 8192 previous keys with a parallel launch')
hot=[r for r in data if r['prior']=='8192']
show('All active warm',hot)
group(hot,lambda r:r['gpu'])
heading('Pure sweeps stay unchanged')
sweep=[r for r in tested if r['kind']=='sweep']
show('Pure sweeps',sweep)
group(sweep,lambda r:r['gpu'])
heading('Every production case, including pure sweeps')
show('All tested',tested)
group(tested,lambda r:r['gpu'])
group(tested,lambda r:'prior '+r['prior'])
heading('Other comparisons, respective full grids')
group([r for r in allrows if r not in tested], lambda r:r['kit']+' '+r['arm'])
heading('All losses with a parallel launch')
for r in sorted(data,key=lambda x:float(x['gain_pct'])):
    if float(r['gain_pct'])<0:
        show('{gpu} {hq}/{hkv} T{tokens} prior {prior} {kind}'.format(**r),[r])
