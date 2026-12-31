"""Produce a Markdown table from cells.csv. No rows are selected based on measured time."""
from pathlib import Path
import math,csv,statistics as st,collections,sys
sys.stdout.reconfigure(encoding='utf-8',newline='\n')
rows=list(csv.DictReader((Path(__file__).parent/'cells.csv').open()))
def group(seq,fields):
    out=collections.defaultdict(list)
    for row in seq:out[tuple(row[field] for field in fields.split())].append(row)
    return out
def gm(items):return st.geometric_mean(list(items))
def calc(items,field='a_over_arm'):return gm(float(x[field])for x in items)
def arm(row):
    return 'F' if row['kit']=='q4proof' and row['gpu'] in ('RTX_3090','RTX_4080S','RTX_4090') else 'E'
def name(row):
    return row.replace('RTX_','').replace('_',' ')
all_real=[row for row in rows if row['real']=='1' and row['arm']==arm(row)]
final=[r for r in all_real if r['kit']!='wide' or r['codec']=='IQ3_S']
print('## Timed Down stage on real weight banks\n')
print('| Codec | RTX | Arm | A µs | Paired µs | A / paired | Strongest / paired | Lowest A / paired | ≥1.05 vs strongest | A drift |')
print('|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
for (kit,codec,gpu),v in group(final,'kit codec gpu').items():
    assert len(v)==13
    a=calc(v,'median_a_us')
    b=calc(v,'median_arm_us')
    x=calc(v)
    y=calc(v,'control_over_arm')
    z=min(float(r['a_over_arm'])for r in v)
    count=sum(float(r['control_over_arm'])>=1.05 for r in v)
    clk=sum(float(r['range_of_median_a'])>1.10 for r in v)
    print(f'| {codec} | {name(gpu)} | {arm(v[0])} | {a:.1f} | {b:.1f} | {x:.3f} | {y:.3f} | {z:.3f} | {count}/13 | {clk}/13 |')
print('\n## Real weight cells by prompt length\n')
print('| T | ≥1.05 vs A | ≥1.05 vs strongest | Below strongest | A / paired | Strongest / paired | Lowest vs strongest |')
print('|---:|---:|---:|---:|---:|---:|---:|')
for (t,),v in sorted(group(final,'t').items(),key=lambda z:int(z[0][0])):
    n=len(v)
    count=sum(float(r['control_over_arm'])>=1.05 for r in v)
    count_a=sum(float(r['a_over_arm'])>=1.05 for r in v)
    loss=sum(float(r['control_over_arm'])<1.0 for r in v)
    print(f'| {t} | {count_a}/{n} | {count}/{n} | {loss}/{n} | {calc(v):.3f} | {calc(v,"control_over_arm"):.3f} | {min(float(r["control_over_arm"]) for r in v):.3f} |')
print('\n## Q4_K controls on real weights\n')
print('| Codec | RTX | First E | First E vs best | Second B | Second E | Second F | Chosen vs other paired |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for (codec,gpu),allrows in group([r for r in rows if r['real']=='1' and 'Q4_K' in r['codec'] and 'IQ4' not in r['codec']],'codec gpu').items():
    g=group(allrows,'kit arm')
    p=g['wide','E']
    b,e,f=[calc(g['q4proof',a])for a in 'BEF']
    vs_other=e/f if arm(g['q4proof','E'][0])=='E' else f/e
    print(f'| {codec} | {name(gpu)} | {calc(p):.3f} | {calc(p,"control_over_arm"):.3f} | {b:.3f} | {e:.3f} | {f:.3f} | {vs_other:.3f} |')
print('\n## Q4_K generated weights, 1,024 output rows\n')
print('| K | Cells | Minimum vs A | Maximum vs A | Minimum vs A and B | Maximum vs A and B |')
print('|---:|---:|---:|---:|---:|---:|')
for (k,),v in sorted(group([r for r in rows if r['real']=='0' and r['arm']==arm(r)],'k').items(),key=lambda r:int(r[0][0])):
    a=[float(r['a_over_arm'])for r in v]
    b=[float(r['control_over_arm'])for r in v]
    print(f'| {k} | {len(v)} | {min(a):.3f} | {max(a):.3f} | {min(b):.3f} | {max(b):.3f} |')
