"""Produce a compact board view directly from the raw paired measurements."""
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm
import sys
sys.dont_write_bytecode=True
from verify import read_run,validate_kits,patterns,arms,widths

validate_kits()
root=Path(__file__).parent
records=[row for f in sorted((root/'raw').glob('*/*/run.csv'))for row in read_run(f)]
data={row[:5]:row for row in records}
def cells(card,pattern):
    return [k[:4] for k in sorted(data)if k[4]=='A'and(card is None or k[1]==card)and(pattern is None or k[2]==pattern)]
def ratios(keys,arm='A'):
    return [data[k+ (arm,)][11]for k in keys]
def best(keys):
    return [min(data[k+(a,)][11]for a in arms)for k in keys]
def card_name(card):
    return card.replace('_',' ')if card else 'All'
def count(x):
    return f'{sum(v>=1.05 for v in x)}/{len(x)}'
def fmt(x):
    return f'{x:.4f}'
cards=sorted({k[1] for k in data})
print('# Paired NT8 results\n')
print('Each measurement cell is one GPU, bank, token width and assignment pattern. Ratios above one favor P. All means are geometric means of paired speedups. The count column uses the original kernel A for the 5% threshold. The last column compares P to the best measured control per cell, including the experimental register-tail alternatives. See README.md for test scope and limitations.\n')
print('| GPU | Banks | Scatter | Skew 48 | Repeat | All vs A | ≥1.05× vs A | Worst vs A | All vs best A/C/E/G |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for card in cards+[None]:
    ks=cells(card,None)
    means=[gm(ratios(cells(card,p)))for p in patterns]
    v=ratios(ks)
    print('|', ' | '.join([card_name(card),str(len(set(k[0]for k in ks))),*map(fmt,means),fmt(gm(v)),count(v),fmt(min(v)),fmt(gm(best(ks)))]),'|')
print('\n## Width and assignment patterns\n')
print('| Pattern | Width | A/P | ≥1.05× vs A | C/P | E/P | G/P | Best/P | P fastest |')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for p in patterns:
    for label,ts in [('T5–8',widths[:4]),('T12–32',widths[4:8]),('T48–80',widths[8:]),('All',widths)]:
        ks=[k for k in cells(None,p) if k[3]in ts]
        v=ratios(ks)
        q=best(ks)
        print('|',' | '.join([p,label,fmt(gm(v)),count(v),*[fmt(gm(ratios(ks,a)))for a in arms[1:]],fmt(gm(q)),f'{sum(x>1 for x in q)}/{len(q)}']),'|')
print('\n## Slowest cases\n')
for label,values in [('A',ratios),('best control',best)]:
    ks=cells(None,None)
    v=values(ks)
    worst=ks[v.index(min(v))]
    m,c,p,t=worst
    a=min(arms,key=lambda x:data[worst+(x,)][11])if label!='A'else 'A'
    r=data[worst+(a,)]
    print(f'* Versus {label}, {m} on {card_name(c)}, {p}, T{t}. {a} took {r[9]:.3f} µs, P took {r[10]:.3f} µs. Paired speedup {fmt(r[11])}×, p10–p90 {fmt(r[12])}–{fmt(r[13])}, {r[14]}/{r[8]} P wins.')
print('\n## Coverage\n')
for m in sorted(set(k[0] for k in data)):
    ks=[k for k in cells(None,None) if k[0]==m]
    samples=sorted(set(str(data[k+('A',)][8]) for k in ks))
    seeds=sorted(set(str(data[k+('A',)][15]) for k in ks))
    print(f'* {m} has {len(ks)} cells, {", ".join(samples)} paired samples per comparison and seed {", ".join(seeds)}. A/P is {fmt(gm(ratios(ks)))}×.')
