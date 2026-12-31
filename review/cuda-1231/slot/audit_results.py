"""Recompute the admission planner results from the per-graph CSV captures."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean as gm
import math
BASE = Path(__file__).resolve().parents[1] / 'raw'
GROUPS = {'slots':(92,7,'ABFDTIG'),'confirm':(105,11,'ABV'),'confirm2':(116,9,'ABCV'),'lean':(90,9,'BTMNCRS')}
def read(p):
    groups,rounds,arms=GROUPS[p.parent.name]
    graphs=defaultdict(lambda: defaultdict(dict))
    positions=defaultdict(set)
    with p.open() as fp:
        for x in csv.DictReader(fp):
            n=int(x['sample'])
            k=tuple(int(x[name]) for name in ('mode','A','E','S','P','key','stage','n','misses'))
            a=x['arm']
            times=[float(x[y])for y in ('us0','us1')]
            assert n in range(rounds) and a in arms and a not in graphs[k][n]
            assert all(math.isfinite(t) and t>0 for t in times)
            graphs[k][n][a]=sum(times)/2
            positions[k,n].add(int(x['position']))
    assert len(graphs)==groups and len({k[5] for k in graphs})==groups
    for k,g in graphs.items():
        assert len(g)==rounds
        for n,r in g.items():
            assert set(r)==set(arms) and positions[k,n]==set(range(len(arms)))
    return graphs
def summary(v):
    t=list(zip(*v))
    return '%.4f -> %.4f, %.4fx, worst %.4fx, %d/%d >=1.05, %d slower' % (gm(t[0]),gm(t[1]),gm(t[2]),min(t[2]),sum(r>=1.05 for r in t[2]),len(v),sum(r<1 for r in t[2]))
def calc(p):
    graphs=read(p)
    phase=p.parent.name
    print('\n'+phase,p.parents[1].name)
    raw=[]
    for arm in {'slots':'DFGIT','confirm':'V','confirm2':'CV','lean':'TM'}[phase]:
        labels=defaultdict(list)
        for k,r in graphs.items():
            mode,n,experts,slots,planes,key,*_=k
            g=list(r.values())
            bases='AB' if 'A' in g[0] else 'B'
            times={a:median(t[a] for t in g)for a in bases+arm}
            best=min(bases,key=times.get)
            q=(times[best],times[arm],median(t[best]/t[arm] for t in g))
            if mode==0:
                name='primary' if slots>=256 else 'small'
                labels[name].append(q)
                if name=='primary':
                    if phase=='confirm':
                        labels[name+str(n)].append(q)
                        for a in bases:labels['vs '+a].append((times[a],times[arm],median(t[a]/t[arm]for t in g)))
                        raw.extend(min(t[a] for a in bases)/t[arm]for t in g)
            elif mode==1:labels['all-hit'].append(q)
            elif mode==2:labels['spill'].append(q)
            elif mode==3:labels['prefetch' if n<=256 else 'stress'].append(q)
        for l,v in labels.items():print(arm,l,summary(v))
    return raw
if __name__=='__main__':
    raw=[]
    for phase in GROUPS:
        for p in sorted(BASE.glob('*/*/'+phase+'/run.csv')):raw+=calc(p)
    print('\nIndependent best of both baselines at each primary confirmation sample',sum(x>=1.05 for x in raw),'/',len(raw),'worst %.4f'%min(raw))
    from solo_report import report
    for p in sorted(BASE.glob('*/*/solo/run.csv')):
        print('\n'+p.parents[1].name)
        report(p)
