from pathlib import Path
from statistics import median, geometric_mean as gm
from collections import defaultdict, Counter
import csv,sys,re
def parse(p):
    rows=defaultdict(lambda:defaultdict(dict));sche={}
    for t in csv.DictReader(open(p)):
        key=(int(t['hq']),int(t['hkv']),int(t['w']),int(t['keys'])-int(t['w']),int(t['mode']));a=t['arm']
        rows[key][a][int(t['sample'])]=(float(t['first'])+float(t['last']))/2
        sche[key,a]=(int(t['swept']),int(t['half_slots']),int(t['at_once']))
    for k,data in rows.items():
        z={a:median(x.values()) for a,x in data.items()}
        s={a:median(data['A'][j]/x[j] for j in x) for a,x in data.items()}
        yield dict(key=k,head=k[0],w=k[2],hist=k[3],sche={a:sche[k,a] for a in data},time=z,speed=s)
def show(rows):
    if not rows:return
    arms=sorted(rows[0]['time'])
    for r in rows:
        k=r['key']
        times=' '.join(f'{r["time"][a]:7.1f}' for a in arms)
        speeds=' '.join(f'{r["speed"][a]:5.3f}' for a in arms[1:])
        sc=' '.join(f'{r["sche"][a][0]:4}{r["sche"][a][2]:2}' for a in arms[::2])
        print('%2d %4d %5d'%(k[0],k[2],k[3]),times,'  ',speeds,'  ',sc)
def brief(rows):
    if not rows:return
    for cat,f in [('all',lambda r:True),('target',lambda r:r['head']==24 and r['w'] in (256,512) and r['hist']>=8192),('mid',lambda r:r['w']>=256 and r['hist']>=2048),('cold',lambda r:r['hist']==0),('small',lambda r:r['w']<256 and r['hist']>0)]:
        u=[x for x in rows if f(x)]
        if not u:continue
        line=[f'{cat:7} {len(u):3}']
        for a in sorted(rows[0]['time'])[1:]:
            q=[x['speed'][a] for x in u]
            line.append(f'{a} {gm(q):.3f}/{min(q):.3f}/{sum(t>=1.05 for t in q):2}')
        print(' '.join(line))
if __name__=='__main__':
    for root in sys.argv[1:]:
        if root.startswith('--'):continue
        for p in sorted(Path(root).glob('RTX_*/pf/run.csv')):
            if not p.stat().st_size:continue
            allrows=list(parse(p))
            print(p.parent.parent.name,len(allrows),p.with_name('test.log').read_text('utf-8').splitlines()[-1][-66:])
            if '--all' in sys.argv:show(allrows)
            if '--target' in sys.argv:show([r for r in allrows if r['w'] in (256,512) and r['hist']>=8192])
            brief(allrows)
