import csv,math,statistics,sys
from collections import defaultdict
def gm(items):return math.exp(statistics.mean(map(math.log,items)))
def report(path):
    d=defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r.get('arm') not in ('B','T','M','D'):continue
        d[int(r['planner']),r['arm'],int(r['round']),int(r['key'])].append(float(r['us']))
    assert len(d)==2*4*4*24 and all(len(v)==9 for v in d.values()),len(d)
    m={k:statistics.median(v) for k,v in d.items()}
    for k in (0,1):
        for arm in 'TMD':
            for c in (range(8),range(8,24),range(24)):
                values=[statistics.median(m[k,'B',i,j]/m[k,arm,i,j] for i in range(4)) for j in c]
                a,b=(gm(statistics.median(m[k,t,i,j] for i in range(4)) for j in c)for t in ('B',arm))
                print('planner' if k else 'stage',arm,c,'%.4f -> %.4f, %.4fx, worst %.4f'%(a,b,gm(values),min(values)))
if __name__=='__main__':
    for p in sys.argv[1:]: report(p)
