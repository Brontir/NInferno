"""Recompute the tabular results entirely from raw CSV files. No third-party dependencies."""
from pathlib import Path
import csv,math,re,sys
from collections import defaultdict,Counter
from statistics import median, geometric_mean as gm
if len(sys.argv)>1:sys.stdout.reconfigure(newline='')
root=Path(__file__).resolve().parent
from functools import partial
print=partial(print,file=sys.stderr)
counts=Counter()
states=1
for i,layer in enumerate(list(range(6))+list(range(6,18))*3+list(range(18,24))):
    if layer==6:states=2
    if 18<=i<42:counts[2,4]+=1
    if layer:counts[states,3 if layer%6==5 else 1]+=1
    if layer%6==0:states+=1
    counts[states,1]+=1
counts[states,1]+=1
assert len(counts)==9 and sum(counts.values())==120
cells=[]
stats=[]
visits=defaultdict(list)
agg=defaultdict(list)
def out(name,cols,rows):
    f=sys.stdout if len(sys.argv)>1 and sys.argv[1]==name else open(root/(name+'.csv'),'w',newline='')
    c=csv.writer(f,lineterminator='\n')
    c.writerow(cols.split())
    for r in rows:c.writerow([f'{v:.8f}' if type(v)==float else v for v in r])
    if f!=sys.stdout:f.close()
def inspect(p):
    study,gpu=p.parts[-3:-1]
    wd=p.parent
    assert (wd/'test.rc').read_text().strip()=='0'
    log=(wd/'test.log').read_text()
    found=re.search(r'PASS groups=(\d+) checks=(\d+) cpu_values=(\d+) worst=([\d.\-e]+)',log)
    assert found and not re.search(r'[1-9]\d* bytes spill (?:stores|loads)',log)
    n,reps,check,grp={'first':(61793,7,1056,196),'live':(61827,7,1372,196),'rep':(61837,9,1827,261)}[study]
    assert int(found[1])==grp and int(found[2])==check
    dims={(t,2304,s,q)for s,q in counts for t in ((1,2,3,4,8,16,32)if study=='rep'else(1,3,4,8))}
    if study=='rep':
        dims.update((4,h,s,q)for h in (256,1024,2312,4096)for s in(2,4,6,12)for q in(1,4))
    g=defaultdict(list);sms=set()
    for r in csv.DictReader(open(p)):
        assert int(r['seed'])==n
        t,h,s,q,ch=(int(r[k])for k in 't h states queries chain'.split())
        rot=min(48 if study=='rep'else 16,max(1,(12 if study=='rep'else 1)*1024**2//(2*t*h*s)))
        assert int(r['rot'])==rot
        sms.add(int(r['sms']))
        us=lambda z:(float(r[z+'0'])+float(r[z+'1']))*.5
        a,b=us('a'),us('b')
        assert min(a,b)>0 and all(map(math.isfinite,(a,b)))
        g[(t,h,s,q,ch,r['arm'])].append((int(r['rep']),a,b))
    assert len(sms)==1
    assert set(g)=={(t,h,s,q,ch,c) for (t,h,s,q)in dims for ch in(0,1)
                    for c in ('BCPUNR' if study=='first'else 'LFEJHWT'if ch else 'LFEJ')}
    stats.append([study,gpu,sms.pop(),n,reps,*found.groups()])
    times=defaultdict(dict)
    for k,v in g.items():
        assert sorted(i for i,_,_ in v)==list(range(reps))
        times[k[:-1]][k[-1]]=median(b for i,a,b in v)
    for (t,h,s,q,ch,arm),v in sorted(g.items()):
        r=median(a/b for _,a,b in v)
        af=median(a for _,a,b in v)
        bf=median(b for _,a,b in v)
        ctl,label=min([(af,'A')]+[(b,c)for c,b in times[t,h,s,q,ch].items()if c!=arm])
        cells.append([study,gpu,t,h,s,q,ch,arm,af,bf,r,label,ctl/bf])
        for device in [gpu,'ALL']:
            for key in (('real','T'+str(t),'S'+str(s),'Q'+str(q),'T34' if t in(3,4) else 'Tother')if h==2304 else('synthetic','H'+str(h))):
                agg[study,device,ch,arm,key].append((r,ctl/bf))
        if h==2304:
            visits[study,gpu,ch,arm,t].append((counts[s,q],af,bf))
for p in sorted((root/'raw').glob('*/*/run.csv')):inspect(p)
assert cells
summary=[]
for k,v in sorted(agg.items()):
    x,y=zip(*v)
    summary.append([*k,len(x),sum(r>=1.05 for r in x),sum(r<1 for r in x),min(x),gm(x),max(x),gm(y)])
price=[]
for k,v in sorted(visits.items()):
    assert len(v)==9 and sum(u for u,_,_ in v)==120
    a=sum(u*a for u,a,_ in v)
    b=sum(u*b for u,_,b in v)
    price.append([*k,a,b,a-b,a/b])
out('cells','study gpu t h states queries chain arm before_us after_us paired fastest_control vs_control',cells)
out('summary','study gpu chain arm segment count ge105 losses minimum geo maximum vs_control',summary)
out('price','study gpu chain arm t before_us after_us saved_us ratio',price)
out('checks','study gpu sms seed reps groups checks cpu_values worst',stats)
sys.stdout.buffer.write((root/"cells.csv").read_bytes())
