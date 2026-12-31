"""Replay paired timing summaries for FP8 prompt attention. Python 3.9+."""
from pathlib import Path
from statistics import median, geometric_mean as gm
from collections import defaultdict
import csv,math,sys,re
PHASES={
    'pilot': (62761,7,'ABCDEFGH',182,26,'D'),
    'confirm': (93817,9,'ABC',60,30,'C'),
    'allcodes': (33791,7,'ABCDEFGH',182,26,'B'),
    'perm': (58423,7,'ABCDE',120,30,'C'),
    'final': (90829,9,'ABC',84,42,'C'),
}
GEOS=[(16,2),(24,4),(8,2),(16,4)]
def require(x,why):
    if not x:raise ValueError(why)
def parse(path,phase):
    seed,trials,arms,checks,cases,pick=PHASES[phase]
    text=(path/'test.log').read_text('utf-8')
    match=re.findall(r'^device=.+ sms=(\d+) sm=(\d+) samples=(\d+) seed=(\d+)$',text,re.M)
    require(len(match)==1,(path,'device'))
    sms,sm,t,init=map(int,match[0])
    require((t,init)==(trials,seed) and 'FAIL' not in text,(path,'run'))
    if phase=='final':
        require('PASS 16777216 raw code and scale combinations' in text,(path,'raw validation'))
        require('PASS 65536 raw BF16 queries, repeated and outlier' in text,(path,'query validation'))
        geos=GEOS
        shapes=[(m,w,w+n) for m in (0,1) for w in (128,257,384,768,1024,1536,2816,4096) for n in (0,6144)]
        shapes.extend([(m,w,w+16384) for m in (0,1) for w in (129,1024,4096)])
    elif phase in ('confirm','perm'):
        if phase=='confirm':
            require('PASS 8063230 finite code and scale combinations' in text,(path,'finite validation'))
            geos=GEOS
        else:
            require('PASS 16777216 raw code and scale combinations' in text,(path,'raw validation'))
            geos=GEOS[:2]
        shapes=[(m,w,w+n) for m in (0,1) for w in (96,257,512,1024,2048,4096) for n in (0,8192)]
        shapes.extend([(0,385,2422),(1,385,2422)])
    else:
        if phase=='allcodes':require('PASS 16777216 raw code and scale combinations' in text,(path,'raw validation'))
        geos=GEOS[:2]
        shapes=[(0,w,w+n) for w in (96,257,512,1024,2048,4096) for n in (0,4096,16384)]
    for q,k in geos:
        require(text.count(f'PASS {q}/{k} heads, {cases} shapes, {checks} byte comparisons of all outputs and guard words')==1,(path,q,k))
    expect={(q,k,m,w,n) for q,k in geos for m,w,n in shapes}
    meta={}
    raw=defaultdict(lambda:defaultdict(dict))
    with (path/'run.csv').open('r',encoding='ascii',newline='') as f:
        for x in csv.DictReader(f):
            q,k,w,n,idx,swept,half,count,nodes=map(int,(x[key] for key in ('hq','hkv','w','keys','sample','swept','half_slots','at_once','nodes')))
            key=(q,k,int(x.get('mode',0)),w,n)
            arm=x['arm']
            require(key in expect and arm in arms and 0<=idx<trials and int(x['seed'])==seed,(path,key,arm,idx))
            require(arm not in raw[key][idx] and nodes==(4 if n<=4096 else 2),(path,key,arm,'metadata'))
            require(0<=swept<=w and (swept==w or count>0),(path,key,'schedule'))
            require(meta.setdefault(key,(swept,half,count,nodes))==(swept,half,count,nodes),(path,key,'schedule changed'))
            a,b=float(x['first']),float(x['last'])
            require(all(math.isfinite(z) and z>0 for z in (a,b)),(path,key,'invalid timing'))
            raw[key][idx][arm]=(a+b)/2
    require(set(raw)==expect,(path,'missing shapes',expect-set(raw)))
    for key in sorted(raw):
        q,k,m,w,n=key
        swept,half,count,nodes=meta[key]
        rows=raw[key]
        require(len(rows)==trials and all(set(t)==set(arms) for t in rows.values()),(path,key,'missing samples'))
        for arm in arms:
            parts=[]
            for t in rows.values():
                a,c=t['A'],t[arm]
                best=min(a,t['B']) if phase in ('confirm','final') else a
                parts.append((a,best,c,a/c,best/c,a-c,best-c))
            a,b,c,x,y,da,db=map(median,zip(*parts))
            yield dict(phase=phase,device=path.name,sm=sm,sms=sms,hq=q,hkv=k,mode='append' if m==0 else 'cached',
                       width=w,keys=n,swept=swept,half_slots=half,at_once=count,nodes=nodes,arm=arm,
                       current_us=a,best_us=b,arm_us=c,over_current=x,over_best=y,saved_us=da,saved_best_us=db,
                       wins_current=sum(t[3]>1 for t in parts),wins_best=sum(t[4]>1 for t in parts))
def summary(items):
    def col(k):return [v[k] for v in items]
    x,y=col('over_current'),col('over_best')
    return (len(x), *[gm(col(k)) for k in ('current_us','best_us','arm_us')],gm(x),gm(y),
            min(x),min(y),sum(v<1 for v in x),sum(v<1 for v in y),sum(v<.99 for v in x),sum(v<.99 for v in y),sum(col('saved_us')))
def main(root):
    out=None
    for phase in PHASES:
        for path in sorted((root/phase).glob('RTX_*')):
            rows=list(parse(path,phase))
            if out is None:
                out=csv.DictWriter(sys.stdout,rows[0],lineterminator='\n')
                out.writeheader()
            out.writerows(rows)
            picked=[x for x in rows if x['arm']==PHASES[phase][-1]]
            print(phase,path.name,'%3d %.2f/%.2f -> %.2f us, %.4fx/%.4fx, min %.4f/%.4f, losses %d/%d, >1%% %d/%d, sum saved %.2f us'%summary(picked),file=sys.stderr)
    require(out is not None,'no input')
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples')
