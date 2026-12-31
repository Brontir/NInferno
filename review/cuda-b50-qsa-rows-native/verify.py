"""Replay paired QSA results. Python 3.9 or later, standard library only."""
from pathlib import Path
from statistics import median, geometric_mean as gm
import csv,math,re,sys
from collections import defaultdict

def require(test,why):
    if not test:raise ValueError(why)

def shapes(phase):
    if phase=='pilot':
        return [(h,w,b,n,k) for h in (16,24) for n in (16384,65536,131072) for k in (0,1,2)
                for w,b in ((1,1),(4,1),(3,4))]
    if phase=='controls':
        small=[(h,w,1,n,0) for h in (16,24) for n in (256,1024,4095,4096,6144,8187) for w in (1,3)]
        whole=[(h,w,b,n,k) for h in (16,24) for n in (8192,32768,65536) for w,b,k in ((128,1,0),(16,8,5))]
        return small+whole
    long=[(h,w,b,n,k) for h in (16,24) for n in (8192,16419,32768,65536,131072,262144) for k in (0,5,6)
          for w,b in ((1,1),(3,1),(4,1),(3,4),(4,4),(4,8))]
    short=[(h,w,b,n,k) for h in (16,24) for n in (32,127,4096,6144,8187) for k in (0,2)
           for w,b in ((1,1),(3,4),(4,8))]
    return short+long

def parse(path,phase):
    expected=set(shapes(phase))
    pilot=phase=='pilot'
    seed,trials,arms,passes=(42781,7,'ABCDEFGH',826) if pilot else (59233,9,'AB',602)
    total=64 if pilot else 350
    if phase=='controls':seed,passes,total=76153,76,40
    if phase=='balance':seed=30293
    mirrors=trials*2 if phase=='balance' else trials
    log=(path/'test.log').read_text('utf-8')
    match=re.findall(r'^device=.+ sms=(\d+) sm=(\d+) samples=(\d+) seed=(\d+)$',log,re.M)
    require(len(match)==1,(path,'device'))
    sms,sm,t,start=map(int,match[0])
    require(t==trials and start==seed and 'FAIL' not in log,(path,'incomplete run'))
    want=f"PASS {total} shapes {passes} byte comparisons of partials, maxima, sums and BF16 outputs"
    require(want in log,(path,want))
    r=defaultdict(lambda:defaultdict(dict))
    layers={}
    with (path/'run.csv').open('r',encoding='ascii',newline='') as f:
        for x in csv.DictReader(f):
            h,w,b,words,n,k,l,trial=map(int,(x[a] for a in ('heads','width','batch','words','keys','skew','layers','sample')))
            key=h,w,b,n,k
            arm=x['arm']
            require(key in expected and arm in arms and 0<=trial<mirrors and int(x['seed'])==seed,(path,key,arm,trial))
            require(words==n//128+1 and l==max(1,min(10,(2100<<20)//(((n+63)//64)*b*64*2*528))),(path,key,'envelope'))
            require(arm not in r[key][trial],(path,key,trial,'duplicate'))
            a,c=float(x['first']),float(x['last'])
            require(min(a,c)>0 and math.isfinite(a+c),(path,key,'invalid time'))
            r[key][trial][arm]=(a+c)/2
            layers[key]=l
    require(set(r)==expected,(path,'missing shapes',expected-set(r)))
    for key in sorted(r):
        h,w,b,n,k=key
        words=n//128+1
        count=w*b
        if count>22*sms//34:route='whole'
        elif words>64:route='long'
        elif words==1:route='one'
        elif 33<=words<=64 and count*34>2*sms:route='dense'
        else:route='unchanged'
        rows=r[key]
        require(len(rows)==mirrors and all(set(t)==set(arms) for t in rows.values()),(path,key,'missing samples'))
        if phase=='balance':
            grouped={}
            for t in range(trials):
                u,v=rows[2*t],rows[2*t+1]
                require(list(u)==list(v)[::-1],(path,key,t,'not balanced'))
                grouped[t]={a:(u[a]+v[a])/2 for a in arms}
            rows=grouped
        for arm in arms[1:]:
            parts=[]
            for t in rows.values():
                a,c=t['A'],t[arm]
                best=min(a,t['B']) if pilot else a
                parts.append((a,best,c,a/c,best/c,a-c,best-c))
            a,best,c,x,y,da,db=map(median,zip(*parts))
            yield dict(phase=phase,device=path.name,sm=sm,sms=sms,hq=h,width=w,batch=b,words=words,keys=n,skew=k,
                       layers=layers[key],route=route,arm=arm,current_us=a,best_us=best,arm_us=c,over_current=x,over_best=y,
                       saved_us=da,saved_best_us=db,wins=sum(t[3]>1 for t in parts),wins_best=sum(t[4]>1 for t in parts))

def summary(rows):
    def col(k):return [r[k] for r in rows]
    return (len(rows),gm(col('current_us')),gm(col('arm_us')),gm(col('over_current')),min(col('over_current')),
            sum(i<1 for i in col('over_current')),sum(i<.99 for i in col('over_current')),sum(i>=1.05 for i in col('over_current')),
            gm(col('over_best')),sum(col('saved_us')))

def compact(rows):
    return '%3d %.3f -> %.3f us, %.5fx, min %.5f, loss %d (>1%% %d), >=5%% %d, strong %.5fx, sum saved %.2f'%summary(rows)

def main(root):
    writer=None
    allrows=defaultdict(list)
    for phase in ('pilot','launch','repeat','controls','balance'):
        for path in sorted((root/phase).glob('RTX_*')):
            rows=list(parse(path,phase))
            if writer is None:
                writer=csv.DictWriter(sys.stdout,rows[0],lineterminator='\n')
                writer.writeheader()
            writer.writerows(rows)
            picked=[x for x in rows if x['arm']==('H' if phase=='pilot' else 'B')]
            for route in sorted(set(x['route'] for x in picked)):
                group=[i for i in picked if i['route']==route]
                allrows[phase,route].extend(group)
                print(phase,path.name,route,compact(group),file=sys.stderr)
    for k,v in allrows.items():print(*k,'pooled',compact(v),file=sys.stderr)
    require(writer is not None,'no input')
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples')
