"""Verify the K8V4 workers replay and print per-cell paired medians. Python 3.9+."""
from pathlib import Path
from statistics import median, geometric_mean as gm
from collections import defaultdict
import sys,csv,re,math

PHASES={'few':(92831,5,'ABCDEFGHI','H'),'workers':(56333,9,'ABCD','D'),
        'dispatch':(78533,9,'ABC','C'),'cross':(12919,9,'ABC','C'),'gate':(21367,9,'ABCDEFG','C'),
        'twin':(27471,9,'ABC','C'),'joint':(75617,9,'ABC','C'),
        'twin0':(27471,9,'ABC','C'),'joint0':(75617,9,'ABC','C')}
def require(ok,why):
    if not ok: raise ValueError(why)
def shapes(phase):
    if phase=='few':return [(w,h,0) for w in (8,17,32,48,64) for h in (0,2048,8192,24576)]
    if phase=='workers':return [(w,h,w&1) for w in (4,9,13,17,21,29,39,48,64) for h in (0,448,2048,8192,24576)]
    return [(w,h,w&1) for w in (4,8,11,16,17,23,32,41,52,64) for h in (0,512,2048,8192,16384)]
def parse(path,phase):
    seed,trials,arms,selected=PHASES[phase]
    log=(path/'test.log').read_text('utf8')
    match=re.findall(r'^device=.+ sms=(\d+) sm=(\d+) samples=(\d+) seed=(\d+)$',log,re.M)
    require(len(match)==1,(path,'device'))
    sms,sm,t,start=map(int,match[0])
    require(t==trials and start==seed and sm>=80 and 'FAIL' not in log,(path,'launch'))
    total={'few':24,'workers':50,'dispatch':57,'cross':57,'gate':54,'twin':57,'joint':57,'twin0':57,'joint0':57}[phase]
    kind='all outputs and guard words' if phase=='few' else 'all outputs, scratch and guard words'
    tail=f'{total} shapes, {total*(len(arms)-1)} byte comparisons of {kind}'
    heads=re.findall(r'^PASS (\d+)/(\d+) heads, '+re.escape(tail)+r'$',log,re.M)
    heads=tuple((int(a),int(b)) for a,b in heads)
    h1=((16,2),(24,4));h2=((16,4),(8,2))
    valid=(((24,4),),) if phase in ('few','gate') else (h1,) if phase=='workers' else (h1,h2,h1+h2)
    require(heads in valid,(path,'geometries',heads))
    expected={(h,q,w,prior,mode) for h,q in heads for w,prior,mode in shapes(phase)}
    rows=defaultdict(lambda:defaultdict(dict));schedule={}
    with (path/'run.csv').open('r',encoding='ascii',newline='') as f:
        rd=csv.DictReader(f)
        require(rd.fieldnames=='seed,mode,hq,hkv,w,keys,swept,half_slots,at_once,nodes,arm,sample,first,last'.split(','),(path,'columns'))
        for x in rd:
            h,q,w,n,mode,j=map(int,(x[a] for a in ('hq','hkv','w','keys','mode','sample')))
            key=h,q,w,n-w,mode
            arm=x['arm']
            require(None not in x and key in expected and arm in arms and 0<=j<trials and int(x['seed'])==seed,(path,key,arm,j))
            require(int(x['nodes'])==(4 if n<=4096 else 2) and arm not in rows[key][j],(path,key,'nodes/duplicate'))
            sched=tuple(int(x[a]) for a in ('swept','half_slots','at_once'))
            require(0<=sched[0]<=w and sched[1]>=0 and (sched[2]>0)==(sched[0]<w) and schedule.setdefault(key,sched)==sched,(path,key,'schedule'))
            a,b=float(x['first']),float(x['last'])
            require(min(a,b)>0 and math.isfinite(a+b),(path,key,'duration'))
            rows[key][j][arm]=(a+b)*.5
    require(set(rows)==expected,(path,'missing',expected-set(rows)))
    for key in sorted(rows):
        h,q,w,prior,mode=key
        swept,half,once=schedule[key]
        span=32 if phase in ('twin','joint','twin0','joint0') else 16
        grid=((h//q*(w-swept)+span-1)//span)*q*once
        route='workers' if 0<grid<=sms else 'outside'
        group=rows[key]
        require(len(group)==trials and all(set(t)==set(arms) for t in group.values()),(path,key,'missing arms'))
        for arm in arms[1:]:
            pairs=[]
            for t in group.values():
                a,c=t['A'],t[arm]
                b=min(a,t['B'])
                pairs.append((a,t['B'],b,c,a/c,b/c,a-c,b-c))
            a,alt,b,c,x,y,da,db=map(median,zip(*pairs))
            yield dict(phase=phase,device=path.name,sm=sm,sms=sms,worker_grid=grid,hq=h,hkv=q,width=w,prior=prior,
                       mode=mode,swept=swept,half_slots=half,at_once=once,route=route,arm=arm,
                       current_us=a,alternate_us=alt,best_us=b,arm_us=c,over_current=x,over_best=y,
                       saved_us=da,saved_best_us=db,wins=sum(i[4]>1 for i in pairs),
                       wins_best=sum(i[5]>1 for i in pairs))
def compact(rows):
    x=[t['over_current'] for t in rows];y=[t['over_best'] for t in rows]
    return (f"{len(rows):3d} {gm(t['current_us'] for t in rows):.3f} -> {gm(t['arm_us'] for t in rows):.3f} us, "
            f"{gm(x):.5f}x min {min(x):.5f}, losses {sum(t<1 for t in x)}, >=5% {sum(t>=1.05 for t in x)}, "
            f"strong {gm(y):.5f}x min {min(y):.5f}, losses {sum(t<1 for t in y)}, >=5% {sum(t>=1.05 for t in y)}")
def records(root):
    for phase in PHASES:
        for path in sorted((root/phase).glob('*')):
            if path.is_dir():yield phase,path,list(parse(path,phase))
def main(root):
    writer=None;allrows=defaultdict(list)
    for phase,path,rows in records(root):
        if writer is None:
            writer=csv.DictWriter(sys.stdout,rows[0],lineterminator='\n');writer.writeheader()
        writer.writerows(rows)
        for route in ('workers','outside'):
            chosen=[r for r in rows if r['route']==route and r['arm']==PHASES[phase][-1]]
            if not chosen:continue
            allrows[phase,route].extend(chosen)
            print(phase,path.name,route,compact(chosen),file=sys.stderr)
    for k,v in allrows.items():print(*k,'pooled',compact(v),file=sys.stderr)
    require(writer is not None,'no rows')
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples')
