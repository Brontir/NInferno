"""Verify the Ampere prompt replay and print per-cell paired medians. Python 3.9+."""
from pathlib import Path
from statistics import median, geometric_mean as gm
from collections import defaultdict
import sys,csv,re,math

PHASES={'pilot':(74129,5,'ABCDEF','C'),'compact':(93967,5,'ABCDEF','E'),
        'release':(91337,9,'ABC','C')}
def require(ok,why):
    if not ok: raise ValueError(why)
def shapes(phase):
    if phase=='release':
        return [(w,h,int(h==3136)) for w in (17,49,128,256,512,1024,1536)
                for h in (0,3136,12288)]+[(w,24576,1) for w in (256,512,1024)]
    widths=(64,128,256,512,1024,2048) if phase=='pilot' else (17,64,256,512,1024,2048)
    return [(w,h,int(h==2048)) for w in widths for h in (0,2048,8192,24576)]
def parse(path,phase):
    seed,trials,arms,selected=PHASES[phase]
    log=(path/'test.log').read_text('utf8')
    match=re.findall(r'^device=.+ sms=(\d+) sm=(\d+) samples=(\d+) seed=(\d+)$',log,re.M)
    require(len(match)==1,(path,'device'))
    sms,sm,t,start=map(int,match[0])
    require(t==trials and start==seed and sm in (80,86,87) and 'FAIL' not in log,(path,'launch'))
    checks=['PASS 65,536 low/high E4M3 pairs each']
    if phase!='pilot':checks+=['PASS all 4294967296 float bit patterns against CUDA E4M3']
    if phase=='release':checks+=['PASS: 64516 finite pairs, two FP16 paths and FP32']
    for marker in checks:require(log.count(marker)==1,(path,marker))
    total=58 if phase=='release' else 56
    tail=f'{total} shapes, {total*(len(arms)-1)} byte comparisons of all outputs, scratch and guard words'
    heads=re.findall(r'^PASS (\d+)/(\d+) heads, '+re.escape(tail)+r'$',log,re.M)
    heads=tuple((int(a),int(b)) for a,b in heads)
    h1=((24,4),(16,2));h2=((16,4),(8,2))
    require(heads in ((h1,h2,h1+h2) if phase=='release' else (((24,4),),)),(path,'geometries',heads))
    expected={(kv,h,q,w,prior,mode) for kv in 'FK' for h,q in heads for w,prior,mode in shapes(phase)}
    rows=defaultdict(lambda:defaultdict(dict));schedule={}
    with (path/'run.csv').open('r',encoding='ascii',newline='') as f:
        rd=csv.DictReader(f)
        require(rd.fieldnames=='kv,seed,mode,hq,hkv,w,keys,swept,half_slots,at_once,nodes,arm,sample,first,last'.split(','),(path,'columns'))
        for x in rd:
            h,q,w,n,mode,j=map(int,(x[a] for a in ('hq','hkv','w','keys','mode','sample')))
            key=x['kv'],h,q,w,n-w,mode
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
        kv,h,q,w,prior,mode=key
        swept,half,once=schedule[key]
        route='parallel' if not swept else 'sweep' if swept==w else 'mixed'
        group=rows[key]
        require(len(group)==trials and all(set(t)==set(arms) for t in group.values()),(path,key,'missing arms'))
        for arm in arms[1:]:
            pairs=[]
            for t in group.values():
                a,c=t['A'],t[arm]
                b=min(a,t['B'])
                pairs.append((a,t['B'],b,c,a/c,b/c,a-c,b-c))
            a,alt,b,c,x,y,da,db=map(median,zip(*pairs))
            yield dict(phase=phase,device=path.name,sm=sm,sms=sms,kv=kv,hq=h,hkv=q,width=w,prior=prior,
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
        for kv in 'FK':
            chosen=[r for r in rows if r['kv']==kv and r['arm']==PHASES[phase][-1]]
            allrows[phase,kv].extend(chosen)
            print(phase,path.name,kv,compact(chosen),file=sys.stderr)
    for k,v in allrows.items():print(*k,'pooled',compact(v),file=sys.stderr)
    require(writer is not None,'no rows')
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples')
