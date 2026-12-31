#!/usr/bin/env python3
"""Check all archived runs, recompute per-cell timing ratios. Requires Python 3.10+."""
from pathlib import Path
from statistics import median, geometric_mean
import csv, sys, re, math, tarfile, hashlib
from collections import defaultdict, Counter

ROOT=Path(__file__).resolve().parent
PHASES={
    'signed': (16633,9,'abcd',60,3,True),
    'ranges': (17719,9,'abcdef',66,4,True),
    'fenced': (17719,9,'abcdef',66,4,True),
    'conditional': (28911,9,'abcdef',66,5,False),
    'shortlist': (35025,13,'ab',78,5,False),
    'final': (35047,13,'ab',78,5,False),
}

def check(ok,why):
    if not ok:
        raise ValueError(why)

def inspect(phase,rdc):
    with tarfile.open(ROOT/'kits'/(phase+'.tgz')) as archive:
        files={i.name:archive.extractfile(i).read() for i in archive if i.isfile()}
        check(len(files)==len(archive.getnames()),'duplicate kit entry')
        hashes=files.pop('files.sha256').decode().splitlines()
        check(sorted(hashes)==sorted(hashlib.sha256(b).hexdigest()+'  '+n for n,b in files.items()),'hashes')
        check(('-rdc='+str(rdc).lower()).encode() in files['build.sh'],'rdc')
        if phase=='final' and len(sys.argv)>1:
            prod=(Path(sys.argv[1])/'src/ops/qwen4_qsa/sparse_attention.cu').read_text(encoding='utf-8')
            merge=prod[prod.index('// Grid (heads, W, B)'):prod.index('int split_capacity(')]
            check(merge.replace('qsa_merge_partials','qsa_merge_partials_b').replace('merge_kernel','merge_kernel_b')
                  in files['arms.cuh'].decode(),'different production function')

def expected(phase):
    for h in (16,24):
        for w in ([1,2,4,8,16] if h==16 else [1,2,4]):
            for st in (0,1,2,3):
                if w==1 and st==1:continue
                yield h,w,1,8192,st
            for n in (512,2048,8192):yield h,w,4,n,2
            if phase in ('shortlist','final') and w==1:
                for n in (992,1024,1028,1056,1280,3072):yield h,w,1,n,0
            if w==1 and phase!='signed':
                for b in (2,4,8):yield h,w,b,8192,0
            if w==2:
                for b in (2,4,8):yield h,w,b,8192,1

def audit(phase,folder,writer):
    seed,ns,arms,ncases,_,rdc=PHASES[phase]
    name=folder.name
    label=phase+' '+name
    ok=int((folder/'test.rc').read_text())==0
    log=(folder/'test.log').read_text(encoding='utf-8')
    if not ok:
        check(phase=='ranges' and name=='RTX_3060' and 'FAIL invalid BF16' in log,'unexpected failure')
        print(label,'failed before measurement completed, omitted in full',file=sys.stderr)
        return
    need=list(expected(phase))
    check('FAIL' not in log and len(need)==ncases,label)
    audits=[tuple(map(int,m.groups())) for m in re.finditer(r'^PASS (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$',log,re.M)]
    check(len(audits)==ncases+16,label+' check count')
    check(sorted(a[:5] for a in audits if a[4]<4)==sorted(need),label+' timed shapes')
    check(Counter(a[4] for a in audits if a[4]>3)=={4:8,5:8},label+' empty and padded shapes')
    counts={a[:5]:a[5:] for a in audits}
    data=defaultdict(dict)
    with (folder/'run.csv').open(newline='') as f:
        reader=csv.DictReader(f)
        check(reader.fieldnames==('heads,w,batch,keys,style,cap,blocks,full,seed,sample,sms'.split(',')+
             [x+i for i in '12' for x in arms]),label+' csv header')
        for r in reader:
            h,w,b,n,st,cap,count,full,s,j,sms=map(int,list(r.values())[:11])
            shape=h,w,b,n,st
            check(s==seed and (cap,count)==counts.get(shape) and count>0 and full in (0,1),label+' shape')
            check(cap==(16 if st==3 else min((2*sms+b-1)//b,256,(n//4+8)//8)),label+' split capacity')
            tiles=(count+7)//8
            mint=1 if w<=2 or st==3 else max(4,w//2)
            splits=min(cap,(tiles+mint-1)//mint)
            used=math.ceil(tiles/math.ceil(tiles/splits))
            key=(*shape,sms,cap,count,splits,used,full)
            times=[(float(r[x+'1'])+float(r[x+'2']))/2 for x in arms]
            check(None not in r and all(math.isfinite(x) and x>0 for x in times),label+' times')
            check(j not in data[key],label+' duplicate')
            data[key][j]=times
    check(len(data)==2*ncases,label+' cells')
    summary=defaultdict(list)
    for k,samples in sorted(data.items()):
        check(set(samples)==set(range(ns)),label+' trial count')
        for ix,arm in enumerate(arms[1:],1):
            pairs=[(v[0],v[ix]) for v in samples.values()]
            before,after=map(median,zip(*pairs))
            ratio=median(a/b for a,b in pairs)
            writer.writerow([phase,name,*k,arm,ns,f'{before:.8f}',f'{after:.8f}',f'{ratio:.8f}',sum(a>b for a,b in pairs)])
            summary[k[-1],k[-3]>32,arm].append(ratio)
    for (full,long,arm),r in sorted(summary.items()):
        if phase=='final' or (not full and long):
            print(label,'both' if full else 'merge','>32' if long else '<=32',arm,
                  '%.5f min %.5f wins %d/%d >=5%% %d'%(geometric_mean(r),min(r),sum(v>1 for v in r),len(r),sum(v>=1.05 for v in r)),file=sys.stderr)

def main():
    sys.stdout.reconfigure(newline='')
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('phase,gpu,heads,width,batch,keys,style,sms,cap,blocks,splits,nonempty,full,arm,trials,before_us,after_us,ratio,wins'.split(','))
    for phase,(_,_,_,_,n,rdc) in PHASES.items():
        inspect(phase,rdc)
        paths=sorted((ROOT/'samples'/phase).glob('RTX_*'))
        check(len(paths)==n,phase+' board count')
        for p in paths:audit(phase,p,writer)

if __name__=='__main__':main()
