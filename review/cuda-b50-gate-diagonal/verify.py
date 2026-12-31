#!/usr/bin/env python3
"""Check both packages and all observations. Write one row per comparison to stdout."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median, geometric_mean
import csv
import json
import math
import re
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
DIGEST = '615b205db77dc3044e3c3bd5df0f7b136bfb977118ddddaa2e91bd817583220d'
HEAD = 'tokens,k,wk,cluster,flush,rival,sample,leg,arm,regs,local,smem,warps,us'
WIDTHS = (1024, 1536, 1984, 2048, 2080, 3072, 4096)
SCALAR = 'V'
RMMA = ''.join(chr(ord('a')+n) for n in range(20) if n not in (16,18))
STAGED = '0123456789'
MENU = RMMA + SCALAR + STAGED
WORK = {2:'arbitrary',4:'dyadic-menu',5:'qwen4-gate'}

def check(cond, why):
    if not cond:
        raise ValueError(why)

def inspect_kit(phase):
    path = ROOT/'kits'/(phase+'.tgz')
    with tarfile.open(path,'r:gz') as f:
        names = f.getnames()
        check(len(names)==len(set(names)), 'repeated kit member')
        def read(name):
            item = f.getmember(name)
            check(item.isfile(), 'non-file kit member')
            return f.extractfile(item).read()
        checked = {'files.sha256'}
        for line in read('files.sha256').decode().splitlines():
            sha, name = line.split('  ',1)
            check(sha256(read(name)).hexdigest()==sha and name not in checked, name)
            checked.add(name)
        check(checked==set(names), 'unlisted kit member')
        if phase=='proof':
            m = json.loads(read('manifest.json'))
            check((m['type'],m['dims'],m['sha256'],m['bytes'])==(0,[2048],DIGEST,8192),'wrong tensor pin')

def arms(phase,t,pattern):
    if phase=='screen':
        return 'OBCD' if t==1 else 'OBC' if t==2 else 'OB'
    return 'OZ' + (MENU if pattern==4 else 't')

def expected(phase):
    for t in range(1,5):
        if phase=='screen':
            for k in (1024,2048,3072,4096):
                yield (2,t,k)
        else:
            yield (5,t,2048)
            for k in WIDTHS:
                yield (2,t,k)
            for k in (1024,2048,4096):
                yield (4,t,k)

def audit(phase,d):
    gpu=d.name
    label=phase+'/'+gpu
    log=(d/'test.log').read_text(encoding='utf-8',errors='replace')
    check('FAIL' not in log and log.count('PASS oracle')==1 and log.count('PASS timed')==2,
          label+' failed or incomplete logs')
    if phase=='proof':
        check('verified gate.f32 8192 '+DIGEST in log,label+' missing public gate')
    passed=Counter((int(p),int(t),int(k),a) for t,k,p,a in re.findall(
        r'^OK T=(\d+) k=(\d+) p=(\d+) arms=([A-Za-z0-9]+)',log,re.M))
    need=Counter((p,t,k,arms(phase,t,p)) for p in range(4) for k in WIDTHS for t in range(1,5))
    for p,t,k in expected(phase):
        need[p,t,k,arms(phase,t,p)]+=2
    check(passed==need,label+' incomplete output checks '+str((need-passed).most_common(1)))
    checks=sum((len(a)-1)*n for (_,_,_,a),n in need.items())

    data=defaultdict(dict)
    with (d/'run.csv').open(newline='',encoding='utf-8') as f:
        rows=csv.DictReader(f)
        check(rows.fieldnames==(('pattern,' if phase=='proof' else '')+HEAD).split(','),label+' bad header')
        for r in rows:
            p,t,k=int(r.get('pattern',2)),int(r['tokens']),int(r['k'])
            flush,arm,j,leg=int(r['flush']),r['rival'],int(r['sample']),int(r['leg'])
            use_rival=(leg in (1,2))!=bool(j%2)
            us=float(r['us'])
            check(None not in r and r['wk']=='16' and r['cluster']=='1' and
                  r['arm']==(arm if use_rival else 'O') and math.isfinite(us) and us>0,
                  label+' bad arm, schedule or timing')
            key=(p,t,k,flush,arm,j)
            check(leg not in data[key],label+' duplicate leg')
            data[key][leg]=us
    check(data,label+' no observations')
    ns=max(idx[-1] for idx in data)+1
    check(3<=ns<=201 and ns%2==1,label+' invalid sample count')
    all_keys={(p,t,k,fl,arm,j) for p,t,k in expected(phase) for fl in (0,128)
              for arm in arms(phase,t,p)[1:] for j in range(ns)}
    check(set(data)==all_keys,label+' missing or extra samples')
    groups=defaultdict(list)
    for idx,by_leg in data.items():
        check(set(by_leg)=={0,1,2,3},label+' incomplete quartet')
        x=(by_leg[0]+by_leg[3])/2
        y=(by_leg[1]+by_leg[2])/2
        if idx[-1]%2:
            x,y=y,x
        groups[idx[:-1]].append((x,y,x/y))
    ratios={cell:median(s[2] for s in v) for cell,v in groups.items()}
    result=[]
    summary=defaultdict(list)
    for cell in sorted(groups):
        p,t,k,fl,arm=cell
        a,b,q=zip(*groups[cell])
        gain=ratios[cell]
        rivals={'O':1.}
        if phase=='proof':
            for other in arms(phase,t,p)[2:]:
                rivals[other]=ratios[p,t,k,fl,other]
        best=max(rivals,key=rivals.get)
        cache='rotating' if fl else 'warm'
        work=WORK[p]
        selected=(phase=='proof' and arm=='Z') or (phase=='screen' and arm==('C' if t<=2 else 'B'))
        adj=gain/rivals[best] if selected else None
        if selected:
            summary[work].append((adj,k,t,cache,best))
        result.append([phase,gpu,work,k,t,cache,arm,ns,int(selected),f'{median(a):.6f}',
                       f'{median(b):.6f}',f'{gain:.7f}',sum(x>1. for x in q),f'{min(q):.7f}',
                       best if selected else '',f'{adj:.7f}' if selected else ''])
    print(f'{label} {checks} output comparisons, {ns} samples per arm',file=sys.stderr)
    for work,cells in sorted(summary.items()):
        r=[v[0] for v in cells]
        worst,k,t,cache,best=min(cells)
        print(f'{label} {work} GM {geometric_mean(r):.5f}x, >=1.05x {sum(v>=1.05 for v in r)}/{len(r)}, '
              f'losses {sum(v<1 for v in r)}, worst {worst:.5f}x K={k} T={t} {cache} vs {best}',file=sys.stderr)
    return result

def check_fragments():
    """Exhaustively check physical lanes, valid K positions and output ownership."""
    for tokens in (1,2,3,4):
        pack=4 if tokens<=2 else 2
        for steps in range(32,129):
            written=Counter()
            for warp in range(16//pack):
                for lane in range(32):
                    group,quad=divmod(lane,4)
                    pair=2*quad
                    if group//2 != (pair%pack)//2:
                        continue
                    col=pair+group%2
                    item=col//pack
                    expected=warp*pack+group
                    check(group<pack and group==col%pack and item==pair//pack,'off-diagonal')
                    active=[]
                    for turn in range(8):
                        abase=warp*pack+turn*16
                        wstep,xstep=abase+group,abase+col%pack
                        if wstep<steps and item<tokens:
                            check(xstep==wstep,'misaligned K')
                            active.append(wstep)
                    if item<tokens:
                        check(active==list(range(expected,steps,16)),'K traversal')
                        written[expected,item]+=1
            check(written==Counter((j,t) for j in range(16) for t in range(tokens)),
                  'duplicate or missing shared-memory cell')


def main():
    check_fragments()
    all_rows=[]
    for phase in ('screen','proof'):
        inspect_kit(phase)
        dirs=sorted((ROOT/'samples'/phase).glob('RTX_*'))
        check(dirs,phase+' has no samples')
        for d in dirs:
            all_rows.extend(audit(phase,d))
    sys.stdout.reconfigure(newline='')
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('phase,gpu,workload,k,t,cache,arm,samples,selected,before_us,after_us,paired_speedup,'
                 'wins,worst_sample_speedup,best_control,vs_best'.split(','))
    out.writerows(all_rows)
if __name__=='__main__':
    main()
