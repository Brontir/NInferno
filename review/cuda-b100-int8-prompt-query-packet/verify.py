"""Verify every expected row and byte-check marker. Report paired medians."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
import tarfile
from collections import defaultdict

root=Path(__file__).parent
records=json.loads((root/'runs.json').read_text())
widths={'pilot':[17,64,256,1024,4096],
        'query':[17,64,257,513,1536,4096],
        'proof':[4,17,64,127,256,257,384,512,1024,2048,4096]}
pairs=[(16,2),(24,4),(8,2),(16,4)]

def check(ok,*why):
    if not ok: raise ValueError(why)

for kit in widths:
    with tarfile.open(root/'kits'/(kit+'.tgz'))as f:
        for ln in f.extractfile('files.sha256').read().decode().splitlines():
            sig,name=ln.split(maxsplit=1)
            check(sig==hashlib.sha256(f.extractfile(name).read()).hexdigest(),kit,name)

out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('kit gpu nvcc seed cycles hq hkv tokens prior mode swept half_slots at_once kind arm before_us after_us gain_pct trial_pct positive'.split())
for kit,gpu,n,seed,nvcc in records:
    folder=root/'samples'/kit/gpu
    log=(folder/'test.log').read_text(encoding='utf-8')
    final=kit=='proof'
    arms=['A','B','C'] if final else ['A','B','C','D']
    bs=32 if final else 18 if kit=='query' else 16
    heads=pairs if final else pairs[:2]
    check('FAIL'not in log and ('BUILD cuda134'in log)==(nvcc=='13.4.59'),folder)
    check(f'samples={n} seed={seed}' in log and 'PASS 65536 raw BF16 queries and half scales' in log,folder)
    for h,k in heads:
        msg=f'PASS {h}/{k} heads, {bs} shapes, {bs*(len(arms)-1)} byte comparisons of all outputs and guard words'
        check(log.count(msg)==1,folder,msg)
    cases={}
    for h,k in heads:
        index=0
        for t in widths[kit]:
            for prior in (0,8192):
                cases[h,k,t,prior,(index+t)%2]={}
                index+=1
    meta={}
    for row in csv.DictReader((folder/'run.csv').open()):
        h,k,t,keys,mode,i,s,a,b=map(int,(row[key]for key in 'hq hkv w keys mode sample swept half_slots at_once'.split()))
        key=h,k,t,keys-t,mode
        arm=row['arm']
        check(arm in arms and key in cases and 0<=i<n and int(row['seed'])==seed,key,row)
        check(0<=s<=t and a>=0 and ((s<t)==(b>0)),key,row)
        check(meta.setdefault(key,(s,a,b))==(s,a,b),key,row)
        check(int(row['nodes'])==(4 if keys<=4096 else 2),key,row)
        step=cases[key].setdefault(i,{})
        x,y=float(row['first']),float(row['last'])
        check(arm not in step and x>0 and y>0 and math.isfinite(x+y),key,row)
        step[arm]=(x+y)/2
    for key,steps in sorted(cases.items()):
        h,k,t,prior,mode=key
        s,a,b=meta[key]
        kind='sweep'if s==t else 'parallel'if s==0 else 'mixed'
        check(len(steps)==n and all(set(step)==set(arms) for step in steps.values()),key)
        for arm in arms[1:]:
            sums=list(steps.values())
            gain=[v['A']/v[arm] for v in sums]
            trial=[min(v[j] for j in arms if j!=arm)/v[arm] for v in sums]
            us=lambda j: median(v[j]for v in sums)
            out.writerow([kit,gpu,nvcc,seed,n,*key,s,a,b,kind,arm,
                          f"{us('A'):.6f}",f"{us(arm):.6f}",f"{100*(median(gain)-1):.6f}",
                          f"{100*(median(trial)-1):.6f}",sum(x>1 for x in gain)])
