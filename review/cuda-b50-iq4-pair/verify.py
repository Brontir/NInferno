"""Validate raw IQ4_NL measurements with only the Python 3.10+ standard library."""
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
import tarfile

root = Path(__file__).resolve().parent
models = {
    'gemma': (704,2816,'bf4b55b8f614c95c9a9ec261ad5409349734be80e4b4e550184c73ec27c89421'),
    'ink': (1152,2304,'d43c06037439696bfdc8048356bb4db0702194ff83baac8831eee36a4a3d0ba6'),
    'nemo': (1856,2688,'995a34d9692ff94e424bca21a997117fc29c76085c9f711f196b8726158819b1'),
}
variants = {
    'pilot': (60203,5,'BDEFGHIJLMPW',[(8,96),(4,48),(2,24)],2),
    'pair': (59207,7,'BDEFGHIJKLPW',[(8,40),(4,48),(2,24)],3),
    'proof': (49531,9,'BEPW',[(9,36),(8,32),(2,8),(2,8)]*3,5),
}

def require(condition, msg):
    if not condition:
        raise ValueError(msg)

def bundle(tag):
    with tarfile.open(root/'kits'/(tag+'.tgz')) as tar:
        require(all(m.isfile() and m.size<2000000 for m in tar),tag)
        def get(name):
            return tar.extractfile(name).read()
        files = set()
        for line in get('files.sha256').decode().splitlines():
            digest,name = line.split(None,1)
            require(name not in files and hashlib.sha256(get(name)).hexdigest()==digest, name)
            files.add(name)
        require(files | {'files.sha256'} == set(tar.getnames()), tag)
        if tag=='proof':
            src = get('src/ops/moe/moe_w4a8_ggml32.cu').decode()
            arm = get('arms.cuh').decode()
            ident = src[src.index('namespace {'):src.index('bool launch_moe_w4a8_ggml32')]
            guard = src[src.index('        if constexpr (NINFERNO_BUILD_ARCH'):src.index('        moe_w4a8_launch_codec<generic::W4a8Ggml32<generic::Ggml32::IQ4_NL>')]
            require(ident in arm and guard in arm, 'launcher mismatch')
        expected=[]
        for model in models if tag=='proof' else ['gemma']:
            h,f,digest = models[model]
            spec = json.loads(get((model+'/' if tag=='proof' else '')+'manifest.json'))['files']['down.bin']
            require(spec['dims']==[h,f,128] and spec['sha256']==digest and spec['type']==20,model)
            require(spec['bytes']==h//32*f*128*18,model)
            expected.append('verified down.bin %d %s'%(spec['bytes'],digest))
        return expected

def summarize(tag,folder,digests):
    seed,n,arms,expected,_=variants[tag]
    log = (folder/'test.log').read_text(encoding='utf-8')
    counts=[tuple(map(int,m)) for m in re.findall(r'cases=(\d+) checks=(\d+) mismatches=(\d+)',log)]
    require(counts==[(a,b,0) for a,b in expected],folder)
    require(all(x in log for x in digests), 'download checks')
    trials=defaultdict(lambda:defaultdict(dict))
    shapes=set()
    for model in models if tag=='proof' else ['gemma']:
        h,f,_=models[model]
        timings=({0:[1024,2048],1:[704,1024,1280,1536,2048,3072,4096,8192],2:[1024,2048]}
                 if tag=='proof' else {1:[1280,2048,4096,8192],2:[2048,4096]})
        shapes.update((h,f,sk,t) for sk,sizes in timings.items() for t in sizes)
    jobs={}
    with (folder/'run.csv').open(newline='') as stream:
        for r in csv.DictReader(stream):
            require(all(r[k]=='0' for k in ('fmt','layout','act')) and r['real']=='1' and int(r['seed'])==seed,folder)
            key=tuple(int(r[k]) for k in ('h','f','skew','t'))
            require(jobs.setdefault(key,r['jobs'])==r['jobs'] and int(jobs[key])>0,key)
            row=trials[key][r['arm']]
            i=int(r['sample'])
            require(i not in row,key)
            times=[float(r[k]) for k in ('a1_us','b1_us','b2_us','a2_us')]
            require(all(math.isfinite(x) and x>0 for x in times), key)
            a,b,c,d=times
            row[i]=((a+d)/2,(b+c)/2)
    require(set(trials)==shapes,folder)
    for k,data in sorted(trials.items()):
        require(set(data)==set(arms) and all(set(x)==set(range(n)) for x in data.values()),k)
        ratios={'A':1.}
        for name,rows in data.items():
            ratios[name]=median(a/b for a,b in rows.values())
        best=max('ABPW',key=ratios.get)
        for name,rows in sorted(data.items()):
            before,after=map(median,zip(*rows.values()))
            yield [tag,folder.name,*k,jobs[k],name,n,best,*('%.7f'%x for x in
                   (before,after,ratios[name],ratios[name]/ratios[best])),sum(a>b for a,b in rows.values())]

result=io.StringIO(newline='')
out=csv.writer(result,lineterminator='\n')
out.writerow('phase,gpu,k,rows,skew,t,jobs,arm,n,best,old_us,trial_us,paired_x,vs_best,wins'.split(','))
for tag in variants:
    digests=bundle(tag)
    runs=sorted((root/'samples'/tag).glob('RTX_*'))
    require(len(runs)==variants[tag][-1],tag)
    for folder in runs:
        out.writerows(summarize(tag,folder,digests))
sys.stdout.buffer.write(result.getvalue().encode())
