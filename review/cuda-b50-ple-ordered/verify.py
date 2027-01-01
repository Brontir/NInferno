"""Verify the CUDA graph timing sweeps. Run with Python 3.10+ without -O."""
import csv
import hashlib
import io
import math
from pathlib import Path
import statistics
import sys
import tarfile
from collections import defaultdict

root=Path(__file__).resolve().parent
plans={'pilot':(5,3,9,36),'ordered':(4,3,13,64),'rom':(6,2,9,36),'stable':(4,3,15,64),'rotate':(4,3,11,20),'check':(4,3,15,64),'fresh':(4,3,11,20)}
data=io.StringIO()
out=csv.writer(data,lineterminator='\n')
out.writerow('experiment gpu compiler h tokens batch path selected trials deployed_us candidate_us paired_median min_trial wins versus_alternatives order_gap regs_a regs_b ctas_a ctas_b'.split())
for experiment,(arms,pick,ntrials,expected) in plans.items():
    archive=root/'kits'/(experiment+'.tgz')
    with tarfile.open(archive) as tf:
        f={m.name:tf.extractfile(m).read() for m in tf if m.isfile()}
    assert set(f)=={'post.cuh','bench.cu','run.sh','files.sha256'}
    assert {k:hashlib.sha256(v).hexdigest() for k,v in f.items() if k!='files.sha256'}==dict((x[66:],x[:64]) for x in f['files.sha256'].decode().splitlines())
    assert b'mismatch at' in f['bench.cu'] and b'-DNDEBUG' not in f['run.sh']
    if experiment in ('check','fresh'):
        assert f['bench.cu'].count(b'cudaStreamSynchronize(nullptr)')==3
        assert b'!eq(ws,scratch0)' in f['bench.cu']
        with tarfile.open(root/'kits'/'stable.tgz')as a:
            assert f['post.cuh']==a.extractfile('post.cuh').read()
    dirs=sorted((root/'raw'/experiment).glob('*'))
    assert len(dirs)>=2,experiment
    for d in dirs:
        gpu,compiler=d.name.split('__')
        assert (d/'test.rc').read_text().strip()=='0'
        txt=(d/'test.log').read_text(encoding='utf-8')
        assert ('PASS NVIDIA GeForce '+gpu.replace('_',' ')) in txt
        assert compiler in (txt+(d/'version.log').read_text())
        if experiment in ('rotate','fresh'):
            checks=[s.split()for s in txt.splitlines() if s.startswith('cache ')]
            assert len(checks)==expected and all(int(v[-1])>2*int(v[1]) for v in checks)
        groups=defaultdict(lambda:defaultdict(dict))
        hw={}
        with (d/'run.csv').open() as inp:
            for r in csv.DictReader(inp):
                h,t,b,s,a,k,j=map(int,(r[x] for x in 'H T B spec arm trial order'.split()))
                x,y=float(r['forward_us']),float(r['reverse_us'])
                assert 0<min(x,y)<=max(x,y)<100000 and a not in groups[h,t,b,s][k]
                groups[h,t,b,s][k][a]=(x,y,j)
                alloc=tuple(int(r[x])for x in ('regs','resident','grid'))
                assert min(alloc)>0 and hw.setdefault((h,t,b,s,a),alloc)==alloc
        assert len(groups)==expected
        for (h,t,b,s),trials in sorted(groups.items()):
            assert set(trials)==set(range(ntrials if h in (2048,2560) else 3))
            eligible=int(h in (2048,2560) and h*t*b<64*4096)
            v=[[]for _ in range(arms)]
            ratios=[]
            vs=[]
            order=[[],[]]
            for k,trial in sorted(trials.items()):
                assert sorted(trial)==list(range(arms))
                assert sorted(x[2] for x in trial.values())==list(range(arms))
                times=[sum(trial[a][:2])/2 for a in range(arms)]
                for seq,x in zip(v,times): seq.append(x)
                ratios.append(times[0]/times[pick])
                vs.append(min(x for a,x in enumerate(times) if a!=pick)/times[pick])
                for i in range(2): order[i].append(trial[0][i]/trial[pick][i])
            med=statistics.median
            vals=[med(v[0]),med(v[pick]),med(ratios),min(ratios)]
            out.writerow([experiment,gpu,compiler,h,t,b,('plain','chain','tree')[s],eligible,len(ratios),
                          *[f'{x:.8f}' for x in vals],sum(x>1 for x in ratios),f'{med(vs):.8f}',f'{(med(order[0])/med(order[1])-1):.8f}',
                          *[hw[h,t,b,s,a][0]for a in (0,pick)],*[hw[h,t,b,s,a][1]for a in (0,pick)]])
assert (root/'failed/test.rc').read_text().strip()=='3'
assert 'mismatch at 2048 127 1 0 0 3' in (root/'failed/test.log').read_text()
with tarfile.open(root/'kits'/'edges.tgz')as a:
    f={m.name:a.extractfile(m).read()for m in a if m.isfile()}
    assert {k:hashlib.sha256(v).hexdigest() for k,v in f.items() if k!='files.sha256'}==dict((x[66:],x[:64]) for x in f['files.sha256'].decode().splitlines())
    with tarfile.open(root/'kits'/'check.tgz')as src:
        assert f['post.cuh']==src.extractfile('post.cuh').read()
for gpu in ('RTX_3090','RTX_4090','RTX_5080'):
    d=root/'edges'/gpu
    assert (d/'test.rc').read_text().strip()=='0'
    assert 'PASS NVIDIA GeForce '+gpu.replace('_',' ') in (d/'test.log').read_text()
    expected=[]
    for h in (2048,2560):
        n=4095//(h//64)
        expected.extend([f'{h},{t},1,0,ok' for t in (n-1,n,n+1)])
        expected.extend([f'{h},{n//2},2,{s},ok' for s in (1,2)])
    assert (d/'run.csv').read_text().splitlines()[1:]==expected*24
sys.stdout.buffer.write(data.getvalue().encode())
