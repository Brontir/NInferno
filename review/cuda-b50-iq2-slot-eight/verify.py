"""Recompute both review tables from the raw paired measurements."""
import collections
import csv
import hashlib
import math
from pathlib import Path
import re
import statistics as st
import sys
import tarfile

root = Path(__file__).parent
widths = (5,6,7,8,12,16,24,32,48,64,80)
patterns = ('scatter','skew48','repeat')
arms = 'ACEG'
kits = {'qwen4':'confirm2.tgz','qwen36_mtp':'mtp2.tgz'}

def validate_kits():
    reference = {}
    for model,filename in kits.items():
        name = root / filename
        if not name.exists(): continue
        with tarfile.open(name) as a:
            for manifest in ('files.sha256','production.sha256'):
                for line in a.extractfile(manifest).read().decode().splitlines():
                    digest,p = line.split('  ',1)
                    actual = hashlib.sha256(a.extractfile(p).read()).hexdigest()
                    if digest != actual: raise ValueError((filename,p,'hash mismatch'))
                    if p.startswith(('src/','include/')) or p in ('main.cu','build.sh','trial.inc','run.sh'):
                        if reference.setdefault(p,actual)!=actual:raise ValueError((filename,p,'code differs'))

def read_run(file):
    model,card=file.parts[-3:-1]
    if model not in kits or not (root/kits[model]).is_file():raise ValueError(('archive missing',model))
    log=file.with_name('test.log').read_text()
    if 'PASS confirm' not in log:raise ValueError((model,card,'not complete'))
    checks=re.findall('cases=(\\d+) checks=(\\d+) mismatches=(\\d+)',log)
    if len(checks)!=11 or not all(c=='0' for _,_,c in checks) or ('88','352','0') not in checks:raise ValueError('check counts')
    if checks.count(('40','40','0'))!=4:raise ValueError('missing partial wave checks')
    launches=re.findall(r'^device=([^\n]+) sm=(\d+) arms=([A-Z]+) samples=(\d+)$',log,re.MULTILINE)
    assert len(launches)==len(checks)
    samples=int(launches[0][-1])
    assert samples>=5 and samples%2==1 and all(int(v[-1])==samples for v in launches)
    pdl_checks=re.findall(r'^gapped=1 pdl=(\d)$',log,re.MULTILINE)
    assert pdl_checks == [str(int(int(launches[0][1])>=90))]*5
    hist=re.findall(r'^T=(\d+) jobs=(\d+) hist ([\d ]+)$',log,re.MULTILINE)
    assert len(hist)==len(widths)*2*len(patterns)
    order={}
    for i,(t,jobs,bins) in enumerate(hist):
        v=list(map(int,bins.split()))
        assert len(v)==8 and sum(v)==int(jobs)and sum((j+1)*n for j,n in enumerate(v))==8*int(t)
        key=patterns[i//(2*len(widths))],int(t)
        assert order.setdefault(key,int(jobs))==int(jobs)
    groups=collections.defaultdict(list)
    metadata={}
    for r in csv.DictReader(file.open()):
        assert (r['fmt'],r['h'],r['f'],r['warm'],r['real'])==('3','2048','512','0','1')
        pattern={('0','0'):'scatter',('0','48'):'skew48',('1','0'):'repeat'}[r['hot'],r['skew']]
        t=int(r['t'])
        assert order[pattern,t]==int(r['jobs'])and t in widths
        m=(int(r['jobs']),int(r['nodes']),int(r['seed']))
        assert metadata.setdefault((pattern,t),m)==m
        grid_y=t*8 if t<=32 else t+256
        assert 1<=m[0]<=grid_y and 1<=m[1]<=32
        a=(float(r['a1_us'])+float(r['a2_us']))*.5
        b=(float(r['b1_us'])+float(r['b2_us']))*.5
        assert min(a,b)>0 and all(math.isfinite(x)for x in (a,b))
        if (r['base'],r['arm'])==('A','P'):
            control='A'
        elif r['base']=='P' and r['arm'] in ('C','E','G'):
            control=r['arm']
            a,b=b,a
        else: raise ValueError('unexpected pair')
        vals=groups[pattern,t,control]
        assert len(vals)==int(r['sample'])
        vals.append((a,b,a/b))
    if len(groups)!=len(widths)*len(patterns)*len(arms):raise ValueError((model,card,'missing cells'))
    for pattern in patterns:
        for t in widths:
            jobs,nodes,seed=metadata[pattern,t]
            for control in arms:
                vals=groups[pattern,t,control]
                if len(vals)!=samples:raise ValueError((model,card,pattern,t,control,'incomplete'))
                a,b,v=zip(*vals)
                p=st.quantiles(v,n=10,method='inclusive')
                yield (model,card,pattern,t,control,t*8 if t<=32 else t+256,jobs,nodes,len(a),
                       st.median(a),st.median(b),st.median(v),p[0],p[-1],sum(x>1 for x in v),seed)

def compute(summary):
    validate_kits()
    writer=csv.writer(sys.stdout,lineterminator='\n')
    results={}
    if not summary:
        writer.writerow(('model','card','pattern','T','control','grid_y','jobs','nodes','pairs','control_us','P_us','control_over_P','p10','p90','P_wins','seed'))
    for file in sorted((root/'raw').glob('*/*/run.csv')):
        for row in read_run(file):
            if not summary:
                writer.writerow([*row[:9],*['%.6f'%x for x in row[9:14]],*row[14:]])
            results[row[:5]]=row[11]
    if not results: raise ValueError('empty')
    if summary:
        writer.writerow(('model','card','pattern','band','cells','gm_A_over_P','min_A_over_P','P_over_5pct','gm_C_over_P','gm_E_over_P','gm_G_over_P','gm_best_of_ACEG_over_P','P_fastest'))
        for m,c,p in sorted(set(k[:3]for k in results)):
            for label,ts in [('T5-8',widths[:4]),('T12-32',widths[4:8]),('T48-80',widths[8:]),('all',widths)]:
                by_control=[[results[m,c,p,t,arm]for t in ts] for arm in arms]
                a=by_control[0]
                best=[min(v)for v in zip(*by_control)]
                gm=lambda data:'%.6f'%st.geometric_mean(data)
                writer.writerow([m,c,p,label,len(ts),gm(a),'%.6f'%min(a),sum(x>=1.05 for x in a),*map(gm,by_control[1:]),gm(best),sum(x>1 for x in best)])

if __name__=='__main__':compute('--summary' in sys.argv)
