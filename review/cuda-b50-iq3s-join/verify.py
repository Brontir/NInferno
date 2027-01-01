"""Reproduce the tables from unrounded ABBA samples and require complete cells."""
from pathlib import Path
import math,sys,io,csv,hashlib,tarfile,re,json
from statistics import median, geometric_mean as gm
from collections import defaultdict, Counter
report=sys.stdout
sys.stdout=sys.stderr
root=Path(__file__).resolve().parent
def table(file,columns,rows):
    b=io.StringIO()
    out=csv.writer(b,lineterminator='\n')
    out.writerow(columns.split())
    out.writerows(rows)
    raw=b.getvalue().encode('utf-8')
    path=root/file
    if '--write'in sys.argv:path.write_bytes(raw)
    else:assert raw==path.read_bytes(),file
    print(file,len(rows))
def lines(path):
    with open(path,encoding='utf8')as f:yield from csv.DictReader(f)
def kit(name):
    with tarfile.open(root/'kits'/(name+'.tgz'))as tf:
        f={m.name:tf.extractfile(m).read()for m in tf if m.isfile()}
    for key in ['files.sha256','production.sha256']:
        expected=dict((s[66:],s[:64])for s in f[key].decode().splitlines())
        actual={k:hashlib.sha256(v).hexdigest()for k,v in f.items()if (k!='files.sha256'if key=='files.sha256'else k.startswith(('include/','src/')))}
        assert expected==actual,(name,key,expected.keys()^actual.keys())
    unit='src/ops/moe/moe_gemm_ggml_iq3s.cu'
    prefix=f[('new/'if name=='hold'else '')+unit].decode().split('using SignedIq3S =')[0]
    assert f['decoder.cuh'].decode()==prefix+'}  // anonymous namespace\n}  // namespace ninferno::ops::detail::moe\n'
    manifest=json.loads(f['q4/manifest.json'])
    for side in ['gate','up']:
        data=manifest['files'][side+'.bin']
        assert data['type']==21 and data['dims']==[2048,512,256] and data['bytes']==115343360
        assert data['tensor']==f"blk.{23 if name=='hold' else 8}.ffn_{side}_exps.weight"
    return f
seeds={'first':59311,'joined':59379,'reverse':59411,'hold':59473}
arms={'first':'PSHFTBJ','joined':'BPDUCLRXQVM','reverse':'ULXGKYRTZO','hold':'UPLX'}
kits={k:kit(k)for k in arms}
assert len({k['production.sha256']for k in kits.values()})==1
source=(root/'audit'/'moe_gemm_ggml_iq3s.cu').read_text()
old=kits['hold']['new/src/ops/moe/moe_gemm_ggml_iq3s.cu'].decode()
start='void launch_gemm_ggml_iq3s('
prefix=source.split(start)[0].replace('#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89\n','').replace('#endif\n','')
assert prefix==old.split(start)[0]
assert '(args.w.k == 2 * round || args.w.k == 3 * round)' in source
for arch in [86,89]:
    p=root/'audit'/f'a{arch}.csv'
    if arch==89 and not p.exists():continue
    data=list(lines(p))
    before=[r for r in data if r['old_bytes']]
    assert len(before)==82 and all(r['old_sha256']==r['new_sha256'] for r in before)
    if arch==86:
        assert len(data)==84
        assert all('JoinedIq3S'in r['kernel'] for r in data if not r['old_bytes'])
        assert sum(int(r['new_bytes']) for r in data if not r['old_bytes'])==33920
        hits=[r for r in data if r['probe_sha256']]
        assert len(hits)==4 and all(r['probe_sha256']==r['new_sha256']for r in hits)
    else:assert len(data)==82
    print('SM',arch,'retained',len(before),'added',len(data)-len(before))
widths=(1,3,4,8,16,32)
full=(1,2,3,4,6,8,12,16,24,32,48,64)
def axis(name):
    for w in (full if name=='hold' else widths):
        for m in ['scatter','model' if name=='hold' else 'skew48','repeat']:
            for a in arms[name]:yield (2048,w,m,a)
        if name=='hold':yield(2048,w,'table','U')
    if name=='hold':
        for k in (1024,2816,3072,4096):
            for w in widths:yield(k,w,'model','U')
def ns(x):return f'{x:.8f}'
groups=defaultdict(list)
records=[];results=defaultdict(dict);checks=Counter();seen=Counter()
for file in sorted((root/'raw').glob('*/*/run.csv')):
    name,gpu=file.parent.parent.name,file.parent.name
    assert (file.parent/'test.rc').read_text().strip()=='0'
    assert '12.8.93' in (file.parent/'version.log').read_text()
    log=(file.parent/'test.log').read_text(encoding='utf8')
    assert log.rstrip().endswith('PASS iq3s hold'if name=='hold'else 'PASS iq3s')
    assert not re.search(r'MISMATCH|FAIL|mismatches=[1-9]',log)
    if name=='hold':
        assert 'cases=96 checks=384 mismatches=0'in log and log.count('cases=48 checks=48 mismatches=0')==4
        assert log.count('full-bank gathers')==5
    else:
        assert 'PASS 262144 selector combinations'in log
        assert f'cases=48 checks={48*len(arms[name])} mismatches=0'in log
        if name in ('joined','reverse'):assert '16777216 full-bank gathers'in log
    seen[name]+=1
    checks[name]+=sum(map(int,re.findall(r'cases=\d+ checks=(\d+) mismatches=0',log)))
    by=defaultdict(list)
    for r in lines(file):
        k,f,t,hot,warm,seed,sk,jobs,nodes=map(int,[r[z]for z in 'h f t hot warm seed skew jobs nodes'.split()])
        assert r['base']=='A' and not warm and r['stage']=='0' and r['fmt']=='21'
        assert (r['real'],f)==(('1',512) if k==2048 else ('0',256)) and seed==seeds[name]
        assert r['bank'] in ('q4','table') and (hot,sk) in ((0,-1),(0,48),(1,0),(0,0))
        assert 1<=jobs<=min(8*t,256+max(0,(8*t-256)//8)) and nodes>=1
        m='table'if r['bank']=='table' else 'repeat'if hot else 'model'if sk==-1 else 'skew48'if sk else 'scatter'
        a,b,c,z=map(float,[r[s]for s in 'a1_us b1_us b2_us a2_us'.split()])
        assert all(v>0 and math.isfinite(v)for v in [a,b,c,z])
        by[k,t,m,r['arm']].append((int(r['sample']),(a+z)/2,(b+c)/2,(a+z)/(b+c),jobs,nodes))
    assert set(by)==set(axis(name)),(file,set(by)^set(axis(name)))
    for (k,t,m,arm),v in sorted(by.items()):
        assert sorted(u[0]for u in v)==list(range(13 if name=='hold'else 7))
        assert len(set(u[4:]for u in v))==1
        a,b,s=(median(u[i]for u in v)for i in [1,2,3])
        records.append((name,gpu,k,t,m,arm,len(v),*v[0][4:],ns(a),ns(b),ns(s),sum(u[3]>1 for u in v)))
        results[name,gpu,k,t,m][arm]=s
        tags={'all',f'K{k}'}
        if k==2048:
            tags.add(m)
            if m!='table':
                tags.add('direct')
                if t in (3,4):tags.add('T3-T4')
        if k in (2048,3072,4096):tags.add('before-narrowing')
        if k in (2048,3072):tags.add('in-scope')
        for tag in tags:
            for g in (gpu,'all'):groups[name,g,arm,tag].append(s)
assert (seen['first'],seen['joined'],seen['reverse'])==(4,3,5),seen
table('cells.csv','study gpu k t distribution arm samples jobs nodes old_us candidate_us paired_ratio paired_wins',records)
controls=[]
for (name,gpu,k,t,m),values in sorted(results.items()):
    if 'U' not in values or len(values)<2:continue
    best=max((1,'A'),*((v,z)for z,v in values.items()if z!='U'))
    factor=values['U']/best[0]
    controls.append((name,gpu,k,t,m,best[1],ns(best[0]),ns(values['U']),ns(factor)))
    for g in (gpu,'all'):groups[name,g,'U','vs-fastest-control'].append(factor)
table('controls.csv','study gpu k t distribution best_control baseline_over_control baseline_over_U U_vs_control',controls)
summary=[]
for key,v in sorted(groups.items()):
    summary.append((*key,len(v),ns(gm(v)),ns(min(v)),ns(max(v)),sum(r>1.0 for r in v),sum(r>=1.05 for r in v)))
table('summary.csv','study gpu arm group cells geomean min max faster at_least_5pct',summary)
print('runs',dict(seen),'output checks',dict(checks))
check=[]
stability=defaultdict(list)
for file in sorted((root/'raw'/'hold').glob('*/run.csv')):
    gpu=file.parent.name
    by=defaultdict(list)
    for r in lines(file):
        if r['arm']!='U' or r['real']!='1' or r['bank']=='table':continue
        mode='model'if r['skew']=='-1'else 'repeat'if r['hot']=='1'else 'scatter'
        a,b,c,z=map(float,[r[s]for s in 'a1_us b1_us b2_us a2_us'.split()])
        by[mode,int(r['t'])].append(((a+z)/2,(b+c)/2,(a+z)/(b+c),max(a/z,z/a,b/c,c/b)<=1.02))
    for (m,t),v in sorted(by.items()):
        r=[p[2]for p in v if p[3]]
        before=[p[0]for p in v]
        main=median(p[2]for p in v)
        diag=median(r) if r else None
        check.append([gpu,m,t,len(v),len(r),ns(min(before)),ns(max(before)),ns(max(before)/min(before)),ns(main),ns(diag)if diag else ''])
        if r:
            stability[gpu].append(diag)
            stability['all'].append(diag)
for g,v in sorted(stability.items()):
    print(g,'sensitivity cells',len(v),ns(gm(v)),'at least 5%',sum(x>=1.05 for x in v),'min',ns(min(v)))
table('drift.csv','gpu distribution t quartets within_2pct_pairs min_A_us max_A_us max_over_min ratio_all ratio_sensitivity',check)


assert sorted(q.name for q in (root/'raw/hold').iterdir()if q.is_dir())==['RTX_3070', 'RTX_3080', 'RTX_3090']
assert seen['hold']==3
assert sum(all(gm(groups['hold',g,'U',j])>=1.05 for j in ('model','direct')) for g in ['RTX_3070', 'RTX_3080', 'RTX_3090'])>=2

sys.stdout=report
report.buffer.write((root/'cells.csv').read_bytes())
