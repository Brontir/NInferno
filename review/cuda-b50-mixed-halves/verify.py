"""Reproduce the public tables. Python 3.9+, no dependencies, no GPU or network."""
from pathlib import Path
import math,sys,io,csv,hashlib,tarfile,re,json
from statistics import median, geometric_mean as gm
from collections import defaultdict, Counter
root=Path(__file__).resolve().parent
from functools import partial
print=partial(print,file=sys.stderr)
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
        actual={k:hashlib.sha256(v).hexdigest()for k,v in f.items()if (k!='files.sha256'if key=='files.sha256'else k.startswith(('include/','src/','before/')))}
        assert expected==actual,(name,key,expected.keys()^actual.keys())
    for name2,code,size in [('gate',16,69206016),('up',17,77594624)]:
        data=json.loads(f[name2+'/manifest.json'])['files'][name2+'.bin']
        assert data['type']==code and data['dims']==[2048,512,256] and data['bytes']==size
        assert data['tensor']==f"blk.{23 if name=='hold' else 0}.ffn_{name2}_exps.weight"
    return f
seeds={'first':60131,'together':60189,'hold':60251}
arms={'first':'GUHSXBPDER','together':'HSXBPDERFMVN','hold':'GUHSXBPER'}
kits={k:kit(k)for k in arms}
a,b,h=[kits[k] for k in ('first','together','hold')]
op='src/ops/moe/'
cu=op+'moe_gemm_ggml_iq2xxs.cu'
header=op+'moe_step_tile.cuh'
assert a['production.sha256']==b['production.sha256']
for n in (cu,op+'moe_gemm_ggml_iq2xs.cu'):assert h['before/'+n]==a[n]
guard=h[cu].split(b'#if NINFERNO_BUILD_ARCH',1)[1].split(b'void launch_gemm_ggml_iq2xxs')[0]
assert len(guard)>500 and guard in h['candidate.cuh']
assert h['before/'+header]==a['before/'+header]
assert b'launch_step_half<' in h['candidate.cuh'] and b'step_tile_kernel' in h[header]
for arch in [86,120]:
    for tag,n in [('',80),('xs',83 if arch==86 else 81)]:
        p=root/'audit'/f'sass{arch}{tag}.csv'
        if arch==120 and not p.exists():continue
        data=list(lines(p))
        before=[r for r in data if r['old_bytes']]
        assert len(before)==n and all(r['old_sha256']==r['new_sha256'] for r in before)
        assert len(data)==n+2
        proof=[r for r in data if r['probe_sha256']]
        matches=sum(r['probe_sha256']==r['new_sha256']for r in proof)
        assert len(proof)==4 and matches==(0 if (arch,tag)==(120,'')else 4)
        print('Matching probe entries',matches,'of',len(proof))
        print('SM',arch,tag or 'xxs','retained',len(before),'added',len(data)-len(before),'instruction bytes',sum(int(r['new_bytes']) for r in data if not r['old_bytes']))
words=list(lines(root/'audit'/'offset.csv'))
assert len(words)==6 and len({r['symbol'] for r in words})==4
for r in words:
    x,y=r['production'],r['probe']
    assert 'LDC'in x and '[0x18]'in x and '[0x30]'in y
    assert x.replace('[0x18]','[0x30]').replace('0x01000600','0x01000c00').replace('0x01000300','0x01000600')==y
widths=(1,3,4,8,16,32)
full=(1,2,3,4,5,6,8,12,16,24,32,48,64)
def axis(name):
    for w in (full if name=='hold' else widths):
        for m in (['scatter','skew48','repeat','warm','moved'] if name=='hold' else ['scatter','skew48','repeat']):
            for a in arms[name]:yield (w,m,a)
def ns(x):return f'{x:.8f}'
groups=defaultdict(list)
records=[];results=defaultdict(dict);checks=Counter();seen=Counter();drift=[]
for file in sorted((root/'raw').glob('*/*/run.csv')):
    name,gpu=file.parent.parent.name,file.parent.name
    assert (file.parent/'test.rc').read_text().strip()=='0'
    assert '12.8.93' in (file.parent/'version.log').read_text()
    log=(file.parent/'test.log').read_text(encoding='utf8')
    assert log.rstrip().endswith('PASS mixed')
    assert not re.search(r'MISMATCH|FAIL|mismatches=[1-9]',log)
    if gpu=='RTX_5080':assert 'V13.4.59'in log and 'gapped=1 pdl=1'in log
    else:assert 'gapped=1 pdl=0'in log
    assert 'PASS 524288 IQ2_XXS selectors'in log
    cases=len(full if name=='hold'else widths)*8
    assert f'cases={cases} checks={2*cases*len(arms[name])} mismatches=0'in log
    if name=='hold':assert 'PASS 38 refused shapes'in log
    seen[name]+=1
    checks[name]+=sum(map(int,re.findall(r'cases=\d+ checks=(\d+) mismatches=0',log)))
    by=defaultdict(list)
    for r in lines(file):
        k,f,t,hot,warm,seed,sk,jobs,nodes=map(int,[r[z]for z in 'h f t hot warm seed skew jobs nodes'.split()])
        assert (r['real'],r['fmt'],r['stage'],r['base'],k,f,seed)==('1','0','4','A',2048,512,seeds[name])
        m='moved' if r['bank']=='moved' else 'warm' if warm else 'repeat' if hot else 'skew48' if sk else 'scatter'
        assert (sk,hot,warm)==(48*int(m in ('moved','skew48')),int(m in ('repeat','warm')),int(m=='warm'))
        row=tuple(float(r[q])for q in 'a1_us b1_us b2_us a2_us'.split())
        assert all(math.isfinite(x)and x>0 for x in row)and jobs>0 and nodes>0
        by[t,m,r['arm']].append((int(r['sample']),jobs,nodes,*row))
    assert set(by)==set(axis(name)),(file,set(axis(name))^set(by))
    for (t,m,arm),rr in sorted(by.items()):
        n=13 if name=='hold'else 7
        assert [x[0]for x in rr]==list(range(n))and len(set(x[1:3]for x in rr))==1
        a1,b1,b2,a2=[list(x)for x in zip(*(y[3:]for y in rr))]
        av=[(p+q)/2 for p,q in zip(a1,a2)]
        bv=[(p+q)/2 for p,q in zip(b1,b2)]
        ratio=[p/q for p,q in zip(av,bv)]
        s=median(ratio)
        wins=sum(x>1 for x in ratio)
        records.append((name,gpu,t,m,arm,n,*rr[0][1:3],ns(median(av)),ns(median(bv)),ns(s),wins))
        results[name,gpu,t,m][arm]=s
        tags={'all',m}
        if m!='moved':tags.add('direct')
        if m not in ('moved','warm'):
            tags.add('rotating')
            if t in (3,4):tags.add('T3-T4')
        if arm=='B':
            fwd=median(ratio[0::2]);rev=median(ratio[1::2])
            drift.append((name,gpu,t,m,ns(fwd),ns(rev),ns(abs(fwd/rev-1)),ns(max(av)/min(av))))
        for tag in tags:
            for g in (gpu,'all'):groups[name,g,arm,tag].append(s)
assert dict(seen)==dict(first=4,hold=4,together=4),seen
table('cells.csv','study gpu t distribution arm samples jobs nodes old_us candidate_us paired_ratio paired_wins',records)
controls=[]
for (name,gpu,t,m),values in sorted(results.items()):
    x=values['B']
    best=max((1,'A'),*((v,z)for z,v in values.items()if z!='B'))
    tr=max((1,'A'),*((values[z],z)for z in 'HSXPER'))
    controls.append((name,gpu,t,m,best[1],ns(best[0]),ns(x),ns(x/best[0]),tr[1],ns(x/tr[0])))
    for g in (gpu,'all'):
        groups[name,g,'B','vs-fastest-control'].append(x/best[0])
        groups[name,g,'B','vs-two-stage'].append(x/tr[0])
table('controls.csv','study gpu t distribution best_control A_over_best A_over_B B_vs_best best_transfer B_vs_two_stage',controls)
table('drift.csv','study gpu t distribution ABBA BAAB order_gap old_max_min',drift)
rows=[]
for (name,gpu,arm,tag),v in sorted(groups.items()):
    rows.append((name,gpu,arm,tag,len(v),ns(gm(v)),ns(min(v)),ns(max(v)),sum(x>1 for x in v),sum(x>=1.05 for x in v),sum(x>=1.10 for x in v)))
table('summary.csv','study gpu arm scope cells geomean min max faster ge105 ge110',rows)
print('runs',dict(seen),'output checks',sum(checks.values()),dict(checks))
for row in rows:
    if row[2]=='B' and (row[3]=='all' or row[0]=='hold'and row[1]=='all'):print(*row)

sys.stdout.buffer.write((root/"cells.csv").read_bytes())
