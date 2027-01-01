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
    m=json.loads(f['down/manifest.json'])
    tensor=m['files']['down.bin']
    assert m['top_k']==8 and tensor['type']==16 and tensor['dims']==[512,2048,256] and tensor['bytes']==69206016
    assert tensor['tensor']==f"blk.{8 if name=='first' else 6}.ffn_down_exps.weight"
    return f
tags={'first':('BWPNFHDGS','BNFHDGS',60921,7),'hold':('BWPFGS','BFGS',60977,11)}
first,hold=kit('first'),kit('hold')
op='src/ops/moe/'
cu=op+'moe_gemm_ggml_iq2xxs.cu'
helper=op+'moe_iq_short_down.cuh'
assert hold['before/'+cu]==first[cu] and hold[helper]==first['controls/iq_short.cuh']
guard=hold[cu].split(b'namespace ninferno::ops::detail::moe {\n\n')[1].split(b'void launch_gemm_ggml_iq2xxs')[0]
assert len(guard)>2000 and guard in hold['candidate.cuh']
for n in first:
    if n.startswith(('src/','include/')) and n!=cu:assert hold[n]==first[n]
for arch in [86,120]:
    p=root/'audit'/f'obj{arch}.csv'
    data=list(lines(p))
    before=[r for r in data if r['old_bytes']]
    assert len(before)==80 and all(r['old_bytes']==r['new_bytes'] for r in before)
    assert len(data)==84
    proof=[r for r in data if r['probe_sha256']]
    assert len(proof)==8
    if arch==86:
        assert all(r['old_sha256']==r['new_sha256']for r in before)
        assert all(r['probe_sha256']==r['new_sha256']for r in proof)
    print('SM',arch,'retained',len(before),'added',len(data)-len(before),'instruction bytes',sum(int(r['new_bytes']) for r in data if not r['old_bytes']))
    p=root/'audit'/f'stack{arch}.csv'
    if p.exists():
        links=list(lines(p));assert len(links)==84 and all(r['old_sha256']==r['new_sha256']for r in links)
for f,rows,symbols in [('before120.csv',160,80),('diff120.csv',12,8),('diff86.csv',0,0)]:
    data=list(lines(root/'audit'/f));assert len(data)==rows and len({r['symbol']for r in data})==symbols
    for r in data:
        x,y=r['production'],r['probe']
        def normalize(t):
            op,k,b=re.search(r'(LDCU?\.64) [^,]*, c\[0x4\]\[(0x\w+)\].*?0x(\w{8})',t).groups()
            assert int(b,16)==0x01000000+int(k,16)*(0x20 if op.startswith('LDCU')else 0x40)
            return t.replace('['+k+']','[offset]').replace('0x'+b,'0x........')
        assert normalize(x)==normalize(y)
widths=(1,3,4,8,16,32)
full=(1,2,3,4,5,6,8,12,16,24,32,48,64)
def axis(name):
    for w in (full if name=='hold' else widths):
        for m in (['scatter','skew48','repeat','warm','moved'] if name=='hold' else ['scatter','skew48','repeat']):
            for st in (2,3):
                for a in tags[name][st-2]:yield (st,w,m,a)
def ns(x):return f'{x:.8f}'
groups=defaultdict(list)
records=[];results=defaultdict(dict);checks=Counter();seen=Counter();drift=[]
for file in sorted((root/'raw').glob('*/*/run.csv')):
    name,gpu=file.parent.parent.name,file.parent.name
    assert (file.parent/'test.rc').read_text().strip()=='0'
    log=(file.parent/'test.log').read_text(encoding='utf8')
    assert log.rstrip().endswith('PASS IQ2_XXS')
    assert not re.search(r'MISMATCH|FAIL|mismatches=[1-9]',log)
    assert log.count('PASS 1048576 selector combinations')==2
    assert ('gapped=1 pdl=1' if gpu.startswith('RTX_5') else 'gapped=1 pdl=0') in log
    cases=len(full if name=='hold'else widths)*8
    for arms in tags[name][:2]:
        assert f'cases={cases} checks={cases*len(arms)} mismatches=0'in log
    if name=='hold':assert log.count('PASS 34 refused shapes')==2
    seen[name]+=1
    checks[name]+=sum(map(int,re.findall(r'cases=\d+ checks=(\d+) mismatches=0',log)))
    by=defaultdict(list)
    for r in lines(file):
        k,f,t,hot,warm,seed,sk,jobs,nodes,st=map(int,[r[z]for z in 'h f t hot warm seed skew jobs nodes stage'.split()])
        assert (r['real'],r['fmt'],r['base'],k,f,seed)==('1','0','A',512,2048,tags[name][2])
        m='moved' if r['bank']=='moved' else 'warm' if warm else 'repeat' if hot else 'skew48' if sk else 'scatter'
        assert (sk,hot,warm)==(48*int(m in ('moved','skew48')),int(m in ('repeat','warm')),int(m=='warm'))
        row=tuple(float(r[x+'_us'])for x in ('a1','b1','b2','a2'))
        assert all(math.isfinite(x)and x>0 for x in row) and 1<=nodes<=32 and t<=jobs<=8*t
        by[st,t,m,r['arm']].append((int(r['sample']),jobs,nodes,*row))
    assert set(by)==set(axis(name)),(file,set(axis(name))^set(by))
    for (st,t,m,arm),rr in sorted(by.items()):
        stage='W4x1'if st==2 else 'W1x4'
        n=tags[name][3]
        assert [x[0]for x in rr]==list(range(n))and len(set(x[1:3]for x in rr))==1
        a1,b1,b2,a2=[list(x)for x in zip(*(y[3:]for y in rr))]
        av=[(p+q)/2 for p,q in zip(a1,a2)]
        bv=[(p+q)/2 for p,q in zip(b1,b2)]
        ratio=[p/q for p,q in zip(av,bv)]
        s=median(ratio)
        wins=sum(x>1 for x in ratio)
        records.append((name,gpu,stage,t,m,arm,n,*rr[0][1:3],ns(median(av)),ns(median(bv)),ns(s),wins))
        results[name,gpu,stage,t,m][arm]=s
        subsets={'all',m}
        if m!='moved':subsets.add('direct')
        if m not in ('moved','warm'):
            subsets.add('rotating')
            if t in (3,4):subsets.add('T3-T4')
        if arm=='S':
            fwd=median(ratio[0::2]);rev=median(ratio[1::2])
            drift.append((name,gpu,stage,t,m,ns(fwd),ns(rev),ns(abs(fwd/rev-1)),ns(max(av)/min(av))))
        for tag in subsets:
            for g in (gpu,'all'):groups[name,g,stage,arm,tag].append(s)
assert seen==Counter(first=4,hold=4) and checks==Counter(first=5312,hold=9200)
profiles=list(lines(root/'audit'/'layers.csv'))
assert len(profiles)==80 and Counter(x['file'] for x in profiles if x['down_type']=='16')==Counter({'UD-IQ1_S':32,'UD-IQ1_M':8})
print('Suites',dict(seen),'output checks',dict(checks))
table('cells.csv','study gpu schedule t distribution arm samples jobs nodes old_us candidate_us paired_ratio paired_wins',records)
controls=[]
for (name,gpu,stage,t,m),values in sorted(results.items()):
    x=values['S']
    best=max((1,'A'),*((v,z)for z,v in values.items()if z!='S'))
    tr=max((1,'A'),*((v,z)for z,v in values.items()if z in 'BWP'))
    controls.append((name,gpu,stage,t,m,best[1],ns(best[0]),ns(x),ns(x/best[0]),tr[1],ns(x/tr[0])))
    for g in (gpu,'all'):
        groups[name,g,stage,'S','vs-fastest-control'].append(x/best[0])
        groups[name,g,stage,'S','vs-transfers'].append(x/tr[0])
timings={(n,g,t,m,k):(float(a),float(b))for n,g,k,t,m,x,r,j,v,a,b,_,_ in records if x=='S'}
cross=[]
for n,g,t,m in sorted(set(k[:4] for k in timings)):
    a,b=timings[n,g,t,m,'W4x1']
    c,d=timings[n,g,t,m,'W1x4']
    reference=min(a,c)
    cross.append((n,g,t,m,ns(a),ns(c),ns(b),ns(d),ns(reference/b),ns(reference/d)))
    for k,rel in [('W4x1',reference/b),('W1x4',reference/d)]:
        for i in [g,'all']:groups[n,i,k,'S','vs-fastest-stock-other-order'].append(rel)
table('cross-order.csv','study gpu t distribution old_W4x1_us old_W1x4_us new_W4x1_us new_W1x4_us old_min_vs_W4x1 old_min_vs_W1x4',cross)
table('controls.csv','study gpu schedule t distribution best_control A_over_best A_over_S S_vs_best best_transfer S_vs_transfer',controls)
table('drift.csv','study gpu schedule t distribution ABBA BAAB order_gap old_max_min',drift)
rows=[]
for (name,gpu,stage,arm,tag),v in sorted(groups.items()):
    rows.append((name,gpu,stage,arm,tag,len(v),ns(gm(v)),ns(min(v)),ns(max(v)),sum(x>1 for x in v),sum(x>=1.05 for x in v),sum(x>=1.10 for x in v)))
table('summary.csv','study gpu schedule arm scope cells geomean min max faster ge105 ge110',rows)


sys.stdout.buffer.write((root/"cells.csv").read_bytes())
