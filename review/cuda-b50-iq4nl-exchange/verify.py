"""Reproduce the included tables. Python 3.9+ only, no GPU or network."""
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
    m=json.loads(f['gemma/manifest.json'])
    tensor=m['files']['down.bin']
    assert m['top_k']==8 and tensor['type']==20 and tensor['dims']==[704,2816,128] and tensor['bytes']==142737408
    assert tensor['tensor']==f"blk.{22 if name in ('hold','release') else 0}.ffn_down_exps.weight"
    return f
tags={'first':('WPBLMNRSTUVXY',61037,7),'ring':('WMRTUXCDEFGHIJKQZ',61057,7),'hold':('WMRTUXQZ',61081,11),'release':('WMRTUXQZ',61129,11)}
widths=(1,3,4,8,16,32)
full=(1,2,3,4,5,6,8,12,16,24,32,48,64)
first,ring,hold,release=map(kit,tags)
cu='src/ops/moe/moe_gemm_ggml_iq4nl.cu'
assert first[cu]==ring[cu]==hold['before/'+cu]
guard=hold[cu].split(b'namespace ninferno::ops::detail::moe {\n')[1].split(b'void launch_gemm_ggml_iq4nl')[0]
assert len(guard)>2500 and guard in hold['candidate.cuh']
assert release['before/'+cu]==first[cu]
guardq=release[cu].split(b'namespace ninferno::ops::detail::moe {\n')[1].split(b'void launch_gemm_ggml_iq4nl')[0]
assert len(guardq)>2400 and guardq in release['candidate.cuh']
for n in first:
    if n.startswith(('src/','include/'))and n!=cu:assert hold[n]==first[n]==ring[n]==release[n]
for arch in [86,120]:
    p=root/'audit'/f'obj{arch}.csv'
    data=list(lines(p))
    before=[r for r in data if r['old_bytes']]
    assert len(before)==88 and all(r['old_bytes']==r['new_bytes'] and r['old_sha256']==r['new_sha256'] for r in before)
    assert len(data)==89
    proof=[r for r in data if r['probe_sha256']]
    assert len(proof)==7 and all(r['new_sha256']==r['probe_sha256']for r in proof)
    print('SM',arch,'retained',len(before),'added',len(data)-len(before),'instruction bytes',sum(int(r['new_bytes']) for r in data if not r['old_bytes']))
    p=root/'audit'/f'stack{arch}.csv'
    if p.exists():
        links=list(lines(p));assert len(links)==89 and all(r['old_sha256']==r['new_sha256']for r in links)
for f in ('diff120.csv','diff86.csv','before120.csv'):assert not list(lines(root/'audit'/f))

for name in ['release86.csv','q86.csv']:
    data=list(lines(root/'audit'/name))
    assert len(data)==89 and sum(bool(r['probe_sha256']) for r in data)==7
    assert all(r['new_sha256']==r['probe_sha256'] for r in data if r['probe_sha256'])
    assert all(r['new_sha256']==r['old_sha256'] for r in data if r['old_sha256'])
    assert sum(int(r['new_bytes']) for r in data if not r['old_bytes'])==34432
assert list(lines(root/'audit'/'q86.csv'))==list(lines(root/'audit'/'release86.csv'))
counts={r['opcode']:int(r['static_count'])for r in lines(root/'audit'/'countq.csv')if r['arm']=='Q'}
assert counts['SHFL.BFLY']==22 and counts['FFMA']==88 and counts['HMMA.16816.F32.BF16']==44
for name in ['disabled89.csv','disabled120.csv']:
    data=list(lines(root/'audit'/name))
    assert len(data)==88 and all(r['new_sha256']==r['old_sha256'] for r in data)
profiles=list(lines(root/'audit'/'layers.csv'))
assert len(profiles)==60 and Counter(x['file'] for x in profiles if x['down_type']=='20')==Counter({'UD-IQ3_XXS':29,'UD-IQ3_S':30})
for p in profiles:
    m=json.loads((first if p['file']=='UD-IQ3_XXS' else hold)['gemma/manifest.json'])
    assert p['revision']==m['revision'] and p['header_sha256']==m['header_sha256']
    if p['down_type']=='20':
        assert (p['hidden'],p['inter'],p['experts'],p['tensor_bytes'])==('2816','704','128','142737408')
    if m['files']['down.bin']['tensor']=='blk.'+p['layer']+'.ffn_down_exps.weight':
        assert m['files']['down.bin']['offset']==int(p['offset_bytes'])
print('SM 86 final Q verified for hold and release, +34432 instruction bytes')
def axis(name):
    for w in (full if name in ('hold','release') else widths):
        for m in (['uniform','spread','repeat','warm','moved'] if name in ('hold','release') else ['uniform','spread','repeat']):
            for a in tags[name][0]:yield (w,m,a)
def ns(x):return f'{x:.8f}'
groups=defaultdict(list)
records=[];results=defaultdict(dict);checks=Counter();seen=Counter();drift=[];bytes_ok=Counter()
for file in sorted((root/'raw').glob('*/*/run.csv')):
    name,gpu=file.parent.parent.name,file.parent.name
    assert (file.parent/'test.rc').read_text().strip()=='0'
    log=(file.parent/'test.log').read_text(encoding='utf8')
    assert log.rstrip().endswith('PASS iq4nl rows')
    assert not re.search(r'MISMATCH|FAIL|mismatches=[1-9]',log)
    assert ('gapped=1 pdl_capability=1' if gpu.startswith('RTX_5') else 'gapped=1 pdl_capability=0') in log
    cases=len(full if name in ('hold','release')else widths)*6
    arms=tags[name][0]
    assert log.count(f'cases={cases} checks={cases*len(arms)} mismatches=0')==2
    if name in ('hold','release'):assert log.count('PASS 31 refused shapes')==2
    seen[name]+=1
    total=sum(map(int,re.findall(r'cases=\d+ checks=(\d+) mismatches=0',log)))
    assert total%len(arms)==0
    checks[name]+=total
    bytes_ok[name]+=total//len(arms)*(len(arms)-1)
    by=defaultdict(list)
    for r in lines(file):
        k,f,t,hot,warm,seed,sk=map(int,[r[z]for z in 'h f t hot warm seed skew'.split()])
        assert (r['fmt'],r['base'],k,f,seed)==('0','A',704,2816,tags[name][1])
        m=r['case']
        assert (sk,hot,warm)==(int(m in ('moved','spread')),int(m in ('repeat','warm')),int(m=='warm'))
        row=tuple(float(r[x+'_us'])for x in ('a1','b1','b2','a2'))
        assert all(math.isfinite(x)and x>0 for x in row)
        by[t,m,r['arm']].append((int(r['sample']),*row))
    assert set(by)==set(axis(name)),(file,set(axis(name))^set(by))
    for (t,m,arm),rr in sorted(by.items()):
        n=tags[name][2]
        assert [x[0]for x in rr]==list(range(n))
        a1,b1,b2,a2=[list(x)for x in zip(*(y[1:]for y in rr))]
        av=[(p+q)/2 for p,q in zip(a1,a2)]
        bv=[(p+q)/2 for p,q in zip(b1,b2)]
        ratio=[p/q for p,q in zip(av,bv)]
        s=median(ratio)
        wins=sum(x>1 for x in ratio)
        records.append((name,gpu,t,m,arm,n,ns(median(av)),ns(median(bv)),ns(s),wins))
        results[name,gpu,t,m][arm]=(s,median(av),median(bv))
        subsets={'all',m}
        if m in ('spread','uniform'):
            subsets.add('rotating-scattered')
            if t in (3,4):subsets.add('T3-T4')
        if m!='moved':subsets.add('direct')
        fwd=median(ratio[0::2]);rev=median(ratio[1::2])
        drift.append((name,gpu,t,m,arm,ns(fwd),ns(rev),ns(abs(fwd/rev-1)),ns(max(av)/min(av))))
        for tag in subsets:
            for g in ((gpu,'all','Ampere')if gpu.startswith('RTX_3')else(gpu,'all')):groups[name,g,arm,tag].append(s)
assert seen==Counter(first=3,ring=3,hold=4,release=4)
assert {k[1] for k in results if k[0]=='release'}=={'RTX_3060','RTX_3070','RTX_3090','RTX_3090_repeat'}
print('Suites',dict(seen),'output checks',dict(checks),'bit comparisons',dict(bytes_ok))
table('cells.csv','study gpu t distribution arm samples old_us candidate_us paired_ratio paired_wins',records)
controls=[]
for (name,gpu,t,m),values in sorted(results.items()):
    w,_,uw=values['W']
    for arm,(s,ua,us)in sorted(values.items()):
        if arm=='W': continue
        best=max((1,'A'),*((v,z)for z,(v,_,_) in values.items()if z!=arm))
        controls.append((name,gpu,t,m,arm,best[1],ns(best[0]),ns(s),ns(s/best[0]),ns(s/max(1.,w)),ns(min(ua,uw)/us)))
        for g in ((gpu,'all','Ampere')if gpu.startswith('RTX_3')else(gpu,'all')):
            groups[name,g,arm,'vs-best-experiment'].append(s/best[0])
            groups[name,g,arm,'vs-fastest-stock'].append(s/max(1.,w))
            groups[name,g,arm,'vs-fastest-stock-us'].append(min(ua,uw)/us)
            if m!='moved':
                groups[name,g,arm,'vs-best-experiment-direct'].append(s/best[0])
                groups[name,g,arm,'vs-fastest-stock-direct'].append(s/max(1.,w))
                groups[name,g,arm,'vs-fastest-stock-direct-us'].append(min(ua,uw)/us)
            if m in ('uniform','spread'):
                groups[name,g,arm,'vs-fastest-stock-rotating'].append(s/max(1.,w))
                groups[name,g,arm,'vs-fastest-stock-rotating-us'].append(min(ua,uw)/us)
table('controls.csv','study gpu t distribution arm best_control A_over_best paired_ratio vs_best vs_faster_production vs_faster_production_us',controls)
table('drift.csv','study gpu t distribution arm ABBA BAAB order_gap old_max_min',drift)
rows=[]
for (name,gpu,arm,tag),v in sorted(groups.items()):
    rows.append((name,gpu,arm,tag,len(v),ns(gm(v)),ns(min(v)),ns(max(v)),sum(x>1 for x in v),sum(x>=1.05 for x in v),sum(x>=1.10 for x in v)))
table('summary.csv','study gpu arm scope cells geomean min max faster ge105 ge110',rows)

sys.stdout.buffer.write((root/"cells.csv").read_bytes())
