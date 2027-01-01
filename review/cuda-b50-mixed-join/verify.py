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
        actual={k:hashlib.sha256(v).hexdigest()for k,v in f.items()if (k!='files.sha256'if key=='files.sha256'else k.startswith(('include/','src/','before/','stock/')))}
        assert expected==actual,(name,key,expected.keys()^actual.keys())
    for label,q,size in [('gate',formats[name],{16:69206016,19:52428800,29:58720256}[formats[name]]), ('up',17,77594624)]:
        path=label if name=='fuse'else 'data'
        data=json.loads(f[path+'/manifest.json'])['files'][label+'.bin']
        assert data['type']==q and data['dims']==[2048,512,256] and data['bytes']==size
        assert data['tensor']==f"blk.{layer[name]}.ffn_{label}_exps.weight"
    return f
seeds={'fuse':60319,'iqm':60361,'iqs':60361,'iqmh':60413,'iqsh':60413}
formats={'fuse':16,'iqm':29,'iqs':19,'iqmh':29,'iqsh':19}
layer={'fuse':23,'iqm':0,'iqs':8,'iqmh':24,'iqsh':23}
screens=('iqm','iqs')
arms={k:({'A':'BEFVN','B':'EVN'} if k=='fuse'else {'A':'BHDVOFN','B':'DVO'})for k in seeds}
probes={k:kit(k)for k in seeds if (root/'kits'/(k+'.tgz')).is_file()}
op='src/ops/moe/'
h=op+'moe_mixed_step.cuh'
for name,d in probes.items():
    assert d[h]==probes['fuse'][h]
    assert b'launch_mixed_step<' in d['candidate.cuh']
    src=d[h].split(b'template <class Gate, class Up, bool Relocated>')[1].split(b'template <class Gate, class Up>')[0]
    audit=src.replace(b'mixed_step_kernel',b'audit_mixed').replace(b'static_cast<__nv_bfloat16*>(a.out_bf16)[dst] = moe_half(b, u, &rounded);',b'static_cast<__nv_bfloat16*>(b.out_bf16)[dst] = rounded;')
    assert len(audit)>3000 and audit in d['candidate.cuh']
for name in probes:
    if name.endswith('h'):
        f=probes[name]
        entry=f[op+'moe_gemm_ggml_iq2xxs.cu']
        code=entry[entry.index(b'#if NINFERNO_BUILD_ARCH'):entry.index(b'void launch_gemm_ggml_iq2xxs')]
        assert code in f['candidate.cuh']
for arch in [86,120]:
    p=root/'audit'/f'held{arch}.csv'
    data=list(lines(p))
    before=[r for r in data if r['old_bytes']]
    assert len(before)==82 and all(r['old_raw']==r['new_raw'] for r in before)
    added=[r for r in data if not r['old_bytes']]
    assert len(added)==6 and all('17mixed_step_kernel'in r['symbol']for r in added)
    for r in added:
        assert r['iq1m_raw']==r['new_raw']==r['iq1s_raw']
        if 'XxsSigns'in r['symbol']:
            assert r['iq2_normalized']==r['new_normalized']
            if arch==86:assert r['iq2_raw']==r['new_raw']
    print('SM',arch,'retained',len(before),'added',len(added),'instruction bytes',sum(int(r['new_bytes']) for r in added))
widths=(1,3,4,8,16,32)
full=(1,2,3,4,5,6,8,12,16,24,32,48,64)
def axis(name):
    for w in (widths if name in screens else full):
        for m in (['scatter','skew48','repeat','warm','moved'] if name not in screens else ['scatter','skew48','repeat']):
            for base,aa in arms[name].items():
                for a in aa:yield (w,m,base,a)
def ns(x):return f'{x:.8f}'
groups=defaultdict(list)
compilers=[]
records=[];results=defaultdict(dict);checks=Counter();seen=Counter();drift=[]
for file in sorted((root/'raw').glob('*/*/run.csv')):
    name,gpu=file.parent.parent.name,file.parent.name
    assert (file.parent/'test.rc').read_text().strip()=='0'
    assert '12.8.93' in (file.parent/'version.log').read_text()
    log=(file.parent/'test.log').read_text(encoding='utf8')
    assert log.rstrip().endswith('PASS mixed')
    assert not re.search(r'MISMATCH|FAIL|mismatches=[1-9]',log)
    if gpu.startswith('RTX_5'):assert 'gapped=1 pdl=1'in log
    else:assert 'gapped=1 pdl=0'in log
    override='V13.4.59'in log
    assert override==(gpu.startswith('RTX_5')or (name,gpu)==('fuse','RTX_3090')),(name,gpu,override)
    for label in ('gate','up'):
        path=label if name=='fuse'else 'data'
        manifest=json.loads(probes[name][path+'/manifest.json'])
        assert manifest['revision']=='e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda'
        weight=manifest['files'][label+'.bin']
        assert f"verified {label}.bin {weight['bytes']} {weight['sha256']}"in log
    if name=='fuse':assert 'PASS 524288 IQ2_XXS selectors'in log
    cases=len(widths if name in screens else full)*16
    assert f"cases={cases} checks={2*cases*len(arms[name]['A'])} mismatches=0"in log
    assert ('PASS 21 refused shapes' if name.endswith('h')else 'PASS 20 refused shapes')in log
    builds=re.findall(r'Function properties for ([^\n]*17mixed_step_kernel[^\n]*)\n([^\n]*)\n([^\n]*)',log)
    assert len(builds)==(2 if name=='fuse'else 4 if name in screens else 8)
    regs=[]
    for _,spill,line in builds:
        assert '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads'in spill
        regs.append(int(re.search(r'Used (\d+)',line)[1]))
    compilers.append((name,gpu,'13.4.59'if override else '12.8.93','0'if gpu.startswith('RTX_5') else '1',len(regs),min(regs),max(regs),0))
    seen[name]+=1
    checks[name]+=sum(map(int,re.findall(r'cases=\d+ checks=(\d+) mismatches=0',log)))
    by=defaultdict(list)
    for r in lines(file):
        k,f,t,hot,warm,seed,sk,jobs,nodes=map(int,[r[z]for z in 'h f t hot warm seed skew jobs nodes'.split()])
        assert (r['real'],r['fmt'],r['stage'],k,f,seed)==('1','0','4',2048,512,seeds[name])
        m='moved' if r['bank']=='moved' else 'warm' if warm else 'repeat' if hot else 'skew48' if sk else 'scatter'
        assert (sk,hot,warm)==(48*int(m in ('moved','skew48')),int(m in ('repeat','warm')),int(m=='warm'))
        row=tuple(float(r[q])for q in 'a1_us b1_us b2_us a2_us'.split())
        assert all(math.isfinite(x)and x>0 for x in row)and jobs>0 and nodes>0
        by[t,m,r['base'],r['arm']].append((int(r['sample']),jobs,nodes,*row))
    assert set(by)==set(axis(name)),(file,set(axis(name))^set(by))
    for (t,m,base,arm),rr in sorted(by.items()):
        n=7 if name in screens else 13
        assert [x[0]for x in rr]==list(range(n))and len(set(x[1:3]for x in rr))==1
        a1,b1,b2,a2=[list(x)for x in zip(*(y[3:]for y in rr))]
        av=[(p+q)/2 for p,q in zip(a1,a2)]
        bv=[(p+q)/2 for p,q in zip(b1,b2)]
        ratio=[p/q for p,q in zip(av,bv)]
        s=median(ratio)
        wins=sum(x>1 for x in ratio)
        records.append((name,gpu,t,m,base,arm,n,*rr[0][1:3],ns(median(av)),ns(median(bv)),ns(s),wins))
        results[name,gpu,t,m,base][arm]=s
        tags={'all',m}
        if m!='moved':tags.add('direct')
        if m not in ('moved','warm'):
            tags.add('rotating')
            if t in (3,4):tags.add('T3-T4')
        if arm=='V':
            fwd=median(ratio[0::2]);rev=median(ratio[1::2])
            drift.append((name,gpu,t,m,base,ns(fwd),ns(rev),ns(abs(fwd/rev-1)),ns(max(av)/min(av))))
        for tag in tags:
            for g in ([gpu]if gpu.endswith('_repeat')else [gpu,'all']):groups[name,g,base,arm,tag].append(s)
assert set(seen)==set(probes)and dict(seen)==dict(fuse=5,iqm=4,iqs=4,iqmh=3,iqsh=3)
layers=list(lines(root/'audit'/'layers.csv'))
assert len(layers)==len({(r['file'],r['layer'])for r in layers})==120
pairs=Counter((r['file'],int(r['gate_type']))for r in layers if r['up_type']=='17' and r['gate_type'] in ('16','19','29'))
assert pairs=={('UD-IQ2_XXS',16):24,('UD-IQ1_M',16):24,('UD-IQ1_M',29):8,('UD-IQ1_S',19):16,('UD-IQ1_S',29):4}
for probe in probes.values():
    for path in (n for n in probe if n.endswith('/manifest.json')):
        m=json.loads(probe[path])
        for file,d in m['files'].items():
            l=next(r for r in layers if r['header_sha256']==m['header_sha256'] and r['layer']==d['tensor'].split('.')[1])
            assert int(l[file.split('.')[0]+'_offset'])==d['offset']

table('compiler.csv','study gpu compiler rdc mixed_entries min_regs max_regs spill_bytes',compilers)
table('cells.csv','study gpu t distribution base arm samples jobs nodes old_us candidate_us paired_ratio paired_wins',records)
controls=[]
for (name,gpu,t,m,base),values in sorted(results.items()):
    x=values['V']
    best=max((1,base),*((v,z)for z,v in values.items()if z!='V'))
    tr=max((1,base),*((v,z)for z,v in values.items()if z in 'BHDE'))
    controls.append((name,gpu,t,m,base,best[1],ns(best[0]),ns(x),ns(x/best[0]),tr[1],ns(x/tr[0])))
    for g in ([gpu]if gpu.endswith('_repeat')else [gpu,'all']):
        groups[name,g,base,'V','vs-fastest-control'].append(x/best[0])
        groups[name,g,base,'V','vs-two-stage'].append(x/tr[0])
table('controls.csv','study gpu t distribution base best_control base_over_best base_over_V V_vs_best best_transfer V_vs_two_stage',controls)
table('drift.csv','study gpu t distribution base ABBA BAAB order_gap old_max_min',drift)
rows=[]
for (name,gpu,base,arm,tag),v in sorted(groups.items()):
    rows.append((name,gpu,base,arm,tag,len(v),ns(gm(v)),ns(min(v)),ns(max(v)),sum(x>1 for x in v),sum(x>=1.05 for x in v),sum(x>=1.10 for x in v)))
table('summary.csv','study gpu base arm scope cells geomean min max faster ge105 ge110',rows)
print('runs',dict(seen),'output checks',sum(checks.values()),dict(checks))
for row in rows:
    if row[3]=='V'and row[4]=='all':print(*row)

sys.stdout.buffer.write((root/"cells.csv").read_bytes())
