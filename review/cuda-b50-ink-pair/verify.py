"""Reproduce the included Inkling 2 attention evidence with standard Python 3.9+."""
from pathlib import Path
import csv,io,math,sys,hashlib,tarfile,subprocess,re,json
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
    f=root/'kits'/(name+'.tgz')
    checksum={'first':'49474996dbd146f8c945e2c9f5005692cf1a9766fa1a39bd4bf8b32d3437b5c6','hold':'0600f51c188f5c133599d319957cb9e414bd991b174f6b1b6eda652cae87ea6e'}
    assert hashlib.sha256(f.read_bytes()).hexdigest()==checksum[name]
    with tarfile.open(f)as a:
        d={m.name:a.extractfile(m).read()for m in a if m.isfile()}
    for n in ('','global/') if name=='hold' else ('',):
        m=json.loads(d[n+'manifest.json'])
        assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
        for r in m['ranges']:assert r['type']==0 and r['dims']==[16,1024] and r['bytes']==65536
    return d
first,hold=kit('first'),kit('hold')
with tarfile.open(root/'audit/sources.tgz')as a:
    data=a.extractfile('stock/src/ops/inkling2/inkling2.cu').read()
    assert data==first['inkling2.cu'].replace(b'\r\n',b'\n')==hold['inkling2.cu'].replace(b'\r\n',b'\n')
for sm in ('86','120'):
    for arm in 'UF':
        facts=list(lines(root/'audit'/('audit'+sm+arm+'.csv')))
        assert len(facts)==24
        assert [r['kernel']for r in facts if r['old_sha256']!=r['new_sha256']]==['attention_kernelILi3ELb1EE']
        assert sum(bool(r['probe_base'])for r in facts)==16
        assert all((not r['probe_base'])or(r['probe_base']==r['old_sha256']and r['probe_candidate']==r['new_sha256'])for r in facts)
subprocess.run([sys.executable,str(root/'audit/audit_slots.py')],check=True,stdout=sys.stderr)
def ns(x):return f'{x:.8f}'
groups=defaultdict(list)
records=[];results=defaultdict(dict);seen=Counter();drift=[];checks=Counter();cpus=Counter()
for file in sorted((root/'raw').glob('*/*/run.csv')):
    study,gpu=file.parent.parent.name,file.parent.name
    assert (file.parent/'test.rc').read_text().strip()=='0'
    log=(file.parent/'test.log').read_text(encoding='utf8')
    old=study=='first'
    arms='BLCPUF'if old else'JPUFDX'
    seed=61407 if old else 61493
    reps=7 if old else 9
    cases=87 if old else 111
    count=cases*len(arms)
    assert f'PASS groups={cases} checks={count} cpu_values={cases*128} worst='in log
    assert 'probe_kernelILi3ELb1ELb1ELb1ELb0E'in log
    assert ('13.4.59'in log)==gpu.startswith('RTX_5')
    seen[study]+=1
    checks[study]+=count
    cpus[study]+=cases*128
    g=defaultdict(list)
    for r in lines(file):
        c=r['arm']
        assert c in arms and int(r['seed'])==seed
        key=tuple(int(r[x])for x in 't batch len window fixed splits sms rot graphs'.split())+(r['mode'],)
        tt,b,n,w,fix,s,sms,rot,graphs,mode=key
        assert s==(fix or min(16,(2*sms+8*tt*b-1)//(8*tt*b))) and rot>=1 and graphs>=rot
        row=tuple(float(r[x])for x in 'a0 b0 b1 a1'.split())
        assert all(math.isfinite(x)and x>0 for x in row)
        g[key,c].append((int(r['rep']),*row))
    assert len(g)==(21 if old else 29)*len(arms)
    for (tag,c),v in sorted(g.items()):
        tt,b,n,w,fix,s,sms,rot,graphs,mode=tag
        assert [r[0]for r in v]==list(range(reps))
        a=[(r[1]+r[4])*.5 for r in v]
        z=[(r[2]+r[3])*.5 for r in v]
        ratios=[x/y for x,y in zip(a,z)]
        value=median(ratios)
        key=(study,gpu,*tag)
        results[key][c]=(value,median(a),median(z))
        fwd,rev=median(ratios[::2]),median(ratios[1::2])
        records.append((*key,c,ns(median(a)),ns(median(z)),ns(value),sum(r>1 for r in ratios),reps,ns(abs(fwd/rev-1))))
        categories={'all','ring'if mode=='r'else'pages','short'if n==128 else'window'if w else'full','fixed'if fix else'auto','b'+str(b)}
        if tt in (3,4) and n==8192 and not fix:
            categories.add('T34')
            categories.add('T34-'+('sliding'if w else'full')+'-'+mode)
        for seg in categories:
            for who in (gpu,'ALL'):
                groups[study,who,c,seg].append(value)
assert seen==Counter(first=4,hold=4),seen
print('Full scratch and output checks',dict(checks),'CPU values',dict(cpus))
head='study gpu t batch len window fixed splits sms rot graphs mode '
table('cells.csv',head+'arm old_us candidate_us paired_ratio wins reps order_gap',records)
controls=[]
for key,values in sorted(results.items()):
    study,gpu,*_=key
    u,ua,uz=values['U']
    faster=min([(ua,'A')]+[(v[2],c)for c,v in values.items()if c!='U'])
    stock=min(ua,values.get('D',(0,0,ua))[2])
    controls.append((*key,ns(ua),ns(uz),faster[1],ns(faster[0]/uz),ns(stock/uz)))
    for who in (gpu,'ALL'):
        groups[study,who,'U','vs-all-other-us'].append(faster[0]/uz)
        groups[study,who,'U','vs-stock-or-nonrdc-us'].append(stock/uz)
table('controls.csv',head+'old_us u_us best_other best_other_vs_u stock_or_nonrdc_vs_u',controls)
table('summary.csv','study gpu arm segment cells geometric_ratio min max gt1 ge105',[(*k,len(v),ns(gm(v)),ns(min(v)),ns(max(v)),sum(r>1 for r in v),sum(r>=1.05 for r in v))for k,v in sorted(groups.items())])
sys.stdout.buffer.write((root/"cells.csv").read_bytes())
