"""Reproduce the exact review tables and check all kit, sample and launch geometry invariants."""
from __future__ import annotations
from pathlib import Path
from statistics import median, geometric_mean as gm
from collections import defaultdict, Counter
import csv, io, hashlib, tarfile, sys, re, math
root=Path(__file__).resolve().parent
write='--write' in sys.argv
def export(name,keys,items):
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(keys.split())
    w.writerows(items)
    b=buf.getvalue().encode()
    file=root/name
    if write:file.write_bytes(b)
    else:assert file.read_bytes()==b,f'changed {file}'
    print(name,len(items))
def digest(b):return hashlib.sha256(b).hexdigest()
def kit(name):
    with tarfile.open(root/'kits'/(name+'.tgz')) as tar:
        f={m.name:tar.extractfile(m).read() for m in tar if m.isfile()}
    for key in ['files.sha256','production.sha256']:
        expected=dict((s[66:],s[:64]) for s in f[key].decode().splitlines())
        actual={k:digest(v) for k,v in f.items() if (k!='files.sha256' if key=='files.sha256' else k.startswith(('include/','src/')))}
        assert expected==actual,(name,key,expected.keys()^actual.keys())
    return f
check=['scale','quad','layout','perm','hold','edge']
kits={n:kit(n) for n in check}
hpp='src/ops/moe/moe_iq2_down.cuh'
for n,k in kits.items():
    assert k[hpp]==kits['hold'][hpp]
    source=k['new/'+hpp if n in ('hold','edge') else hpp].decode()
    expected=source.split('template <class Decoder>\n__global__')[0]+'} // namespace ninferno::ops::detail::moe\n'
    assert k['decoder.cuh'].decode()==expected
    for p in (hpp,'src/ops/moe/moe_step_tile.cuh','src/ops/generic/generic_gemm.cuh'):
        assert k[p]==kits['hold'][p]
    if n=='edge':assert k['g4/manifest.json']==kits['hold']['g4/manifest.json']
    else:assert k['24/manifest.json' if n!='hold' else 'q4/manifest.json']==kits['hold']['q4/manifest.json']
def groupread(f):
    with f.open(encoding='ascii',newline='')as io:
        yield from csv.DictReader(io)
def verify_hw(k):
    if not (root/'audit'/(k+'.csv')).exists():return
    rows=list(groupread(root/'audit'/(k+'.csv')))
    assert len(rows)==49
    changed=[x for x in rows if x['unchanged']=='0']
    assert len(changed)==8 and all(x['a_match']==x['h_match']=='1' for x in changed)
    assert all('16step_tile_kernel' in x['symbol']for x in changed)
    print(k,'A and H step tile matches',len(changed),'of',len(rows),'other symbols identical')
for key in ('t89f','t89p','t120af','t120ap'):verify_hw(key)
WIDTH0=(1,3,4,8,16,32)
WIDTH1=(1,3,4,8,16,32,64)
WIDTH2=(1,3,4,6,8,12,16,24,32,48,64)
MODES=('scatter','skew48','repeat')
arms={'scale':{1:'MBLFCX',3:'MBLFCX'},'quad':{1:'QV',3:'QVSCWD'},'layout':{1:'MVB',3:'MVB'},'perm':{3:'CPHGL'}}
seeds={'scale':59237,'quad':59249,'layout':59267,'perm':59271,'hold':59283,'edge':59297}
def expected(name):
    if name=='edge':
        for a in 'HCPGL':
            for t in (1,3,4,8,16,24,32,48,64):
                for m in MODES:yield ('g4',0,3,t,m,a)
    elif name!='hold':
        for f,aa in arms[name].items():
            for a in aa:
                for t in WIDTH0:
                    for m in MODES:yield ('q4' if f==3 else 'xs',0,f,t,m,a)
    else:
        for b,ss in (('q4',[0,1]),('q3',[0]),('g4',[0]),('down',[2,3])):
            for s in ss:
                for f in [2,3]:
                    w=f==3 and s==0
                    for t in WIDTH2 if w else WIDTH1:
                        for m in MODES if w else MODES[:1]:yield (b,s,f,t,m,'H')
def ns(x):return f'{x:.8f}'
def check_run(p):
    study,gpu=p.parent.parent.name,p.parent.name
    sample_count=13 if study in ('hold','edge') else 7
    log=(p.parent/'test.log').read_text(encoding='utf8')
    assert (p.parent/'test.rc').read_text().strip()=='0'
    assert re.search(r'PASS (scales|layout|perm|perm hold|perm edge)\s*$',log)
    assert not re.search(r'(?:MISMATCH|FAIL|mismatches=[1-9])',log)
    if study=='edge':assert log.count('PASS 8388608 selector combinations')==1
    if study=='hold':
        assert log.count('PASS 8388608 selector combinations')==12
        assert log.count('cases=56 checks=56 mismatches=0')==12
    if study=='layout':assert log.count('PASS roundtrip')==6
    by=defaultdict(list)
    for row in groupread(p):
        f,t,h,d,hot,sk,sd,jobs,nodes=map(int,(row[k]for k in 'fmt t h f hot skew seed jobs nodes'.split()))
        assert row['warm']=='0' and row['base']=='A' and row['real']=='1'
        assert (hot,sk) in ((0,0),(1,0),(0,48))
        assert sd==seeds[study],(study,sd)
        bank=row.get('bank','q4' if f==3 else 'xs')
        E,H,F={'g4':(128,2816,704),'down':(256,512,2048)}.get(bank,(256,2048,512))
        assert (h,d)==(H,F)
        assert 1<=jobs<=min(8*t,E+max(0,(8*t-E)//8)),(study,t,jobs,E)
        assert nodes>=1
        a,b,c,z=map(float,(row[k]for k in 'a1_us b1_us b2_us a2_us'.split()))
        assert all(v>0 and math.isfinite(v)for v in [a,b,c,z])
        mode='repeat'if hot else 'skew48' if sk else 'scatter'
        key=bank,int(row.get('stage','0')),f,t,mode,row['arm']
        by[key].append((int(row['sample']),(a+z)/2,(b+c)/2,(a+z)/(b+c),jobs,nodes))
    assert set(by)==set(expected(study)),(study,gpu,len(by),len(set(expected(study))))
    for k,v in sorted(by.items()):
        assert sorted(u[0]for u in v)==list(range(sample_count))
        assert len({(u[4],u[5]) for u in v})==1
        a,b,r=(median(u[i]for u in v)for i in [1,2,3])
        yield (study,gpu,*k,sample_count,v[0][4],v[0][5],ns(a),ns(b),ns(r),sum(u[3]>1 for u in v)),r
cells=[]
by_control=defaultdict(dict)
groups=defaultdict(list)
for p in sorted((root/'raw').glob('*/*/run.csv')):
    for row,r in check_run(p):
        cells.append(row)
        name,gpu,bank,stage,fmt,t,m,a=row[:8]
        for tag in [str(stage)+':'+bank+':'+str(fmt),'all']:
            groups[name,gpu,a,tag].append(r)
        if name in ('edge','perm'):
            by_control[name,gpu,bank,stage,fmt,t,m][a]=r
        if name=='hold':
            if bank!='g4':
                groups[name,'all',a,'active'].append(r)
                groups[name,gpu,a,'active'].append(r)
                if stage==0:
                    groups[name,'all',a,'active-gate'].append(r)
                    if fmt==3 and t in (3,4) and m=='scatter':
                        groups[name,'all',a,'active-gate-frag-T3,4'].append(r)
            else:
                groups[name,gpu,a,'rejected'].append(r)
            groups[name,'all',a,'all'].append(r)
            groups[name,'all',a,'stage'+str(stage)].append(r)
            groups[name,'all',a,str(stage)+':'+bank+':'+str(fmt)].append(r)
            groups[name,gpu,a,'stage'+str(stage)].append(r)
            if stage==0 and fmt==3:
                groups[name,gpu,a,'gate-frag'].append(r)
                groups[name,'all',a,'gate-frag'].append(r)
                if t in (3,4) and m=='scatter':
                    groups[name,gpu,a,'gate-frag-T3,4-scatter'].append(r)
                    groups[name,'all',a,'gate-frag-T3,4-scatter'].append(r)
        elif name=='layout':groups[name,'all',a,str(stage)+':'+bank+':'+str(fmt)].append(r)
export('cells.csv','study gpu bank stage format t distribution arm samples jobs nodes old_us candidate_us paired_ratio paired_wins',cells)
summary=[]
for k,v in sorted(groups.items()):
    summary.append((*k,len(v),ns(gm(v)),ns(min(v)),ns(max(v)),sum(r>1 for r in v),sum(r>=1.05 for r in v)))
export('summary.csv','study gpu arm group cells geomean min max faster at_least_5pct',summary)
for row in summary:
    if row[0]=='hold' and (row[3]=='active' or row[1]=='all' and ':' not in row[3]):print(*row)

control=[]
for k,v in sorted(by_control.items()):
    assert set(v)==set('CPHGL')
    v['A']=1.
    arm=max('ACPGL',key=v.get)
    control.append((*k,arm,ns(v['H']),ns(v[arm]),ns(v['H']/v[arm])))
export('controls.csv','study gpu bank stage format t distribution best_control h_vs_a best_vs_a h_over_best',control)
for study,gpu in sorted({tuple(k[:2]) for k in by_control}):
    for regime in ('all','repeat8+') if study=='edge' else ('all',):
        q=[r for r in control if r[:2]==(study,gpu) and (regime=='all' or (r[5]>=8 and r[6]=='repeat'))]
        print(study,gpu,regime,'H/A',ns(gm(float(r[-3])for r in q)),'H/best',ns(gm(float(r[-1])for r in q)),'beat best',sum(float(r[-1])>1 for r in q),'of',len(q))
