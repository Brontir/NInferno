from pathlib import Path
import hashlib, csv, sys, statistics
root=Path(__file__).parent
def read(name):
    with (root/name).open(encoding='ascii')as f:return list(csv.DictReader(f))
all_rows=[]
for compiler,h in [('128','24ed6820c79d1c6c67d46e30f2a2f7749e96110d95580f4fc0ff7e6c23e7fc25'),('134','476ac417b9bb8fa1084cf3381e54d3a241bd9f2d530b7d9aafc068f2b19f2b14')]:
    fn='inputs-'+compiler+'.csv'
    assert hashlib.sha256((root/fn).read_bytes()).hexdigest()==h
    rows=[r for r in read(fn) if r['study']=='hold']
    assert len(rows)==810
    keep=[r for r in rows if r['bank']!='g4' and r['stage']!='3']
    assert len(keep)==540 and all(r['arm']=='H' for r in keep)
    for board in ['all',*sorted(set(r['gpu']for r in keep))]:
        a=[float(r['paired_ratio']) for r in keep if board in ('all',r['gpu'])]
        print(compiler,board,len(a),'%.5f'%statistics.geometric_mean(a),sum(x>=1.05 for x in a),sum(x<1 for x in a),'%.5f'%min(a),file=sys.stderr)
    all_rows.extend([compiler,*r.values()]for r in keep)
for arch in ('75','86','89','120a'):
    rows=read('audit-'+arch+'.csv')
    assert set(r['layout'] for r in rows)=={'f','p','xs'}
    changed=[r for r in rows if r['same']=='0']
    assert len(changed)==(0 if arch=='75' else 4)
    for r in rows:
        assert r['arch']==arch
        if r['same']=='0':
            assert r['layout']!='xs' and 'E2ELb' in r['first'] and 'ELi8E'in r['first']
            assert r['first'].replace('9Iq2SPairs','8Iq2Signs')==r['final']
        else:
            assert r['first']==r['final'] and r['before_sha256']==r['after_sha256']
    if arch in ('89','120a'):
        for layout in ('f','p'):
            orig=read('t'+arch+layout+'.csv')
            lookup={r['symbol']:r for r in orig}
            for r in rows:
                if r['layout']!=layout:continue
                k=r['final']
                if k in lookup:
                    assert r['after_sha256']==lookup[k]['old_sha256']
                else:
                    base=lookup[k.replace('9Iq2SPairs','8Iq2Signs')]
                    assert r['after_sha256']==base['measured_h_sha256'] and base['h_match']=='1'
    print(arch,len(rows),'changed',len(changed),'size difference',sum(int(r['after_bytes'])-int(r['before_bytes'])for r in rows),file=sys.stderr)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['cuda',*keep[0].keys()])
w.writerows(all_rows)
