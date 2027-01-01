from pathlib import Path
import math,sys,statistics as st,csv
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['kit','gpu','series','format','dim','host','n','form','cold','arm','before_us','after_us','median_ratio','mad','wins','pairs'])
for p in sorted((root/'raw').glob('*/*/*/run.csv')):
    kit,gpu,series=p.parts[-4:-1]
    check=p.with_name('test.log').read_text()
    pilot=kit!='final'
    assert 'ERROR' not in check and 'FAIL' not in check
    assert sum(line.startswith('PASS ') for line in check.splitlines())==(14 if kit=='early' else 22 if pilot else 76)
    if not pilot:assert 'ROWS PASS 98304' in check
    assert p.with_name('test.rc').read_text().strip()=='0'
    arms=(4 if kit in ('early','fixed') else 5) if pilot else 2
    reps=6 if pilot else 9
    cells={}
    for r in csv.DictReader(p.open()):
        shape=tuple(int(r.get(k,0)) for k in ('format','dim','host','n','form','cold'))
        if pilot:shape=(*shape[:4],int(r['chain']),-1)
        pair=tuple(int(r[k]) for k in ('round','back'))
        arm=int(r['plan'])
        sample=cells.setdefault(shape,{}).setdefault(pair,{})
        assert arm not in sample and 0<=arm<arms
        sample[arm]=float(r['us'])
        assert sample[arm]>0 and math.isfinite(sample[arm])
    assert len(cells)==(14 if kit=='early' else 22 if pilot else 142)
    for shape,r in sorted(cells.items()):
        assert set(r)=={(i,j)for i in range(reps)for j in range(2)}
        assert all(list(r[i,0])==list(reversed(list(r[i,1]))) for i in range(reps))
        for arm in range(1,arms):
            ratios=[v[0]/v[arm] for v in r.values()]
            med=st.median(ratios)
            mad=st.median(abs(x-med)for x in ratios)
            writer.writerow([kit,gpu,series,*shape,arm,*(f'{st.median(v[k]for v in r.values()):.6f}'for k in (0,arm)),f'{med:.8f}',f'{mad:.8f}',sum(x>1 for x in ratios),len(ratios)])
