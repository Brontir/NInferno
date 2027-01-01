from pathlib import Path
import math,sys,statistics as st,csv
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['kit','gpu','series','fp8','t','arm','before_us','after_us','median_ratio','mad','wins','pairs','strongest_single_ratio'])
for p in sorted((root/'raw').glob('*/*/*/run.csv')):
    kit,gpu,series=p.parts[-4:-1]
    check=p.with_name('test.log').read_text()
    reps,seed,arms,tokens={
        'increment':(7,74441,3,(1,6,8,9,12,16,17,20,24)),
        'pipes':(7,74487,4,(1,6,8,9,12,16,17,20,24)),
        'grouped':(11,74512,5,(8,16,17,18,19,20,21,22,23,24))
    }[kit]
    assert p.with_name('test.rc').read_text().strip()=='0'
    for f in (0,1):
        for t in tokens:
            assert f'OK {f} T{t} {1940*16*t} partial keys' in check
    cells={}
    for r in csv.DictReader(p.open()):
        shape=tuple(int(r.get(k,0)) for k in ('fp8','t'))
        assert int(r['seed'])==seed
        sample=cells.setdefault(shape,{}).setdefault(int(r['trial']),{})
        arm=int(r['arm'])
        assert arm not in sample and 0<=arm<arms
        x,y=float(r['forward_us']),float(r['reverse_us'])
        assert x>0 and y>0 and math.isfinite(x+y)
        sample[arm]=(x+y)/2
    assert set(cells)=={(f,t) for f in (0,1) for t in tokens}
    for shape,r in sorted(cells.items()):
        assert set(r)==set(range(reps)) and all(len(v)==arms for v in r.values())
        for arm in range(1,arms):
            ratios=[v[0]/v[arm] for v in r.values()]
            med=st.median(ratios)
            mad=st.median(abs(x-med)for x in ratios)
            writer.writerow([kit,gpu,series,*shape,arm,*(f'{st.median(v[k]for v in r.values()):.6f}'for k in (0,arm)),f'{med:.8f}',f'{mad:.8f}',sum(x>1 for x in ratios),len(ratios), f'{st.median(min(v[i] for i in range(min(arms,3)))/v[arm] for v in r.values()):.8f}'])
