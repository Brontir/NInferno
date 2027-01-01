from pathlib import Path
import math,sys,statistics as st,csv
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['kit','gpu','series','h','width','batch','cold','arm','before_us','after_us','median_ratio','mad','wins','pairs'])
for p in sorted((root/'raw').glob('*/*/*/run.csv')):
    kit,gpu,series=p.parts[-4:-1]
    check=p.with_name('test.log').read_text()
    reps,seed,arms,size,message={
        'confirm':(11,73163,2,240,'2048 elements 864 exact calls'),
        'pilot':(7,73111,10,56,'2048 elements 760 exact calls')
    }[kit]
    if kit=='pilot':
        assert 'OK 5120 elements 760 exact calls' in check
    assert p.with_name('test.rc').read_text().strip()=='0' and 'OK '+message in check
    cells={}
    for r in csv.DictReader(p.open()):
        shape=tuple(int(r.get(k,0)) for k in ('h','width','batch','cold'))
        assert int(r['seed'])==seed
        sample=cells.setdefault(shape,{}).setdefault(int(r['trial']),{})
        arm=int(r['arm'])
        assert arm not in sample and 0<=arm<arms
        x,y=float(r['forward_us']),float(r['reverse_us'])
        assert x>0 and y>0 and math.isfinite(x+y)
        sample[arm]=(x+y)/2
    assert len(cells)==size, (kit,len(cells))
    if kit=='confirm':
        assert set(cells)=={(2048,w,b,c) for w in range(2,17) for b in range(1,9) for c in (0,1)}
    for shape,r in sorted(cells.items()):
        assert set(r)==set(range(reps)) and all(len(v)==arms for v in r.values())
        for arm in range(1,arms):
            ratios=[v[0]/v[arm] for v in r.values()]
            med=st.median(ratios)
            mad=st.median(abs(x-med)for x in ratios)
            writer.writerow([kit,gpu,series,*shape,arm,*(f'{st.median(v[k]for v in r.values()):.6f}'for k in (0,arm)),f'{med:.8f}',f'{mad:.8f}',sum(x>1 for x in ratios),len(ratios)])
