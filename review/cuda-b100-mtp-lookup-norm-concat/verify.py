from pathlib import Path
import math,sys,statistics as st,csv
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['kit','gpu','series','codec','d','t','cold','arm','before_us','after_us','median_ratio','mad','wins','pairs'])
for p in sorted((root/'raw').glob('*/*/*/run.csv')):
    kit,gpu,series=p.parts[-4:-1]
    check=p.with_name('test.log').read_text()
    reps,seed,arms,size,checked={
        'join':(7,85417,4,96,48),
        'quad':(9,85441,7,96,84),
        'merge':(11,85523,2,432,44),
        'pref':(9,85555,3,288,84)
    }[kit]
    assert p.with_name('test.rc').read_text().strip()=='0'
    widths=range(2176,3073,128) if kit=='merge' else (2304,2688,3072,5120)
    if kit=='pref':widths=(2304,2560,2688,3072)
    for d in widths:
        for codec in (6,8,16):
            assert f'OK {codec} codec {d} width {checked} exact checks' in check
    cells={}
    for r in csv.DictReader(p.open()):
        shape=tuple(int(r[k]) for k in ('codec','d','t','cold'))
        assert int(r['seed'])==seed
        sample=cells.setdefault(shape,{}).setdefault(int(r['trial']),{})
        arm=int(r['arm'])
        assert arm not in sample and 0<=arm<arms
        x,y=float(r['forward_us']),float(r['reverse_us'])
        assert x>0 and y>0 and math.isfinite(x+y)
        sample[arm]=(x+y)/2
    assert len(cells)==size, (kit,len(cells))
    tokens=(1,2,3,4,8,16) if kit in ('merge','pref') else (1,3,8,16)
    assert set(cells)=={(k,d,t,c) for k in (6,8,16) for d in widths for t in tokens for c in range(2+(kit=='merge')+2*(kit=='pref'))}
    for shape,r in sorted(cells.items()):
        assert set(r)==set(range(reps)) and all(len(v)==arms for v in r.values())
        for arm in range(1,arms):
            ratios=[v[0]/v[arm] for v in r.values()]
            med=st.median(ratios)
            mad=st.median(abs(x-med)for x in ratios)
            writer.writerow([kit,gpu,series,*shape,arm,*(f'{st.median(v[k]for v in r.values()):.6f}'for k in (0,arm)),f'{med:.8f}',f'{mad:.8f}',sum(x>1 for x in ratios),len(ratios)])
