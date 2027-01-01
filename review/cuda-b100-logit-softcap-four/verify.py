from pathlib import Path
import math,sys,statistics as st,csv
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['kit','gpu','series','n','cold','arm','before_us','after_us','median_ratio','mad','wins','pairs'])
for p in sorted((root/'raw').glob('*/*/*/run.csv')):
    kit,gpu,series=p.parts[-4:-1]
    check=p.with_name('test.log').read_text()
    reps,seed,arms,size,message={
        'confirm':(11,73493,2,42,'180 exact calls'),
        'pilot':(7,73458,17,12,'612 exact calls')
    }[kit]
    assert p.with_name('test.rc').read_text().strip()=='0' and 'OK '+message in check
    cells={}
    for r in csv.DictReader(p.open()):
        shape=tuple(int(r.get(k,0)) for k in ('n','cold'))
        assert int(r['seed'])==seed
        sample=cells.setdefault(shape,{}).setdefault(int(r['trial']),{})
        arm=int(r['arm'])
        assert arm not in sample and 0<=arm<arms
        x,y=float(r['forward_us']),float(r['reverse_us'])
        assert x>0 and y>0 and math.isfinite(x+y)
        sample[arm]=(x+y)/2
    assert len(cells)==size, (kit,len(cells))
    if kit=='confirm':
        assert set(cells)=={(n,c) for n in (4,508,512,516,4096,16384,32768,65536,98304,128256,131072,151936,202048,248320,262144,262148,524288,786432,1048576,2097152,4194304) for c in (0,1)}
    for shape,r in sorted(cells.items()):
        assert set(r)==set(range(reps)) and all(len(v)==arms for v in r.values())
        for arm in range(1,arms):
            ratios=[v[0]/v[arm] for v in r.values()]
            med=st.median(ratios)
            mad=st.median(abs(x-med)for x in ratios)
            writer.writerow([kit,gpu,series,*shape,arm,*(f'{st.median(v[k]for v in r.values()):.6f}'for k in (0,arm)),f'{med:.8f}',f'{mad:.8f}',sum(x>1 for x in ratios),len(ratios)])
