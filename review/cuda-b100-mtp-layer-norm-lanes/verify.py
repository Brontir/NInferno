from pathlib import Path
import math,sys,statistics as st,csv
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['kit','gpu','series','d','t','cold','arm','before_us','after_us','median_ratio','mad','wins','pairs','vs_best','best_wins'])
for p in sorted((root/'raw').glob('*/*/*/run.csv')):
    kit,gpu,series=p.parts[-4:-1]
    check=p.with_name('test.log').read_text()
    reps,seed,arms,size,checked={
        'layer':(7,74810,10,40,100),
        'cache':(7,74832,10,80,140),
        'norm':(11,74863,3,588,54)
    }[kit]
    assert p.with_name('test.rc').read_text().strip()=='0'
    widths=range(2048,8193,128) if kit=='norm' else (2048,2176,2304,2688,3072,4096,4608,5376,6144,8192)
    for d in widths:
        assert f'OK {d} elements {checked} exact layer comparisons' in check
    cells={}
    for r in csv.DictReader(p.open()):
        shape=tuple(int(r.get(k,0)) for k in ('d','t','cold'))
        assert int(r['seed'])==seed
        sample=cells.setdefault(shape,{}).setdefault(int(r['trial']),{})
        arm=int(r['arm'])
        assert arm not in sample and 0<=arm<arms
        x,y=float(r['forward_us']),float(r['reverse_us'])
        assert x>0 and y>0 and math.isfinite(x+y)
        sample[arm]=(x+y)/2
    assert len(cells)==size, (kit,len(cells))
    tokens=(1,2,3,4,8,16) if kit=='norm' else (1,3,8,16)
    assert set(cells)=={(d,t,c) for d in widths for t in tokens for c in range(1+(kit!='layer'))}
    for shape,r in sorted(cells.items()):
        assert set(r)==set(range(reps)) and all(len(v)==arms for v in r.values())
        for arm in range(1,arms):
            ratios=[v[0]/v[arm] for v in r.values()]
            strict=[min(v[0],v[1])/v[arm] for v in r.values()]
            med=st.median(ratios)
            mad=st.median(abs(x-med)for x in ratios)
            writer.writerow([kit,gpu,series,*shape,arm,*(f'{st.median(v[k]for v in r.values()):.6f}'for k in (0,arm)),f'{med:.8f}',f'{mad:.8f}',sum(x>1 for x in ratios),len(ratios), f'{st.median(strict):.8f}', sum(x>1 for x in strict)])
