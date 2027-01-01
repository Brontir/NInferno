from pathlib import Path
import math,sys,statistics as st,csv
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['kit','gpu','series','mx','k','rows','ld','cold','sms','grouped','arm','before_us','after_us','median_ratio','mad','wins','pairs'])
for p in sorted((root/'raw').glob('*/*/*/run.csv')):
    kit,gpu,series=p.parts[-4:-1]
    check=p.with_name('test.log').read_text()
    reps,seed={'routed':(11,72329),'confirm':(9,72249),'pilot':(6,72194),'redux':(7,72228)}[kit]
    assert p.with_name('test.rc').read_text().strip()=='0' and 'byte comparisons including guards and exceptional blocks' in check
    cells={}
    for r in csv.DictReader(p.open()):
        shape=tuple(int(r.get(k,0)) for k in ('mx','k','rows','ld','cold','sms'))
        assert int(r['seed'])==seed
        sample=cells.setdefault(shape,{}).setdefault(int(r['trial']),{})
        arm=int(r['arm'])
        assert arm not in sample
        x,y=float(r['forward_us']),float(r['reverse_us'])
        assert x>0 and y>0 and math.isfinite(x+y)
        sample[arm]=(x+y)/2
    assert cells
    for shape,r in sorted(cells.items()):
        mx,k,rows,ld,cold,sms=shape
        arms={'routed':2,'confirm':2,'pilot':7 if mx else 9,'redux':17}[kit]
        assert set(r)==set(range(reps)) and all(set(v)==set(range(arms)) for v in r.values())
        assert ld==((k+127)//128)*128
        selected=int(rows*(ld//32)<=16*sms) if kit in ('confirm','routed') else -1
        if kit in ('confirm','routed'):
            assert selected or (rows in (17,68) if kit=='routed' else rows==128)
            assert (mx,k,rows,ld,1-cold,sms) in cells
        for arm in range(1,arms):
            ratios=[v[0]/v[arm] for v in r.values()]
            med=st.median(ratios)
            mad=st.median(abs(x-med)for x in ratios)
            writer.writerow([kit,gpu,series,*shape,selected,arm,*(f'{st.median(v[k]for v in r.values()):.6f}'for k in (0,arm)),f'{med:.8f}',f'{mad:.8f}',sum(x>1 for x in ratios),len(ratios)])
