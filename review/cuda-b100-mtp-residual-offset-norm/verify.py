from pathlib import Path
import math,sys,statistics as st,csv
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['kit','gpu','series','d','t','cold','arm','before_us','after_us','median_ratio','mad','wins','pairs','sms','active'])
for p in sorted((root/'raw').glob('*/*/*/run.csv')):
    kit,gpu,series=p.parts[-4:-1]
    check=p.with_name('test.log').read_text()
    reps,seed,arms,size,checked={
        'bounded':(11,73671,2,140,92),'confirm':(11,73618,2,180,144),
        'pilot':(7,73568,5,60,180),
        'held':(7,73597,10,12,360)
    }[kit]
    assert p.with_name('test.rc').read_text().strip()=='0'
    widths=(5120,) if kit=='held' else (2048,2560,3072,4096,5120)
    for d in widths:
        assert f'OK {d} elements {checked} exact residual and normalized comparisons' in check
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
    tokens=(1,2,3,4,5,6,7,8,12,16,24,32,64,96,128,256,512,1024) if kit=='confirm' else (1,2,3,4,8,16,24,32,64,128,256,512)
    sms=int(check.split("wave ")[1].split()[0]) if kit=="bounded" else 0
    if kit=="bounded":tokens=(1,2,3,4,6,8,16,24,32,sms-1,sms,sms+1,256,1024)
    assert set(cells)=={(d,t,c) for d in widths for t in tokens for c in range(1+(kit in ('bounded','confirm')))}
    for shape,r in sorted(cells.items()):
        assert set(r)==set(range(reps)) and all(len(v)==arms for v in r.values())
        for arm in range(1,arms):
            ratios=[v[0]/v[arm] for v in r.values()]
            med=st.median(ratios)
            mad=st.median(abs(x-med)for x in ratios)
            writer.writerow([kit,gpu,series,*shape,arm,*(f'{st.median(v[k]for v in r.values()):.6f}'for k in (0,arm)),f'{med:.8f}',f'{mad:.8f}',sum(x>1 for x in ratios),len(ratios),sms,int(shape[1]<=sms) if sms else -1])
