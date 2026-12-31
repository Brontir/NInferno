from verify import *
for phase,path,rows in records(Path(__file__).parent/'samples'):
    if phase!='gate':continue
    print(path.name)
    groups=defaultdict(dict)
    for r in rows:groups[r['width'],r['prior']][r['arm']]=r
    for arr in ('small','wide','both'):
        v=[];tot=0;z=0;d=[]
        for (w,h),r in groups.items():
            first=r['C']['route']=='workers'
            q=r['C']; second=((q['hq']//q['hkv']*q['width']+31)//32)*q['hkv']*q['at_once']<=q['sms']
            y='C' if arr!='wide' and first else 'F' if arr!='small' and second else None
            if y:
                v.append(r[y]['over_current']);tot+=r[y]['saved_us'];d.append(r[y]['over_best'])
            else:z+=1
        print(f'{arr} act={len(v)} {gm(v):.5f} min={min(v):.4f} >=5%={sum(t>=1.05 for t in v)} strong={gm(d):.4f} min={min(d):.4f} all={gm(v+[1]*z):.5f} saved={tot:.2f}us')
