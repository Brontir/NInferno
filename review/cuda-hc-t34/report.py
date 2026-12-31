from pathlib import Path
import collections,csv,statistics as S,sys,re
def parse(p):
    p=Path(p)
    raw=(p.parent/'test.log').read_text() if (p.parent/'test.log').exists() else p.with_suffix('.log').read_text()
    m=re.search(r'(NVIDIA .*?) sms=(\d+) seed=(\d+) turns=(\d+) depth=(\d+)',raw)
    assert m and 'FAIL' not in raw and 'PASS all 4' in raw and raw.count('oracle_abs=')==4,raw[:200]
    turns=int(m.group(4)); assert turns>=4 and turns%2==0
    data=collections.defaultdict(lambda: collections.defaultdict(dict))
    seen=collections.defaultdict(list)
    for r in csv.DictReader(open(p)):
        k=(int(r['T']),int(r['nt']),int(r['fold']),r['cache'])
        i=int(r['turn']);label=r['trial']
        t=float(r['us']);assert 0<t<1000 and r['seed']==m.group(3)
        assert i not in data[k][label]
        data[k][label][i]=t;seen[k,i].append(label)
    assert len(data)==8
    for (T,nt,fold,cache),arms in data.items():
        key=T,nt,fold,cache
        assert all(seen[key,i]==seen[key,i+1][::-1] for i in range(0,turns,2))
        assert all(sorted(arm)==list(range(turns)) for arm in arms.values())
        assert len(arms)==11 and fold
        pair={k:[(v[i]+v[i+1])/2 for i in range(0,turns,2)] for k,v in arms.items()}
        best=min(['stock','separate','route'],key=lambda k:S.median(pair[k]))
        for label,arm in pair.items():
            ratio=[x/y for x,y in zip(pair[best],arm)]
            yield dict(device=m.group(1),sms=m.group(2),seed=m.group(3),T=T,nt=nt,fold=fold,cache=cache,arm=label,best=best,
                       stock_us=S.median(pair['stock']),base_us=S.median(pair[best]),new_us=S.median(arm),vs_best=S.median(ratio),
                       vs_stock=S.median(x/y for x,y in zip(pair['stock'],arm)),hits=sum(x>=1.05 for x in ratio),
                       pairs=len(ratio),min=min(ratio))
if __name__=='__main__':
    rows=[r for p in sys.argv[1:] for r in parse(p)]
    w=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
