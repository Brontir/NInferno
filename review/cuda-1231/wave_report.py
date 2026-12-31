#!/usr/bin/env python3
from pathlib import Path
import statistics as S
import csv,sys,collections,re
labels={"stock","packed","packedhead"}
def parse(f,sms):
    grouped=collections.defaultdict(lambda: collections.defaultdict(dict))
    seen=collections.defaultdict(list)
    with f.open() as stream:
        for r in csv.DictReader(stream):
            key=tuple(int(r[k]) for k in ('gate','sides','hq','hv','batch','width','extra','seed','uneven'))+(r['cache'],)
            turn=int(r['turn'])
            assert r['trial'] in labels and turn not in grouped[key][r['trial']]
            t=float(r['us']); assert 0<t<10000
            grouped[key][r['trial']][turn]=t
            seen[key,turn].append(r['trial'])
    assert len(grouped)==384,(len(grouped),f)
    output=[]
    for key,arms in grouped.items():
        gate,sides,hq,hv,batch,width,extra,seed,uneven,cache=key
        turns=len(arms["stock"])
        assert turns%2==0 and set(arms.keys())==labels
        assert all(list(a.keys())==list(range(turns)) for a in arms.values())
        assert all(seen[key,j]==seen[key,j+1][::-1] for j in range(0,turns,2))
        def pair(a):
            return [(a[i]+a[i+1])/2 for i in range(0,len(a),2)]
        values={k:pair(v) for k,v in arms.items()}
        current='packed' if 8*hv*batch>12*sms else 'stock'
        best=min(('stock','packed'),key=lambda k:S.median(values[k]))
        for arm,b in values.items():
            ratio=lambda baseline:[x/y for x,y in zip(values[baseline],b)]
            r=ratio(best)
            output.append(dict(file=f.stem,sms=sms,hq=hq,hv=hv,b=batch,t=width,gate=gate,seed=seed,uneven=uneven,cache=cache,arm=arm,
                current=current,best=best,stock_us=S.median(values['stock']),packed_us=S.median(values['packed']),us=S.median(b),
                vs_current=S.median(ratio(current)),vs_stock=S.median(ratio('stock')),vs_packed=S.median(ratio('packed')),vs_best=S.median(r),
                p10=S.quantiles(r,n=10,method='inclusive')[0],pairs=len(r),hits=sum(x>=1.05 for x in r)))
    return output
if __name__=='__main__':
    rows=[r for n in sys.argv[2:] for r in parse(Path(n),int(sys.argv[1]))]
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)