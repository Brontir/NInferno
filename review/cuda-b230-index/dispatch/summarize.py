"""Convert a full harness run to one median per variant and case, then summarize across cases."""
from collections import defaultdict
from statistics import median, geometric_mean
from pathlib import Path
import math
import csv
import sys

def reduce_samples(rows,gpu,cuda):
    groups=defaultdict(list)
    for r in rows:
        for side in ("before","after"):
            x=float(r[side+"_first"])
            y=float(r[side+"_second"])
            assert x>0 and y>0 and math.isclose((x+y)*.5,float(r[side+"_us"]),rel_tol=1e-6)
        assert r["cold"]=="0"
        groups[r["seed"],r["candidate"],r["case"]].append(r)
    seeds={k[0] for k in groups}
    assert len(seeds)==1
    seed=next(iter(seeds))
    assert len(groups)==576*(7 if seed=="17" else 4)
    for (seed,arm,case),samples in groups.items():
        n={"17":5,"937":11,"16547":19}[seed]
        assert sorted(int(r["pair"]) for r in samples)==list(range(n))
        def mid(k):
            return median(float(r[k]) for r in samples)
        paired=median(float(r['before_us']) / float(r['after_us']) for r in samples)
        strict=median(min(float(r['before_first']),float(r['before_second'])) /
                      float(r['after_us']) for r in samples)
        yield dict(seed=seed,pairs=n,gpu=gpu,cuda=cuda,arm=arm,case=case,
                   before=mid("before_us"),after=mid("after_us"),paired=paired,strict=strict)

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        v,b,k,m,cap=map(int,r["case"].split("_"))
        path="singleton" if cap==1 else "short" if cap<=8 else "wide"
        busy=((v+16383)//16384)*b*(k+1)>=256
        for tag in [path,path+("_512" if busy else "_1024"),"cap"+str(cap)]:
            for gpu in ("Pooled",r["gpu"]):
                groups[r["seed"],r["arm"],gpu,tag].append(r)
    for (seed,arm,gpu,tag),rr in sorted(groups.items()):
        def gm(k):
            return geometric_mean(float(r[k]) for r in rr)
        worst=min(rr,key=lambda r:float(r['strict']))
        yield dict(seed=seed,arm=arm,gpu=gpu,group=tag,
                   before=gm("before"),after=gm("after"),paired=gm("paired"),strict=gm("strict"),
                   cells=len(rr),wins=sum(float(r['strict'])>=1.05 for r in rr),
                   loss=sum(float(r['strict'])<1 for r in rr),
                   floor=float(worst['strict']),worst_gpu=worst["gpu"],worst_case=worst["case"])

if __name__=="__main__":
    if len(sys.argv)>1:
        gpu,cuda,path=sys.argv[1:]
        with Path(path).open(newline="") as src:
            result=list(reduce_samples(csv.DictReader(src),gpu,cuda))
    else:
        with Path(__file__).with_name("cells.csv").open(newline="") as src:
            result=list(summarize(csv.DictReader(src)))
    wr=csv.DictWriter(sys.stdout,fieldnames=result[0].keys(),lineterminator="\n")
    wr.writeheader()
    wr.writerows(result)
