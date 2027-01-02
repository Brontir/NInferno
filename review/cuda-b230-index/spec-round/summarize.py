"""Recompute the equal-weight geometric means and conservative control."""
from collections import defaultdict
from statistics import median, geometric_mean
from pathlib import Path
import csv
import sys

def summarize(rows, all_primary=True):
    cells = defaultdict(list)
    for row in rows:
        key = (row["phase"], row["gpu"], row["cuda"], row["case"], row["cold"], row["regime"])
        cells[key].append(row)
    data = defaultdict(list)
    for (phase, gpu, cuda, case, cold, regime), records in sorted(cells.items()):
        n = len(records)
        assert sorted(int(r["pair"]) for r in records) == list(range(n))
        if all_primary:
            assert n == (5 if phase == "screen" else 11)
        def mid(k):
            return median(float(r[k]) for r in records)
        b = mid("before_us")
        a = mid("after_us")
        paired = median(float(r["before_us"]) / float(r["after_us"]) for r in records)
        strict = median(min(float(r["before_first"]),float(r["before_second"])) /
                        float(r["after_us"]) for r in records)
        tags = [regime]
        if regime!="primary" and records[0]["primary"] == "1":
            tags.append("primary")
        for tag in tags:
            for model, compiler in [(gpu, cuda), ("Pooled", "-")]:
                data[phase, tag, model, compiler].append((b,a,paired,strict,gpu,case))
    out = []
    for (phase, tag, gpu, compiler), items in sorted(data.items()):
        b,a,ps,ss,_,_ = zip(*items)
        worst = min(items,key=lambda x:x[3])
        out.append(dict(phase=phase,regime=tag,gpu=gpu,cuda=compiler,before=geometric_mean(b),
                        after=geometric_mean(a),paired=geometric_mean(ps),strict=geometric_mean(ss),
                        wins=sum(x>=1.05 for x in ss),cells=len(ss),loss=sum(x<1 for x in ss),
                        floor=min(ss),worst_gpu=worst[4],worst_case=worst[5]))
    return out


def run(rows):
    for candidate in ("narrow","direct","pairgroup"):
        sample = [r for r in rows if r["candidate"]==candidate]
        for axis in ("groups","path","support","mode"):
            sub = []
            for r in sample:
                vocab,b,k,mode,cap=map(int,r["case"].split("_"))
                group = ("singleton" if cap==1 else "short" if cap<=8 else "wide")
                if axis=="path":
                    busy = ((vocab+16383)//16384)*b*(k+1)>=256
                    group += ("_512" if busy else "_1024")
                elif axis=="support":
                    group = "k_"+str(cap)
                elif axis=="mode":
                    group += "_m"+str(mode)
                sub.append(dict(r,regime=group,primary="0"))
            for line in summarize(sub):
                yield dict(candidate=candidate,axis=axis,**line)





def probe(gpu,cuda,rows):
    """Check all 576 cases of each arm before reporting the 33 and 64 subsets."""
    assert len(rows)==3*576*19
    assert all(r["seed"]=="16547" and r["cold"]=="0" for r in rows)
    checks=defaultdict(list)
    for r in rows:
        for arm in ("before","after"):
            x=float(r[arm+"_first"])
            y=float(r[arm+"_second"])
            mean=float(r[arm+"_us"])
            assert x>0 and y>0 and abs((x+y)*.5-mean)<=1e-6*mean
        checks[r["candidate"],r["case"]].append(int(r["pair"]))
    assert all(sorted(v)==list(range(19)) for v in checks.values())
    for arm in ("narrow","direct","pairgroup"):
        sub=[dict(r,gpu=gpu,cuda=cuda,phase="repeat",primary="0",
                  regime=r["case"].split("_")[-1]) for r in rows if r["candidate"]==arm]
        assert len(sub)==576*19
        data=summarize(sub,all_primary=False)
        for v in data:
            if v["gpu"]==gpu and v["regime"] in ("33","64"):
                assert v["cells"]==(32 if v["regime"]=="33" else 80)
                yield dict(gpu=gpu,cuda=cuda,seed=16547,pairs=19,candidate=arm,
                           support=v["regime"],**{k:v[k] for k in (
                           "before","after","paired","strict","loss","cells","floor","worst_case")})

if __name__=="__main__":
    if len(sys.argv)>1:
        gpu,cuda,path=sys.argv[1:]
        with Path(path).open(newline="") as src:
            result = list(probe(gpu,cuda,list(csv.DictReader(src))))
    else:
        with Path(__file__).with_name("results.csv").open(newline="") as src:
            result = list(run(list(csv.DictReader(src))))
    writer = csv.DictWriter(sys.stdout,fieldnames=result[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
