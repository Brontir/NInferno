"""Control costs on the two confirmation seeds, kept separate from the screen."""
from pathlib import Path
from statistics import geometric_mean as gm
import csv
import sys
here=Path(__file__).parent
def compare(cells):
    by={}
    for c in cells:
        if c["seed"] not in ("937","16547"):
            continue
        cap=int(c["case"].split("_")[-1])
        tags=["all","singleton" if cap==1 else "short" if cap<=8 else "wide"]
        if cap in (33,64):tags.append("cap"+str(cap))
        for tag in tags:
            for gpu in ("Pooled",c["gpu"]):
                by.setdefault((c["arm"],gpu,c["seed"],tag),[]).append(c)
    for state,base,new in [("standalone","narrow","once"),("with2784","pairnarrow","paironce")]:
        for gpu in sorted({k[1] for k in by}):
            for tag in ("all","short","singleton","wide","cap33","cap64"):
                record=dict(stage=state,gpu=gpu,group=tag)
                old=[]
                updated=[]
                relative=[]
                direct=[]
                for seed in ("937","16547"):
                    before=by[base,gpu,seed,tag]
                    after=by[new,gpu,seed,tag]
                    assert sorted((c["gpu"],c["case"]) for c in before)==sorted(
                        (c["gpu"],c["case"]) for c in after)
                    a=gm(float(c["paired"]) for c in before)
                    b=gm(float(c["paired"]) for c in after)
                    candidate=gm(float(c["after"]) for c in after)
                    original=gm(float(c["after"]) for c in before)
                    record["cells_"+seed]=len(before)
                    record["orig_"+seed]=a
                    record["update_"+seed]=b
                    record["normalized_"+seed]=b/a
                    record["direct_"+seed]=original/candidate
                    old.append(a)
                    updated.append(b)
                    relative.append(b/a)
                    direct.append(original/candidate)
                for key,ratios in [("orig",old),("update",updated),("normalized",relative),("direct",direct)]:
                    record[key+"_gm"]=gm(ratios)
                    record[key+"_worst_time_pct"]=100*(1/min(ratios)-1)
                    record[key+"_sustained_time_pct"]=100*(1/max(ratios)-1)
                yield record
if __name__=="__main__":
    with (here/"cells.csv").open(newline="") as src:
        result=list(compare(csv.DictReader(src)))
    wr=csv.DictWriter(sys.stdout,fieldnames=result[0].keys(),lineterminator="\n")
    wr.writeheader()
    wr.writerows(result)
