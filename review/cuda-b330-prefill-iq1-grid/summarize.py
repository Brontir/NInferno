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
            assert n == (5 if phase == "screen" else 19 if phase == "integration-repeat" else 11)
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

if __name__=="__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("results.csv")
    with path.open(newline="") as src:
        result = summarize(csv.DictReader(src))
    writer = csv.DictWriter(sys.stdout,fieldnames=result[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
