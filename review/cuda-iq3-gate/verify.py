"""Check balanced ABBA/BAAB samples and recompute per-cell IQ3 gate/up timings."""
import csv
import math
import sys
import re
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean

def parse(path):
    log = (path.parent / "checks.txt").read_text()
    assert "PASS iq3 gconfirm" in log and "FAIL" not in log and "MISMATCH" not in log
    checks = re.findall(r"cases=(\d+) checks=(\d+) mismatches=(\d+)",log)
    assert len(checks) == 48 and all(int(c)>0 and int(n)>0 and int(m)==0 for c,n,m in checks)
    data = defaultdict(dict)
    for x in csv.DictReader(path.open()):
        assert x["base"] == "A" and x["arm"] in {"S","F"} and int(x["seed"]) == 37381
        assert int(x["warm"]) == 0
        v = [float(x[a+"_us"]) for a in ("a1","a2","b1","b2")]
        assert all(math.isfinite(y) and 0 < y < 1e5 for y in v)
        a,b = sum(v[:2])/2, sum(v[2:])/2
        k = (x["layout"], x["real"], int(x["fmt"]), int(x["h"]), int(x["f"]),
             "repeat" if int(x["hot"]) else "skew" if int(x["skew"]) else "scatter",
             int(x["t"]), x["arm"])
        i = int(x["sample"])
        assert i not in data[k]
        data[k][i] = (a,b,a/b)
    assert len(data) == 510
    for key in sorted(data):
        layout, kind, fmt, h, f, route, t, arm = key
        assert set(data[key]) == set(range(11))
        if arm != "F":
            continue
        a,b,r = map(median,zip(*data[key].values()))
        control = key[:-1] + ("S",)
        direct = median(v[1] for v in data[control].values()) if control in data else None
        yield [path.parent.name,layout,kind,fmt,h,f,route,t,a,b,r,sum(v[2]>=1.05 for v in data[key].values()),direct,min(a,direct or a)/b]
    print(path.parent.name, "byte checks", sum(int(n) for _,n,_ in checks), file=sys.stderr)

def report(rows):
    groups = defaultdict(list)
    for row in rows:
        gpu,layout,kind,fmt,h,f,regime,t,*_ = row
        if kind == "actual" and layout == "plain" and fmt == 0:
            groups[gpu,regime].append(row)
        groups[gpu,"all"].append(row)
    for key,group in sorted(groups.items()):
        g = lambda i:geometric_mean(row[i] for row in group)
        print(*key, len(group), "GM %.4f -> %.4f us, %.5fx, min %.5fx, %.5fx vs incl signs" %
              (g(8),g(9),g(10),min(x[10] for x in group),g(13)),file=sys.stderr)

if __name__ == "__main__":
    files=sorted((Path(__file__).parent / "raw").glob("*/run.csv"))
    assert files
    rows=[row for path in files for row in parse(path)]
    report(rows)
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["gpu","bank","weights","format","H","F","routes","T","stock_us","new_us",
                     "paired_speedup","paired_ge_5pct","direct_mask_us","vs_best_including_mask"])
    writer.writerows(rows)
