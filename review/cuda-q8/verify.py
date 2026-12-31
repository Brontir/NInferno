"""Independently recompute the primary Q8 paired comparisons using Python 3."""
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
headers = ["run", "gpu", "test", "T", "scope", "control", "before_us", "after_us",
           "speedup", "stock_us", "vs_stock", "at_least_5pct"]

def rows(path):
    case = path.parent
    run, gpu, test = case.parts[-3:]
    assert (case / "test.rc").read_text().strip() == "0"
    fast = test == "fasttest"
    log = (case / ("data.log" if fast else "check.log")).read_text()
    n = 24 if fast else 20
    if fast:
        assert "PASS all 16" in log and "FAIL" not in log and "seed=286951" in log
        assert log.count("oracle_abs=") == 16
    else:
        assert "seed=1802331" in log
        assert log.count("exact ok") >= 14
        assert max(float(v) for v in re.findall(r"max_scaled=([^ ]+)", log)) < .006
    data = defaultdict(lambda: defaultdict(dict))
    for row in csv.DictReader(path.open()):
        t, cache = int(row["T"]), row["cache"]
        if fast:
            assert row["seed"] == "286951"
            i, label = int(row["turn"]), row["trial"]
        else:
            assert int(row["hidden"]) == 2048
            i, label = int(row["trial"]), row["label"]
        draw = data[t, cache][i]
        assert label not in draw
        draw[label] = float(row["us"])
        assert 0 < draw[label] < 1000 and math.isfinite(draw[label])
    assert len(data) == (32 if fast else 28)
    for (t, cache), draws in sorted(data.items()):
        assert set(draws) == set(range(n))
        assert all(list(draws[i]) == list(draws[i+1])[::-1] for i in range(0,n,2))
        assert all(set(v) == set(draws[0]) for v in draws.values())
        if fast:
            new = "route"
            controls = set(draws[0]) - {new}
            assert controls in ({"stock"}, {"stock","separate"})
            series = {key: [(draws[i][key] + draws[i+1][key]) / 2 for i in range(0,n,2)]
                      for key in draws[0]}
        else:
            new = "final" if test == "xup" else "packet"
            controls = set(draws[0]) - {new, "other"}
            assert controls - {'tile8same','tile4x8'} == ({"stock","tile8","tile16","wide","simt"} if test == "xup" else {"stock"})
            series = {key: [draws[i][key] for i in range(n)] for key in draws[0]}
        m = {key: median(seq) for key,seq in series.items()}
        best = min(sorted(controls), key=lambda k: (m[k],k != "stock"))
        def ratio(key):
            if fast:
                return median(x/y for x,y in zip(series[key],series[new]))
            return m[key]/m[new]
        yield [run,gpu,test,t,cache,best,m[best],m[new],ratio(best),m["stock"],
               ratio("stock"),int(ratio(best)>=1.05)]

def main():
    for path in sorted((root / "raw").glob("*/*/*/test.log")):
        log = path.read_text()
        assert "failures=0" in log and (path.parent / "test.rc").read_text().strip() == "0"
        if path.parent.name == "publicq":
            assert log.count("byte exact paired graph") == 16
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(headers)
    groups = defaultdict(list)
    for path in sorted((root / "raw").glob("*/*/*/data.csv")):
        if path.parent.name not in ("xup","xchain","fasttest"):
            continue
        for line in rows(path):
            writer.writerow(line)
            run, gpu, test, t, scope = line[:5]
            if test == "fasttest":
                test += "-" + scope + ("-T1-8" if t<=8 else "-T9-16")
            groups[run,gpu,test].append(line)
    assert groups
    for key,group in sorted(groups.items()):
        med = [median(x[i] for x in group) for i in (6,7,8)]
        print(*key, " ".join(f"{v:.5f}" for v in med),
              f"{sum(x[-1] for x in group)}/{len(group)}", file=sys.stderr)

if __name__ == "__main__":
    main()
