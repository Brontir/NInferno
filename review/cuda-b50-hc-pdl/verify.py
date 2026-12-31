"""Read the raw HC PDL samples. No CUDA installation needed for this check."""
import collections
import csv
import math
import re
import statistics
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O")
gm = statistics.geometric_mean
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("run gpu sms scope band cache count stock_us fastest_us p8_us vs_stock vs_fastest min_vs_fastest vs_plain8 vs_prefetch4".split())
for p in sorted(Path("samples").glob("*/*/*/data.csv")):
    _, run, gpu, scope, _ = p.parts
    check = p.with_name("check.log").read_text()
    sms = int(re.search(r"sms=(\d+)", check)[1])
    assert "error:" not in check and check.count("exact ok") == 12, p
    if scope == "up":
        assert p.parents[1].joinpath("weights.log").read_text().count("verified ") == 3
        if run != "screen":
            proof = p.parents[1].joinpath("dispatch.log").read_text()
            assert proof.count("byte exact paired graph") == 16 and "failures=0" in proof
    groups = collections.defaultdict(lambda: collections.defaultdict(dict))
    for row in csv.DictReader(p.open()):
        assert int(row["hidden"]) == 2048
        key = int(row["T"]), row["cache"]
        x = groups[key][row["label"]]
        trial = int(row["trial"])
        assert trial not in x
        x[trial] = float(row["us"])
    assert set(groups) == {(t,c) for t in range(5,17) for c in ("cold","warm")}, p
    agg = collections.defaultdict(list)
    for (t, cache), arms in groups.items():
        labels = {"stock", "w4", "w8", "p4", "p8"}
        if scope == "chain":
            if run != "screen":
                labels.add("mma8")
        else:
            labels.update(("simt", "wide", "tile8", "tile16"))
            if t <= 8:
                labels.add("tile8same")
        assert set(arms) == labels, (p, t, set(arms)^labels)
        n = 14 if run == "screen" else 22 if run == "holdout" else 24
        assert all(set(a) == set(range(n)) for a in arms.values())
        assert all(v > 0 and math.isfinite(v) for a in arms.values() for v in a.values())
        us = {a:statistics.median(x.values()) for a,x in arms.items()}
        band = "5-8" if t <= 8 else "9-16"
        best = min(v for a,v in us.items() if a not in ("w4", "w8", "p4", "p8"))
        for c in ("all", cache):
            agg[band,c].append((us["stock"],best,us["p8"],us["w8"],us["p4"]))
    for (band,cache), cells in sorted(agg.items()):
        s,b,w,v,f = map(gm,zip(*cells))
        numbers = (s,b,w,s/w,b/w,min(x[1]/x[2] for x in cells),v/w,f/w)
        out.writerow([run,gpu,sms,scope,band,cache,len(cells),*[f"{v:.5f}" for v in numbers]])
