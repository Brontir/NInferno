"""Recompute the equal-weight width and cache summaries from event samples."""
import collections
import csv
import math
import re
import statistics
import sys
from pathlib import Path

gm = statistics.geometric_mean
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("run gpu scope h band cache count stock_us fastest_us w4_us vs_stock vs_fastest min_vs_fastest vs_w8".split())
for p in sorted(Path("samples").glob("*/*/*/data.csv")):
    _, run, gpu, scope, _ = p.parts
    check = p.with_name("check.log").read_text()
    sms = int(re.search(r"sms=(\d+)", check)[1])
    assert "error:" not in check
    assert check.count("exact ok") == (44 if scope == "shape" else 12), p
    if scope == "up":
        assert p.parents[1].joinpath("weights.log").read_text().count("verified ") == 3
        if run != "screen":
            proof = p.parents[1].joinpath("dispatch.log").read_text()
            assert proof.count("byte exact paired graph") == 16 and "failures=0" in proof
    groups = collections.defaultdict(lambda: collections.defaultdict(dict))
    for row in csv.DictReader(p.open()):
        key = int(row["hidden"]), int(row["T"]), row["cache"]
        x = groups[key][row["label"]]
        trial = int(row["trial"])
        assert trial not in x
        x[trial] = float(row["us"])
    assert len(groups) == (80 if scope == "shape" else 24), p
    agg = collections.defaultdict(list)
    for (h, t, cache), arms in groups.items():
        labels = {"stock", "w4", "w8"}
        if scope != "shape":
            labels.add("w16")
        if scope != "chain":
            labels.update(("simt", "wide", "tile8", "tile16"))
            if t <= 8:
                labels.add("tile8same")
            if t <= 4:
                labels.add("tile4x8")
        assert set(arms) == labels, (p, t, set(arms)^labels)
        n = 10 if scope == "shape" else 14 if run == "screen" else 26 if run == "holdout" else 24
        assert all(set(a) == set(range(n)) for a in arms.values())
        assert all(v > 0 and math.isfinite(v) for a in arms.values() for v in a.values())
        us = {a:statistics.median(x.values()) for a,x in arms.items()}
        changed = h > 1024 and t > 4 and h//32 > sms
        if not changed:
            assert scope == "shape"
            continue
        band = "5-8" if t <= 8 else "9-11" if t < 12 else "12-16"
        best = min(v for a,v in us.items() if a not in ("w4", "w8", "w16"))
        for c in ("all", cache):
            for b in (["5-16", band] + (["9-16"] if t > 8 else []) + (["retained"] if band != "9-11" else [])):
                for size in ([h,0] if scope == "shape" else [h]):
                    agg[size,b,c].append((us["stock"],best,us["w4"],us["w8"]))
    for (h,band,cache), cells in sorted(agg.items()):
        s,b,w,v = map(gm,zip(*cells))
        numbers = (s,b,w,s/w,b/w,min(x[1]/x[2] for x in cells),v/w)
        out.writerow([run,gpu,scope,h or "pool",band,cache,len(cells),*[f"{v:.5f}" for v in numbers]])
