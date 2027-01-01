"""Medians over unique workload cells in each independent timing packet."""

from pathlib import Path
import csv
from statistics import median

root = Path(__file__).parent
rows = list(csv.DictReader((root / "cells.csv").open()))


def head(title):
    print("\n### " + title + "\n")
    print(
        "|Workload|Cases|Before us|Forced us|After us|Gain|vs forced|At least 5% vs forced|Worst vs forced|vs other trial|"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def show(name, data):
    if not data:
        return

    def series(col):
        return [float(x[col]) for x in data]

    u, b, c = [median(series(s + "_us")) for s in ("before", "forced", "after")]
    g, f, a = [series(k + "_pct") for k in ("gain", "forced", "alternate")]
    print(
        f"|{name}|{len(data)}|{u:.3f}|{b:.3f}|{c:.3f}|{median(g):+.2f}%|{median(f):+.2f}%|{sum(z >= 5 for z in f)}|{min(f):+.2f}%|{median(a):+.2f}%|"
    )


def group(data, name, field):
    keys = sorted(
        {x[field] for x in data}, key=lambda v: int(v) if v.isdecimal() else v
    )
    for k in keys:
        show(name + k.replace("_", " "), [x for x in data if x[field] == k])


print("# Inkling 2 attention preparation with direct K/V writes")
print(
    "\nTimes and ratios are independent medians. Positive means faster. Forced is the faster existing alternative on each pair. Other trial is the fastest remaining experiment on the same pair."
)
for stage, name in [
    ("gains", "Public clip tables"),
    ("direct", "Direct-write screen"),
    ("stripe", "Paired Q and relative screen"),
]:
    for arm in ("direct", "solo", "paired_cache", "paired"):
        data = [r for r in rows if r["stage"] == stage and r["arm"] == arm]
        if not data:
            continue
        head(name + " / " + arm)
        real = [r for r in data if int(r["t"]) * int(r["b"]) > 128]
        repeats = [x for x in real if x["gpu"].endswith("_repeat")]
        real = [x for x in real if x not in repeats]
        show(stage, real)
        group(real, "", "gpu")
        group(real, "B", "b")
        group(real, "T", "t")
        for full, tag in [("0", "Sliding"), ("1", "Full")]:
            q = [r for r in real if r["full"] == full]
            show(tag, q)
            group(q, tag + " ", "gpu")
        for paged, tag in [("0", "Ring"), ("1", "Paged")]:
            q = [r for r in real if r["paged"] == paged]
            show(tag, q)
        group([r for r in real if r["t"] == "4096"], "T4096 ", "gpu")
        group(repeats, "Repeat ", "gpu")
        show("Bypass", [r for r in data if int(r["t"]) * int(r["b"]) <= 128])
