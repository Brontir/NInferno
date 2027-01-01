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


print("# Query-only normalization and rotation")
print(
    "\nAll times and gains are independent medians. Positive means faster. Other trial is the opposite 4/8-warp launch, or the fastest other experiment in the pilot."
)
for stage, title in (("qproof", "Repeated buffers"), ("qrot", "Rotating addresses")):
    data = [x for x in rows if x["stage"] == stage]
    if not data:
        continue
    head(title)
    show(stage, data)
    group(data, "", "gpu")
    group(data, "D", "d")
    group(data, "CTA ", "arm")
    group(data, "H", "heads")
    real = [x for x in data if x["heads"] == "8"]
    show("H8 all", real)
    group(real, "H8 ", "gpu")
    group(real, "H8 T", "tokens")
    common = [x for x in real if int(x["tokens"]) <= 64]
    show("H8 T<=64", common)
    group(common, "H8 T<=64 ", "gpu")
    group(common, "H8 T<=64 D", "d")
    show("H8 T>64", [x for x in real if int(x["tokens"]) > 64])
    group(real, "H8 turned ", "turned")
    head(title + ", worst five plus all losses to forced")
    for i, x in enumerate(sorted(data, key=lambda x: float(x["forced_pct"]))):
        if i >= 5 and float(x["forced_pct"]) >= 0:
            break
        show(
            "{gpu} D{d} H{heads} T{tokens} turned {turned} {arm}".format(**x).replace(
                "_", " "
            ),
            [x],
        )
head("Exploratory screen with guarded rows")
data = [x for x in rows if x["stage"] == "qpilot"]
for d in ("256", "512"):
    for part in (0, 1):
        split = [x for x in data if x["d"] == d and int(int(x["tokens"]) > 64) == part]
        group(split, "D" + d + (" T>64 " if part else " T<=64 "), "arm")
