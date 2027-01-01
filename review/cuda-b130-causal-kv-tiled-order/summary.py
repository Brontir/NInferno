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


print("# Paged KV moves after side drafts")
print(
    "\nTimes and paired gains are independent medians. Forced includes a grid-constant argument control. Other trial is the fastest remaining experiment in each pair or the forced minimum in the first screen."
)
for stage, name in [
    ("tiled", "Final"),
    ("short", "Single-mask screen"),
    ("move", "Initial screen"),
]:
    for arm in ("tiled", "mapped", "short"):
        data = [r for r in rows if r["stage"] == stage and r["arm"] == arm]
        if not data:
            continue
        head(name + " / " + arm)
        real = [r for r in data if 4 <= int(r["batch"]) <= 8]
        show("B4-8", real)
        group(real, "", "gpu")
        model_rows = [
            r for r in real if (int(r["layers"]), int(r["heads"])) in [(10, 2), (16, 4)]
        ]
        for tag, subset in [
            ("35B-A3B", [r for r in model_rows if r["layers"] == "10"]),
            ("27B dense", [r for r in model_rows if r["layers"] == "16"]),
            ("Model shapes", model_rows),
        ]:
            show(tag, subset)
            show(tag + " active", [r for r in subset if int(r["active"])])
            show(tag + " masked", [r for r in subset if not int(r["active"])])

        group(real, "B", "batch")
        group(real, "Mode ", "mode")
        active = [r for r in real if int(r["active"])]
        show("Active", active)
        group(active, "Active ", "gpu")
        group(active, "Active B", "batch")
        masked = [r for r in real if not int(r["active"])]
        show("Masked", masked)
        group(masked, "Masked ", "gpu")
        for code in sorted({tuple(r[k] for k in "k v ks vs".split()) for r in real}):
            show(
                "/".join(code),
                [r for r in real if tuple(r[k] for k in "k v ks vs".split()) == code],
            )
        outside = [r for r in data if r not in real]
        show("Other", outside)
        group(outside, "B", "batch")
