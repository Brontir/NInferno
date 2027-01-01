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
        show(name + k.removesuffix("_repeat").replace("_", " "), [x for x in data if x[field] == k])


print("# Gemma 4 vision QKV preparation")
print(
    "\nTimes and ratios are independent medians. Positive means faster. Forced uses the faster of the stock four-head tile and the previous generic kernel on each pair. Other trial uses the fastest remaining experiment. Confirmation rows above the bypass section cover the dispatch rule. The screen keeps all lengths."
)
for stage, name in [("brace", "Four rotating inputs"), ("axial", "Screen")]:
    for arm in ("held", "reload", "four", "eight"):
        allrows = [r for r in rows if r["stage"] == stage and r["arm"] == arm]
        repeats = [r for r in allrows if "_repeat" in r["gpu"]]
        data = [r for r in allrows if r not in repeats and r["active"] != "0"]
        skipped = [r for r in allrows if r not in repeats and r["active"] == "0"]
        if not data:
            continue
        head(name + " / " + arm)
        show(stage, data)
        group(data, "", "gpu")
        for p, tag in [("0", "Separate"), ("1", "Packed")]:
            show(tag, [r for r in data if r["packed"] == p])
        for h in ("12", "16", "7", "15"):
            focus = [r for r in data if r["h"] == h]
            if not focus:
                continue
            base = "D" + focus[0]["d"] + " H" + h
            show(base, focus)
            group(focus, base + " ", "gpu")
            if h in ["12", "16"]:
                group(focus, base + " P", "t")
            group([r for r in focus if r["t"] == "2304"], base + " P2304 ", "gpu")
        show("Bypass", skipped)
        group(skipped, "Bypass ", "gpu")
        group([r for r in repeats if r["active"] != "0"], "Repeat ", "gpu")
        group([r for r in repeats if r["active"] == "0"], "Repeat bypass ", "gpu")
