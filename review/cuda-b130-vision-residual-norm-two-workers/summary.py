"""Medians over unique workload cells in each independent timing packet."""

from pathlib import Path
import csv
from statistics import median

root = Path(__file__).parent
rows = list(csv.DictReader((root / "cells.csv").open()))


def head(title):
    print("\n### " + title + "\n")
    print("|Workload|Cases|Before us|After us|Gain|At least 5%|Worst|vs other trial|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")


def show(name, data):
    if not data:
        return

    def series(col):
        return [float(x[col]) for x in data]

    u, c = [median(series(s + "_us")) for s in ("before", "after")]
    g, a = [series(k + "_pct") for k in ("gain", "alternate")]
    print(
        f"|{name}|{len(data)}|{u:.3f}|{c:.3f}|{median(g):+.2f}%|{sum(z >= 5 for z in g)}|{min(g):+.2f}%|{median(a):+.2f}%|"
    )


def group(data, name, field):
    keys = sorted(
        {x[field] for x in data}, key=lambda v: int(v) if v.isdecimal() else v
    )
    for k in keys:
        show(
            name + k.removesuffix("_repeat").replace("_", " "),
            [x for x in data if x[field] == k],
        )


print("# Gemma 4 vision residual and normalization")
print(
    "\nTimes and ratios are independent medians. Positive means faster. Other trial is the fastest remaining experiment in each pair. Main rows cover native BF16 (SM80+) and D512 through D1280 in multiples of 64 with d times patches at most 1048576. Kept stock rows show what forcing the experiment on bypasses would cost. Repeats are separate."
)
for stage, name in [
    ("aligned", "Pitch confirmation"),
    ("bound", "Boundary holdout"),
    ("narrow", "Fixed buffers"),
    ("rotate", "Rotating branches"),
    ("vision", "Barrier screen"),
    ("packed", "BF16 sum screen"),
]:
    for arm in ("pair", "packed", "compact", "wide", "fold", "narrow"):
        data = [r for r in rows if r["stage"] == stage and r["arm"] == arm]
        if not data:
            continue
        head(name + " / " + arm)
        repeated = [r for r in data if "_repeat" in r["gpu"]]
        unique = [r for r in data if r not in repeated]

        def admit(r):
            return (
                int(r["sm"]) >= 80
                and int(r["d"]) % 64 == 0
                and int(r["d"]) <= 1280
                and int(r["d"]) * int(r["t"]) <= 1048576
            )

        data = [r for r in unique if admit(r)]
        skipped = [r for r in unique if not admit(r)]
        show(stage, data)
        group(data, "", "gpu")
        group(data, "D", "d")
        group(data, "P", "t")
        focus = [r for r in data if r["d"] == "1152"]
        group(focus, "D1152 ", "gpu")
        unit = [r for r in focus if r["norm"] == "1"]
        show("D1152 norm", unit)
        show("D1152 last", [r for r in focus if r["norm"] == "0"])
        group(unit, "Norm ", "gpu")
        group(unit, "Norm P", "t")
        for gpu in sorted(set(r["gpu"] for r in unit)):
            q = [r for r in unit if r["gpu"] == gpu]
            show(
                "Norm P2304 " + gpu.replace("_", " "),
                [r for r in q if r["t"] == "2304"],
            )

        show("Kept ragged pitch", [r for r in skipped if int(r["d"]) % 64])
        show("Kept stock", skipped)
        group(skipped, "Kept stock ", "gpu")
        show("Kept D1152", [r for r in skipped if r["d"] == "1152"])
        group([r for r in skipped if r["d"] == "1152"], "Kept D1152 ", "gpu")
        group([r for r in repeated if admit(r)], "Repeat ", "gpu")
        group([r for r in repeated if not admit(r)], "Repeat bypass ", "gpu")
