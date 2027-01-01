"""Summarize warm and rotating calls separately, without mixing repeated cards."""

import csv
from pathlib import Path
from statistics import median

root = Path(__file__).parent
rows = list(csv.DictReader((root / "cells.csv").open()))


def head(msg):
    print("\n### " + msg + "\n")
    print(
        "|Slice|Cells|Before us|Forced us|After us|Gain|vs forced|vs forced + short|>=5% vs forced|Worst vs flat|Worst vs forced|vs all other arms|"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def show(name, data):
    if not data:
        return
    col = lambda k: [float(r[k]) for r in data]
    us = [median(col(k + "_us")) for k in ["before", "forced", "after"]]
    v, b, x, t = [col(k + "_pct") for k in ["gain", "forced", "with_short", "trial"]]
    print(
        f"|{name}|{len(data)}|{us[0]:.3f}|{us[1]:.3f}|{us[2]:.3f}|{median(v):+.2f}%|"
        f"{median(b):+.2f}%|{median(x):+.2f}%|{sum(z >= 5 for z in b)}|{min(v):+.2f}%|{min(b):+.2f}%|{median(t):+.2f}%|"
    )


def group(data, key):
    for k in sorted(set(map(key, data))):
        show(k, [r for r in data if key(r) == k])


print("# Separate GeGLU on thin rows")
print(
    "\nAll times and gains are independent medians. Positive means faster. Groups weight cells equally. The full rotations and their follow-up are independent tables. The last column also admits experimental arms."
)
for stage, title in [
    ("hold", "Eight rotating addresses"),
    ("rotate", "Full rotation through the 35 or 42 slices"),
    ("mixed", "Reused gate and output addresses over all multiplier slices"),
    ("held", "Shared scratch, independent GPUs under the next master"),
    ("chat", "Prompt trimmed by the last owning attention layer"),
    ("extra", "Appendix, independent repeat of full rotation"),
]:
    data = [r for r in rows if r["stage"] == stage and r["arm"] == "slices"]
    if not data:
        continue
    head(title)
    show(stage, data)
    group(data, lambda r: r["gpu"])
    group(data, lambda r: "W" + r["width"])
    real = [r for r in data if r["width"] == "256" and r["slices"] != "1"]
    show(stage + " W256 padded", real)
    group(real, lambda r: "W256 " + r["gpu"])
    group(real, lambda r: "W256 x " + r["slices"])
    for t in sorted(set(int(r["tokens"]) for r in real)):
        show("W256 T" + str(t), [r for r in real if int(r["tokens"]) == t])
    show("W256 T<=257", [r for r in real if int(r["tokens"]) <= 257])
    show("W256 T>=1024", [r for r in real if int(r["tokens"]) >= 1024])
    if stage == "hold":
        group([r for r in data if r["slices"] == "1"], lambda r: "dense W" + r["width"])
    head(title + ", losses vs fastest existing grid")
    losses = sorted(data, key=lambda r: float(r["forced_pct"]))
    for r in losses:
        if float(r["forced_pct"]) < 0:
            show("{gpu} W{width} T{tokens} x{slices}".format(**r), [r])
head("All shared scratch trials, separate cohorts above")
data = [r for r in rows if r["stage"] in ("held", "mixed") and r["arm"] == "slices"]
show("Shared scratch", data)
group(data, lambda r: "Shared RTX " + r["gpu"][4] + "0 series")
for t in sorted(set(int(r["tokens"]) for r in data)):
    show("Shared T" + str(t), [r for r in data if int(r["tokens"]) == t])
head("Synchronized exploratory screen, width 256 only")
group(
    [r for r in rows if r["stage"] == "sync" and r["width"] == "256"],
    lambda r: r["arm"],
)
