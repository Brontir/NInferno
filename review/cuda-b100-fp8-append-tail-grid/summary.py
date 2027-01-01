"""Summarize every cell in cells.csv, including all bypass regions and the weakest cells."""

import csv
from pathlib import Path
from statistics import median

root = Path(__file__).parent
rows = list(csv.DictReader((root / "cells.csv").open()))
g = (root / "kits/gfinal.tgz").is_file()
order = ["g64", "gproof", "gfinal"] if g else ["e4", "e4grid", "fproof"]
eligible = lambda r: int(r["eligible"])
repeat = [r for r in rows if r["gpu"].endswith("_repeat")]
test = [r for r in rows if r["kit"] == order[-1] and r not in repeat]
selected = list(filter(eligible, test))


def section(name):
    print("\n### " + name)
    print("\n|Group|Cells|Dispatch us|Forced best us|Target us|vs dispatch|vs forced best|>=5% vs dispatch|>=5% vs best|Min vs best|vs all other arms|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def show(name, data):
    if not data:
        return
    col = lambda k: [float(r[k]) for r in data]
    us = [median(col(k + "_us")) for k in ("before", "best", "after")]
    gain, best, trial = map(col, ("gain_pct", "best_pct", "trial_pct"))
    score = lambda v: sum(x >= 5 for x in v)
    print(
        f"|{name}|{len(data)}|{us[0]:.3f}|{us[1]:.3f}|{us[2]:.3f}|"
        f"{median(gain):+.2f}%|{median(best):+.2f}%|{score(gain)}|{score(best)}|"
        f"{min(best):+.2f}%|{median(trial):+.2f}%|"
    )


def by(data, key):
    for x in sorted(set(key(r) for r in data)):
        show(x, [r for r in data if key(r) == x])


print("# Standalone D256 " + ("INT8 G64" if g else "FP8 E4M3") + " append")
print("\nEach cell has equal weight. Times and ratios are independent medians. Positive means faster. The forced minimum may use a schedule the dispatcher would not pick. The last column also allows experimental arms.")
section("Final admitted cells")
show("All", selected)
by(selected, lambda r: r["gpu"])
section("Final admitted cells by input")
by(selected, lambda r: "KV " + r["h"])
by(selected, lambda r: "B" + r["b"] + " mode " + r["kind"])
by(selected, lambda r: "pad " + r["pad"])
show("T>8", [r for r in selected if int(r["t"]) > 8])
for t in [1, 2, 4, 8, 9, 17, 64, 80, 128, 129, 256, 1024, 4096]:
    show("T" + str(t), [r for r in selected if int(r["t"]) == t])
section("Final unchanged schedule and code")
bypass = [r for r in test if not eligible(r)]
show("All", bypass)
by(bypass, lambda r: r["gpu"])
by(bypass, lambda r: "prior " + r["base"])
section("Earlier comparisons")
for kit in order[:-1]:
    early = [r for r in rows if r["kit"] == kit]
    for state, name in [(True, "in"), (False, "out")]:
        show(kit + " " + name, [r for r in early if bool(eligible(r)) == state])
    by(list(filter(eligible, early)), lambda r: kit + " " + r["gpu"])
section("Every final admitted row below +5% against the forced minimum")
weak = [r for r in selected if float(r["best_pct"]) < 5]
for r in sorted(weak, key=lambda x: float(x["best_pct"])):
    show("{gpu} H{h} B{b} M{kind} T{t} pad{pad}".format(**r), [r])

if repeat:
    section("Same-seed RTX 5060 Ti repeat, excluded from main aggregates")
    show("Repeat admitted", list(filter(eligible, repeat)))
    show("Repeat bypass", [r for r in repeat if not eligible(r)])
    for r in repeat:
        if eligible(r) and float(r["best_pct"]) < 5:
            show("{gpu} H{h} B{b} M{kind} T{t} pad{pad}".format(**r), [r])
