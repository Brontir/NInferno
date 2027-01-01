"""Regenerate tables from cells.csv."""

from pathlib import Path
import csv
from statistics import median as md

rows = list(csv.DictReader((Path(__file__).parent / "cells.csv").open()))


def stats(name, s):
    if not s:
        return

    def m(field):
        return md(float(r[field]) for r in s)

    g = [float(r["forced_pct"]) for r in s]
    print(
        f"|{name}|{len(s)}|{m('before_us'):.3f}|{m('forced_us'):.3f}|{m('after_us'):.3f}|{m('gain_pct'):+.2f}%|{md(g):+.2f}%|{sum(v >= 5 for v in g)}|{min(g):+.2f}%|"
    )


def heading(name):
    print("\n### " + name + "\n")
    print(
        "|Workload|Cases|Current us|Fastest us|New us|Current gain|Fastest gain|At least 5%|Minimum|"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")


def series(stage):
    for seed, label in ((594827, "Primary"), (594839, "Second seed")):
        for active in (True, False):
            s = [
                r
                for r in rows
                if r["stage"] == stage
                and int(r["seed"]) == seed
                and r["active"] == str(int(active))
            ]
            if not s:
                continue
            heading(label + (" admitted" if active else " forced outside schedule"))
            stats("All", s)
            for gpu in sorted(set(r["gpu"] for r in s)):
                stats(
                    gpu.removesuffix("_repeat").replace("_", " "),
                    [r for r in s if r["gpu"] == gpu],
                )
            q = [r for r in s if r["q"] == "24"]
            stats("24Q 2K", q)
            for t in (1, 4, 8, 17, 64, 256, 1024, 4096):
                stats("24Q 2K T" + str(t), [r for r in q if int(r["t"]) == t])
            for i in ("1", "3"):
                stats("24Q 2K axes " + i, [r for r in q if r["axes"] == i])
            stats("16Q 2K scaled", [r for r in s if r["scaled"] == "1"])
            stats(
                "12Q 12K vision", [r for r in s if r["axes"] == "2" and r["k"] != "0"]
            )
            stats("Single", [r for r in s if r["k"] == "0"])
            if q:
                print(
                    "\nThe forced fixed-frequency table changed %d values over %d comparisons. New kernel median gain over this incompatible control was %+.2f%%."
                    % (
                        sum(int(r["lookup_errors"]) for r in q),
                        len(q),
                        md(float(r["lookup_pct"]) for r in q),
                    )
                )


print(
    "# Generic R64 comparison\n\nMedians of case medians in us. Gains are medians of case-level paired ratios. The fastest baseline is selected inside each mirrored timing pair. The last two columns use that faster baseline. Forced rows show the cost of ignoring the guard."
)
series("short")
heading("First screen 24Q 2K")
for arm in ("warp", "pair", "four", "s8", "s16", "s32"):
    s = [r for r in rows if r["stage"] == "turn" and r["q"] == "24" and r["arm"] == arm]
    stats(arm, s)
    stats(arm + " T1..64", [r for r in s if int(r["t"]) <= 64])
    stats(arm + " T4096", [r for r in s if int(r["t"]) == 4096])
print("\n### Lowest paired gains on admitted calls\n")
print("|GPU|Seed|Q|K|T|Axes|Current us|Fastest us|New us|Current gain|Fastest gain|")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
top = [r for r in rows if r["active"] == "1"]
for r in sorted(top, key=lambda r: float(r["forced_pct"]))[:12]:
    print(
        "|"
        + "|".join(
            r[k]
            for k in "gpu seed q k t axes before_us forced_us after_us gain_pct forced_pct".split()
        )
        + "|"
    )
