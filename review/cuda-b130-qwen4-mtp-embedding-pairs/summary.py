"""Regenerate tables for current and rejected schedules from cells.csv."""

from pathlib import Path
import csv
from statistics import median as md

rows = list(csv.DictReader((Path(__file__).parent / "cells.csv").open()))


def stats(name, s):
    if not s:
        return

    def m(field):
        return md(float(r[field]) for r in s)

    g = [float(r["full_pct"]) for r in s]
    print(
        f"|{name}|{len(s)}|{m('before_us'):.3f}|{m('forced_us'):.3f}|{m('after_us'):.3f}|{m('gain_pct'):+.2f}%|{m('forced_pct'):+.2f}%|{md(g):+.2f}%|{sum(v >= 5 for v in g)}|{min(g):+.2f}%|"
    )


def heading(name):
    print("\n### " + name + "\n")
    print(
        "|Workload|Cases|Current us|Forced us|New us|Current gain|Forced gain|Incl retired|At least 5%|Minimum|"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def table(label, s):
    heading(label)
    stats("All", s)
    for gpu in sorted(set(r["gpu"] for r in s)):
        stats(gpu.replace("_", " "), [r for r in s if r["gpu"] == gpu])
    stats("Same allocation", [r for r in s if r["count"] == "1"])
    stats("Shifted rotation", [r for r in s if r["count"] != "1"])
    for h in ("2048", "2560"):
        a = [r for r in s if r["h"] == h]
        stats("H" + h, a)
        for t in (1, 2, 4, 8, 12, 16, 24, 64, 256, 257, 384, 512):
            stats("H" + h + " T" + str(t), [r for r in a if int(r["t"]) == t])
    stats(
        "Last paired token count",
        [r for r in s if r["sms"] and int(r["t"]) == int(r["sms"]) // 6],
    )


print(
    "# MTP normalization and packing\n\nMedians of case medians in us. The gains use medians of paired ratios. The fastest baseline is selected inside each mirrored timing pair. The last two columns include the retired register-cached kernel in both final and packet6. The screen only tested existing controls."
)
for kit in ("final6", "packet6"):
    s = [r for r in rows if r["stage"] == kit]
    for suffix in ("", "_repeat"):
        group = [r for r in s if r["gpu"].endswith("_repeat") == bool(suffix)]
        if not group:
            continue
        table(
            kit + suffix + " admitted",
            [r for r in group if r["arm"] == "pair" and r["use"] == "2"],
        )
        table(
            kit + suffix + " forced beyond limit",
            [r for r in group if r["arm"] == "pair" and r["use"] != "2"],
        )
        table(
            kit + suffix + " old schedule compiled with new source",
            [
                r
                for r in group
                if r["arm"] == "single" and r["use"] != "2" and int(r["t"]) <= 256
            ],
        )
        if kit == "packet6":
            table(
                "Proposed extension of old five-block kernel, not shipped",
                [r for r in group if r["arm"] == "stock" and 256 < int(r["t"]) <= 512],
            )
heading("Initial screen")
for arm in ("fix", "tile", "scalar", "twin", "four"):
    s = [r for r in rows if r["stage"] == "stems" and r["arm"] == arm]
    stats(arm, s)
    stats(arm + " T1..8", [r for r in s if int(r["t"]) <= 8])
    stats(arm + " T64+", [r for r in s if int(r["t"]) >= 64])
print("\n### Lowest paired gains on admitted final calls\n")
print(
    "|GPU|H|T|Buffers|Current us|Forced us|New us|Current gain|Forced gain|Incl retired|"
)
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
top = [
    r for r in rows if r["stage"] == "final6" and r["arm"] == "pair" and r["use"] == "2"
]
for r in sorted(top, key=lambda r: float(r["full_pct"]))[:12]:
    print(
        "|"
        + "|".join(
            r[k]
            for k in "gpu h t count before_us forced_us after_us gain_pct forced_pct full_pct".split()
        )
        + "|"
    )
