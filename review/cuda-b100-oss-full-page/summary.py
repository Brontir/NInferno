"""Summarize every candidate and all control timing cells."""

from pathlib import Path
import csv
from statistics import median

rows = list(csv.DictReader((Path(__file__).parent / "cells.csv").open()))
print("# Full attention with sinks on 64-dimensional heads\n")
print(
    "G is query heads per KV head. G8 matches gpt-oss. The table counts only AUTO calls whose implementation changes unless labeled otherwise. The best baseline has the lowest median time among stock 128 rows, stock 256 rows and, if available, stock chained 256 rows. A paired gain compares the selected baseline and candidate in the same forward and reverse cycle. The greedy comparator gives stock the fastest control in each cycle. The total is the ratio of summed median durations, once per case. The sample mix has no traffic weights.\n"
)


def table():
    print(
        "| Group | Calls | At least +5% | Median | Greedy | Min | Max | Sum best us | Sum after us | Total |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def stats(tag, data):
    if not data:
        return
    g = [float(a["gain"]) for a in data]
    greedy = median(float(a["gain_oracle"]) for a in data)
    b = sum(float(a["before_us"]) for a in data)
    c = sum(float(a["arm_us"]) for a in data)
    print(
        f"| {tag} | {len(g)} | {sum(x >= 5 for x in g)} | {median(g):+.2f}% | {greedy:+.2f}% | {min(g):+.2f}% | {max(g):+.2f}% | {b:.2f} | {c:.2f} | {100 * (b / c - 1):+.2f}% |"
    )


print("## Seven cards, one final run per card across fixed and hold\n")
table()
c = [r for r in rows if r["kit"] in ("fixed", "hold") and r["changed"] == "1"]
stats("all", c)
for group in ("8", "4", "16"):
    stats("G" + group, [r for r in c if r["g"] == group])
stats("G8 4096", [r for r in c if r["g"] == "8" and r["t"] == "4096"])
print()
for kit in ("fixed", "repeat", "hold"):
    d = [r for r in rows if r["kit"] == kit]
    if not d:
        continue
    print(f"## {kit} on AUTO\n")
    table()
    c = [r for r in d if r["changed"] == "1"]
    stats("all", c)
    for g in ("8", "4", "16"):
        stats("G" + g, [a for a in c if a["g"] == g])
    for gpu in sorted({a["gpu"] for a in d}):
        f = [a for a in c if a["gpu"] == gpu and a["g"] == "8"]
        stats(gpu + " G8", f)
        for codec in ("BF16", "INT8", "E4M3"):
            stats(gpu + " G8 " + codec, [a for a in f if a["codec"] == codec])
    stats(
        "unchanged E4M3 chain",
        [a for a in d if a["selected"] == "1" and a["changed"] == "0"],
    )
    stats("forced outside AUTO", [a for a in d if a["selected"] == "0"])
    print()
    print(
        "| GPU | G | KV | T | Prior | AUTO | Best | 128 us | 256 us | Chain us | After us | Gain |"
    )
    print("|---|---:|---|---:|---:|---|---|---:|---:|---:|---:|---:|")
    for a in c:
        cells = (
            [a[x] for x in ("gpu", "g", "codec", "t", "prior", "auto", "best")]
            + [
                f"{float(a[x]):.2f}" if a[x] else "-"
                for x in ("low_us", "stock_us", "chain_us", "arm_us")
            ]
            + [f"{float(a['gain']):+.2f}%"]
        )
        print("| " + " | ".join(cells) + " |")
    print()

print("## Exploration, including discarded and intermediate versions\n")
print(
    "Each candidate here is paired with the AUTO implementation of its own schedule, then compared with the fastest available control. The proof kit tested an intermediate source. The fixed, repeat and hold trials above use the final source.\n"
)
table()
for k in ("test", "peak", "slab", "proof"):
    data = [a for a in rows if a["kit"] == k and a["selected"] == "1"]
    for v in sorted({a["arm"] for a in data}):
        for codec in ("BF16", "INT8", "E4M3"):
            stats(
                k + " " + v + " " + codec,
                [a for a in data if a["arm"] == v and a["codec"] == codec],
            )
