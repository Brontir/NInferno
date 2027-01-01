"""Summarize every measurement, including counterfactual and bypass rows."""

from pathlib import Path
from statistics import median
import csv, sys

sys.stdout.reconfigure(encoding="utf-8")

rows = list(csv.DictReader((Path(__file__).parent / "cells.csv").open()))
active = [x for x in rows if x["kit"] == "bound" and x["eligible"] == "1"]
gpus = sorted({x["gpu"] for x in active})


def num(rows, x):
    return [float(r[x]) for r in rows]


def ms(rows, x):
    return median(num(rows, x))


def table(groups):
    print(
        "|Group|Cells|Before µs|After µs|Median vs current|Min|≥5%|Median vs faster existing|Min|≥5%|Median vs fastest trial|"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for title, sub in groups:
        if not sub:
            continue
        output = [
            title,
            len(sub),
            *[f"{ms(sub, x):.3f}" for x in ["before_us", "after_us"]],
        ]
        for x in ["gain_pct", "best_pct"]:
            a = num(sub, x)
            output.extend(
                [f"{median(a):+.2f}%", f"{min(a):+.2f}%", sum(z >= 5 for z in a)]
            )
        output.append(f"{ms(sub, 'experimental_pct'):+.2f}%")
        print("|" + "|".join(map(str, output)) + "|")
    print()


def by_group(data, key):
    return [(v, [r for r in data if key(r) == v]) for v in sorted(set(map(key, data)))]


print("# D256 text Q/K normalization and rotation\n")
print(
    "Each row reports independent median times and the median of paired speed ratios. The best existing column allows either existing kernel at every width, including forced fused past 256. The trial column also includes unshipped challengers. Full timing, individual experimental arms, thresholds and losses are in cells.csv.\n"
)
print("## Admitted rows in the final series\n")
table(
    by_group(active, lambda r: r["gpu"])
    + [
        ("All", active),
        ("Warm", [r for r in active if r["cold"] == "0"]),
        ("Swept", [r for r in active if r["cold"] == "1"]),
    ]
)
print("## By geometry and cache state\n")
table(
    by_group(
        active,
        lambda x: (
            f"{int(x['q']):02d}/{x['k']} " + ("swept" if x["cold"] == "1" else "warm")
        ),
    )
)
print("## Maximum fused width in the final series\n")
print("|GPU|L2 MiB|8/2|16/2|16/4|24/4|32/2|\n|---|---:|---:|---:|---:|---:|---:|")
for gpu in gpus:
    a = [x for x in active if x["gpu"] == gpu]
    print(
        "|"
        + gpu
        + "|"
        + a[0]["L2_MiB"]
        + "|"
        + "|".join(
            next(
                x["last"]
                for x in rows
                if x["kit"] == "bound"
                and x["gpu"] == gpu
                and x["q"] == str(q)
                and x["k"] == str(k)
            )
            for q, k in [(8, 2), (16, 2), (16, 4), (24, 4), (32, 2)]
        )
        + "|"
    )
print("\n## Active rows below +5% against at least one current reference\n")
print(
    "|GPU|Q/K|Tokens|State|Current µs|Best µs|After µs|Vs current|Vs best|\n|---|---|---:|---|---:|---:|---:|---:|---:|"
)
for x in active:
    if min(float(x[a]) for a in ["gain_pct", "best_pct"]) >= 5:
        continue
    print(
        "|"
        + x["gpu"]
        + "|"
        + x["q"]
        + "/"
        + x["k"]
        + "|"
        + x["t"]
        + "|"
        + ("swept" if x["cold"] == "1" else "warm")
        + "|"
        + "|".join(f"{float(x[a]):.3f}" for a in ("before_us", "best_us", "after_us"))
        + f"|{float(x['gain_pct']):+.2f}%|{float(x['best_pct']):+.2f}%|"
    )
print("\n## Bypass measurements in the final series\n")
print(
    "The measured T256 short arm preceded restoration of the stock exit ordering. The final short branch has identical unlinked machine code to stock. The other bypass calls are split controls.\n"
)
table(
    by_group(
        [x for x in rows if x["kit"] == "bound" and x["eligible"] == "0"],
        lambda r: r["gpu"] + (" short" if r["t"] == "256" else " split"),
    )
)
for kit, desc in [
    ("promo", "First pilot, dedicated producer (dedB)"),
    ("dual", "Second pilot, four two-head warps (dual4)"),
]:
    print("## " + desc + "\n")
    subset = [x for x in rows if x["kit"] == kit]
    table(
        by_group(
            subset,
            lambda r: (
                r["gpu"]
                + (
                    " T1–16"
                    if int(r["t"]) <= 16
                    else " T64–256"
                    if int(r["t"]) <= 256
                    else " T>256"
                )
            ),
        )
    )
print("Review individual cells in cells.csv for widths and times.")
