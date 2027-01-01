"""Report every timing group, including slower exploratory approaches."""

from pathlib import Path
import csv
import re
from statistics import median
from collections import defaultdict

root = Path(__file__).parent
rows = list(csv.DictReader((root / "cells.csv").open()))


def group(seq, fields):
    d = defaultdict(list)
    for r in seq:
        d[tuple(r[k] for k in fields.split())].append(r)
    return sorted(d.items())


def metrics(seq):
    gains = [float(r["gain_best"]) for r in seq]
    min_by_turn = [float(r["gain_min_per_turn"]) for r in seq]
    deployed = [float(r["gain_stock"]) for r in seq]
    return f"{len(seq)} | {median(gains):+.2f}% | {min(gains):+.2f}% | {max(gains):+.2f}% | {sum(g >= 5 for g in gains)} | {median(deployed):+.2f}% | {median(min_by_turn):+.2f}%"


def heading():
    print(
        "\n| GPU | Scope | Cases | Median | Worst | Best | >=5% | vs deployed | vs turn minimum |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")


def table(title, seq):
    print("\n## " + title)
    heading()
    for (gpu, scope), g in group(seq, "gpu scope"):
        print(f"| {gpu} | {scope} | {metrics(g)} |")
    for (scope,), g in group(seq, "scope"):
        print(f"| All | {scope} | {metrics(g)} |")


print("# Inkling 2 prompt attention")
print(
    "\nTimes are microseconds per complete attention kernel. Gain is the paired median speedup over the faster current shape, selected by median time for that cell. The last columns compare with deployed dispatch and with the faster current shape in each individual turn. A visit estimate combines 8 global and 40 sliding calls for the same width and turn. It excludes other model work. Each ABBA observation uses the mean of the two samples of each arm in one cycle."
)
for key in ("proof2", "abba", "proof"):
    test = [r for r in rows if r["kit"] == key and r["arm"] == "candidate"]
    direct = [r for r in test if r["scope"] != "visits"]
    shipped = [r for r in test if r["group"] == "3"]
    if test:
        table("Mini 24/8 heads, " + key, shipped)
        if key != "abba":
            table("All grouped kernels", direct)
        print("\n## Overall direct measurements")
        heading()
        for (gpu,), g in group(direct, "gpu"):
            print(f"| {gpu} | both | {metrics(g)} |")
        print(f"| All | both | {metrics(direct)} |")
        if key != "abba":
            print("\n## Other grouped geometries at 4096 tokens after 12288")
            print(
                "\n| Q/KV ratio | Scope | Cases | Median | Worst | Best | >=5% | vs deployed | vs turn minimum |"
            )
            print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for (g, scope), seq in group(
                (r for r in direct if r["group"] != "3"), "group scope"
            ):
                print(f"| {g} | {scope} | {metrics(seq)} |")
        print("\n## Mini, before and after")
        print(
            "\nFull-share percentages use the faster current shape separately for each kernel. Absolute numbers are separate medians, so their ratio can differ slightly from a paired speedup."
        )
        print(
            "\n| GPU | Tokens | Prior | Full before | After | Speed | Sliding before | After | Speed | 48 visits before | After | Speed | Full share |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for (gpu, t, p), g in sorted(
            group(shipped, "gpu t prior"),
            key=lambda x: (x[0][0], int(x[0][1]), int(x[0][2])),
        ):
            assert len(g) == 3
            times = " | ".join(
                f"{float(r['best_us']):.2f} | {float(r['arm_us']):.2f} | {float(r['gain_best']):+.2f}%"
                for r in sorted(g, key=lambda x: x["scope"])
            )
            print(f"| {gpu} | {t} | {p} | {times} | {float(g[0]['full_share']):.2f}% |")
        print("\n## Sum of Mini call medians")
        print(
            "\nOne call per case, giving more weight to longer calls. For visits the weighting remains 8 and 40. These are sample totals. Traffic frequencies are unknown."
        )
        print("\n| GPU | Scope | Before | After | Speed |")
        print("|---|---|---:|---:|---:|")
        for (gpu, scope), g in group(shipped, "gpu scope"):
            old, new = (sum(float(r[k]) for r in g) for k in ("best_us", "arm_us"))
            print(
                f"| {gpu} | {scope} | {old:.2f} | {new:.2f} | {100 * (old / new - 1):+.2f}% |"
            )
print("\n## Pilot controls")
print(
    "\n| GPU | Arm | Scope | Cases | Median | Worst | Best | >=5% | vs deployed | vs turn minimum |"
)
print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
for (gpu, arm, scope), g in group(
    (r for r in rows if r["kit"] == "kit"), "gpu arm scope"
):
    print(f"| {gpu} | {arm} | {scope} | {metrics(g)} |")
print("\n## Output checks")
print(
    "\nReference bytes count each output once, without the 128-value end guard. Proof uses actual dispatch for the reference. The pilot also exercises forced wide shapes without timing them."
)
print("\n| Kit | GPU | Timed | Extra | Reference bytes |")
print("|---|---|---:|---:|---:|")
for (kit, gpu), g in group(rows, "kit gpu"):
    timed = len(
        {
            (r["group"], r["t"], r["prior"], r["scope"])
            for r in g
            if r["scope"] != "visits"
        }
    )
    n = [
        int(x)
        for x in re.findall(
            r"bytes=(\d+) (?:equal|matches=)",
            (root / "samples" / kit / gpu / "test.log").read_text(),
        )
    ]
    print(f"| {kit} | {gpu} | {timed} | {len(n) - timed} | {sum(n)} |")
