"""Report every timing cell, including slower alternatives."""

from pathlib import Path
import csv
from statistics import median

rows = list(csv.DictReader((Path(__file__).parent / "cells.csv").open()))
score = any(a["heads"] == "8" for a in rows)
title = "BF16 index scorer" if score else "streamed top-k publication"
print("# NemoChonk DSA " + title + "\n")
print(
    "Durations are microseconds. The medians use the mean per arm over a shuffled pass and its reverse. Gains are paired ratios relative to the named reference. Total is the ratio of summed median durations, once per case. Samples are not weighted by model traffic.\n"
)
print(
    "Alone is "
    + (
        "score production"
        if score
        else "top-k selection over scores already computed by the CUDA scorer"
    )
    + ". Combined is one complete dsa_select sequence, including score production and selection across all scratch tiles. Keys is the final visible count, T the number of input rows, and active counts rows on the changed launch.\n"
)


def table():
    print(
        "| Group | Calls | At least +5% | Median | Min | Max | Sum before us | Sum after us | Total |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")


def stats(tag, data):
    if not data:
        return
    g = [float(a["gain"]) for a in data]
    b = sum(float(a["stock_us"]) for a in data)
    c = sum(float(a["arm_us"]) for a in data)
    print(
        f"| {tag} | {len(g)} | {sum(x >= 5 for x in g)} | {median(g):+.2f}% | {min(g):+.2f}% | {max(g):+.2f}% | {b:.2f} | {c:.2f} | {100 * (b / c - 1):+.2f}% |"
    )


for kit in ("proof", "repeat", "test"):
    d = [r for r in rows if r["kit"] == kit]
    if not d:
        continue
    print(f"## {kit}\n")
    table()
    for arm, ref in sorted(set((r["arm"], r["reference"]) for r in d)):
        for mode in ("alone", "combined"):
            c = [
                r
                for r in d
                if r["arm"] == arm and r["reference"] == ref and r["stage"] == mode
            ]
            if not c:
                continue
            label = f"{ref} to {arm}, {mode}"
            stats(label, c)
            if score:
                for h in ("4", "8"):
                    stats(label + ", H" + h, [r for r in c if r["heads"] == h])
            if mode == "combined":
                stats(label + ", T4096", [r for r in c if r["t"] == "4096"])
                if score and arm in ("runs", "both"):
                    stats(
                        label + ", T4096 past 8192",
                        [r for r in c if r["t"] == "4096" and int(r["keys"]) > 8192],
                    )
            if kit == "proof" and arm == "candidate":
                for gpu in sorted(set(r["gpu"] for r in c)):
                    stats(label + ", " + gpu, [a for a in c if a["gpu"] == gpu])
    if kit != "test":
        print()
    if kit not in ("proof","repeat"):
        continue
    print("| GPU | Heads | Stage | T | Keys | Active | Before us | After us | Gain |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for a in d:
        if a["arm"] != "candidate":
            continue
        cells = (
            [a[x] for x in ("gpu", "heads", "stage", "t", "keys", "active")]
            + [f"{float(a[x]):.2f}" for x in ("stock_us", "arm_us")]
            + [f"{float(a['gain']):+.2f}%"]
        )
        print("| " + " | ".join(cells) + " |")
    print()
    if score:
        print("### Four-arm check, T4096\n")
        print(
            "| GPU | Keys | Stock | Scorer | Selector | Both | Both vs stock | Both vs selector | Both vs scorer |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a in d:
            if a["arm"] != "candidate" or a["t"] != "4096":
                continue
            cas = {
                (q["arm"], q["reference"]): q
                for q in d
                if all(q[k] == a[k] for k in ("gpu", "keys", "t", "heads", "stage"))
            }
            times = [
                a["stock_us"],
                a["arm_us"],
                cas["runs", "stock"]["arm_us"],
                cas["both", "stock"]["arm_us"],
            ]
            gains = [cas["both", x]["gain"] for x in ("stock", "runs", "candidate")]
            print(
                "| "
                + " | ".join(
                    [a["gpu"], a["keys"]]
                    + [f"{float(v):.2f}" for v in times]
                    + [f"{float(v):+.2f}%" for v in gains]
                )
                + " |"
            )
        print()
