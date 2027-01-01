"""Report every timing cell and the expected burden of each measured regime."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

rows = list(csv.DictReader((Path(__file__).parent / "cells.csv").open()))
for kit, arm in [
    ("proof", "candidate"),
    ("chain", "full_candidate"),
    ("chain", "candidate"),
    ("test", "private"),
    ("test", "split"),
    ("test", "ahead"),
]:
    data = [r for r in rows if r["kit"] == kit and r["arm"] == arm]
    if not data:
        continue
    if kit == "proof":
        print("# NemoChonk BF16 sparse attention")
        print(
            "\nOne call, including the stock merge if split. The first and last occurrence of each arm in a cycle are averaged. Durations are medians of those averages. The paired speedup is 100 times the median before/after ratio minus 100. The sample total uses the ratio of summed median durations, once per case. It gives slower cases more weight. The model uses 16 query heads, one KV head and top 2048. Cases for other supported head counts show coverage."
        )
    print(f"\n## {kit} / {arm}")
    print(
        "\n| GPU | Calls | Cells | At least +5% | Median | Worst | Best | Sum before us | Sum after us | Sample total |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    aggregate = defaultdict(list)
    for r in data:
        scope = (
            "coverage"
            if r["heads"] != "16"
            else "T1 to 16"
            if int(r["t"]) <= 16
            else "T128 to 4096"
        )
        for g in (r["gpu"], "All"):
            aggregate[g, scope].append(r)
            if scope != "coverage":
                aggregate[g, "NemoChonk"].append(r)
            aggregate[g, "all"].append(r)
    for (gpu, scope), v in sorted(aggregate.items()):
        a, b = (sum(float(r[k]) for r in v) for k in ("stock_us", "arm_us"))
        gains = [float(r["gain"]) for r in v]
        print(
            f"| {gpu} | {scope} | {len(v)} | {sum(g >= 5 for g in gains)} | {median(gains):+.2f}% | {min(gains):+.2f}% | {max(gains):+.2f}% | {a:.2f} | {b:.2f} | {100 * (a / b - 1):+.2f}% |"
        )
    print(
        "\n| GPU | T | Heads | Prior | Mode | Splits | Before us | After us | Speedup | Wins | Worst cycle | Best cycle |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in data:
        print(
            f"| {r['gpu']} | {r['t']} | {r['heads']} | {r['prior']} | {r['mode']} | {r['splits']} | {float(r['stock_us']):.2f} | {float(r['arm_us']):.2f} | {float(r['gain']):+.2f}% | {r['wins']}/{r['cycles']} | {float(r['worst']):+.2f}% | {float(r['best']):+.2f}% |"
        )


sparse = {
    (r["gpu"], r["t"], r["prior"]): r
    for r in rows
    if r["kit"] == "chain" and r["arm"] == "candidate"
}
if sparse:
    print("\n## Actual selector outputs and timings")
    print(
        "\nEach stage is measured separately. The share divides the isolated sparse median by the directly measured stock chain median. Caches and scheduling make it an estimate."
    )
    print(
        "\n| GPU | T | Prior | Select us | Sparse before | After | Speed | Share | Full before | After | Speed |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["arm"] != "full_candidate":
            continue
        s = sparse[r["gpu"], r["t"], r["prior"]]
        print(
            f"| {r['gpu']} | {r['t']} | {r['prior']} | {float(r['select_us']):.2f} | {float(s['stock_us']):.2f} | {float(s['arm_us']):.2f} | {float(s['gain']):+.2f}% | {float(s['sparse_share']):.2f}% | {float(r['stock_us']):.2f} | {float(r['arm_us']):.2f} | {float(r['gain']):+.2f}% |"
        )
