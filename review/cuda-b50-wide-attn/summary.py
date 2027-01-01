"""Build the tables from verified paired launch cells."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).parent
rows = list(csv.DictReader((root / "cells.csv").open()))


def group(seq, fields):
    d = defaultdict(list)
    for r in seq:
        d[tuple(r[f] for f in fields.split())].append(r)
    return sorted(d.items())


def metrics(seq):
    g = [float(r["gain_pct"]) for r in seq]
    return f"{len(g)} | {median(g):+.2f}% | {min(g):+.2f}% | {max(g):+.2f}% | {sum(i >= 5 for i in g)}"


def fixture(r):
    if r["d"] == "64":
        return "gpt-oss full" if r["window"] == "0" else "gpt-oss W128"
    if r["g"] == "4":
        return "G4 control"
    if int(r["mode"]) & 16:
        return "G16 standard scale"
    return "Glimmer W2048" if r["window"] == "2048" else "Glimmer full"


primary = [r for r in rows if r["primary"] == "1"]
witness = [r for r in rows if r["kit"] == "proof"]
print("# Tall, one-byte prompt conversion and masks")
print(
    "\nPaired median throughput deltas vs stock. Each cell has the same weight. The last column counts cells at or above 5%."
)
print("\n| GPU | Cells | Median | Worst | Best | >=5% |")
print("|---|---:|---:|---:|---:|---:|")
for (gpu,), g in group(primary, "gpu"):
    print(f"| {gpu} | {metrics(g)} |")
print(f"| All | {metrics(primary)} |")
print("\n## 1024 tokens after 24576 keys")
print("\n| GPU | Geometry | Stock us | Both us | Paired speed |")
print("|---|---|---:|---:|---:|")
for r in primary:
    if r["prior"] == "24576":
        print(
            f"| {r['gpu']} | {fixture(r)} | {float(r['stock_us']):.2f} | {float(r['arm_us']):.2f} | {float(r['gain_pct']):+.2f}% |"
        )
print("\n## Glimmer geometry, four attention calls")
print(
    "\nEstimate only. A four-layer block uses one full and three W2048 layers in the configuration fixture. Sum those four kernel medians. Omit projections, KV append, transfers, other operations and serving overhead."
)
print("\n| GPU | Tokens | Prior keys | Pages | Stock us | Both us | Estimated speed |")
print("|---|---:|---:|---|---:|---:|---:|")
for (gpu, t, p, m), g in group(
    [r for r in primary if fixture(r).startswith("Glimmer")], "gpu t prior mode"
):
    assert len(g) == 2
    a, b = [
        sum(float(r[col]) * (1 if r["window"] == "0" else 3) for r in g)
        for col in ("stock_us", "arm_us")
    ]
    print(
        f"| {gpu} | {t} | {p} | {'yes' if m == '1' else 'no'} | {a:.2f} | {b:.2f} | {100 * (a / b - 1):+.2f}% |"
    )
print("\n## Ablations and excluded narrow-window control")
print("\n| GPU | Tile | Arm | Cells | Median | Worst | Best | >=5% |")
print("|---|---:|---|---:|---:|---:|---:|---:|")
for (gpu, bc, arm), g in group(witness, "gpu bc arm"):
    print(f"| {gpu} | {bc} | {arm} | {metrics(g)} |")
print("\n## Early experiments")
print(
    "\nThe first two screens also include different cache precisions, geometries and accumulation modes. Report all complete cells. The rejected tiles run failed before its last shapes. The safe runs failed before timing began. See the run logs for every failure."
)
print("\n| Sample | GPU | Arm | Cells | Median | Worst | Best | >=5% |")
print("|---|---|---|---:|---:|---:|---:|---:|")
for (kit, gpu, arm), g in group(
    (r for r in rows if r["kit"] != "proof"), "sample gpu arm"
):
    print(f"| {kit} | {gpu} | {arm} | {metrics(g)} |")
