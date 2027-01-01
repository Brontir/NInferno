from pathlib import Path
import csv
from collections import defaultdict
from statistics import median

root = Path(__file__).parent
rows = list(csv.DictReader((root / "cells.csv").open()))


def stats(group):
    stock = [float(x["stock_us"]) for x in group]
    new = [float(x["arm_us"]) for x in group]
    gains = [float(x["paired_gain_pct"]) for x in group]
    worst = group[gains.index(min(gains))]
    shape = "{} {}×{} T{}".format(*(worst[k] for k in ("op", "k", "rows", "t")))
    return f"{len(group)} | {median(stock):.3f} | {median(new):.3f} | {median(gains):+.2f} | {sum(g > 0 for g in gains)} | {sum(g >= 5 for g in gains)} | {min(gains):+.2f} | {max(gains):+.2f} | {shape}"


def table(data, key):
    by = defaultdict(list)
    for x in data:
        by[x[key]].append(x)
    print(
        f"| {key} | cells | stock µs | candidate µs | paired % | >0 | ≥5 | min % | max % | worst cell |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for k, g in sorted(by.items(), key=lambda x: int(x[0]) if key == "t" else x[0]):
        print(f"| {k} | {stats(g)} |")
    if key != "arm":
        print(f"| Combined | {stats(data)} |")
    print()


print("# WideMma activation stores\n")
print(
    "Every table gives median times and the median paired speedup across equal-weight cells. Each cell uses all shuffled turns. No attempt to estimate model throughput.\n"
)
for kit, arm in [
    ("fleet", "paired"),
    ("fleetproj", "paired"),
    ("proof", "run"),
    ("full", "run"),
    ("screen", "swizzle"),
    ("chain", "swizzle"),
]:
    raw = [x for x in rows if x["kit"] == kit]
    data = [x for x in raw if x["arm"] == arm]
    if not data:
        continue
    print(f"## {kit} / {arm}\n")
    table(data, "gpu")
    if kit in ("fleet", "fleetproj"):
        table(data, "op")
        table(data, "t")
        print("### Alternatives, all boards\n")
        table(raw, "arm")

print("## Conditional 4096-token contribution of the sampled projections\n")
print(
    "Estimated from the T=1024 complete projections and GGUF layer counts in leverage.csv. A threshold of 0.3% saved time implies the indicated maximum baseline. See README.md for assumptions.\n"
)
print(
    "| GPU | Model and quantization | Matching tensors or pairs | Saving, ms | Baseline limit, ms |"
)
print("|---|---|---:|---:|---:|")
by = defaultdict(list)
with (root / "leverage.csv").open() as f:
    for x in csv.DictReader(f):
        by[x["gpu"], x["quantized_model"]].append(x)
for (gpu, model), vs in sorted(by.items()):
    count = sum(int(x["matching_trunk_layers"]) for x in vs)
    gain = sum(float(x["conditional_4096_saved_ms"]) for x in vs)
    print(f"| {gpu} | {model} | {count} | {gain:.3f} | {max(gain, 0) / 0.003:.1f} |")
