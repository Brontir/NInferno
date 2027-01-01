"""Build the full timing summary from the verified CSV."""

from pathlib import Path
import csv
from statistics import median

rows = list(csv.DictReader((Path(__file__).parent / "cells.csv").open()))


def take(name, rr):
    if not rr:
        return
    g = [float(r["gain_pct"]) for r in rr]
    a = sum(float(r["fastest_us"]) for r in rr)
    b = sum(float(r["candidate_us"]) for r in rr)
    print(
        f"| {name} | {len(g)} | {sum(x >= 5 for x in g)} | {median(g):+.2f}% | {min(g):+.2f}% | {max(g):+.2f}% | {a:.2f} | {b:.2f} | {100 * (a / b - 1):+.2f}% |"
    )


def header():
    print(
        "| Population | Cases | >=5% | Median | Min | Max | Before us | After us | Sum gain |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")


print("# NemoChonk prefetch prediction\n")
print(
    "Every before time uses the faster control in each mirrored cycle. Summed times count one launch per cell. The 512-thread tight control retains the old CTA reduction and halves the thread count. The shipping control uses 1024 threads.\n"
)
print("## Production code on held-out biases\n")
proof = [r for r in rows if r["kit"] == "proof"]


def default(r):
    return int(r["e"]) == 512 and int(r["k"]) == 6


regular = [r for r in proof if default(r)]
header()
for section, subset in [
    ("E512 K6", regular),
    ("E512 K6 block 12", [r for r in regular if int(r["layer"]) == 12]),
    ("E512 K6 block 37", [r for r in regular if int(r["layer"]) == 37]),
    ("E512 other K", [r for r in proof if int(r["k"]) != 6]),
    ("Fewer experts", [r for r in proof if int(r["e"]) != 512]),
    ("All", proof),
]:
    take(section, subset)
gpus = sorted({r["gpu"] for r in proof})
for gpu in gpus:
    take(gpu + " E512 K6", [r for r in regular if r["gpu"] == gpu])
print("\n## T1 per launch and maximum contribution\n")
print(
    "At most 28 next-layer predictions can occur. The estimated saving is 28 times the stock launch difference. The auxiliary stream can hide this time. No expert transfer, router projection or whole-model latency was measured.\n"
)
print(
    "| GPU | Stock us | Tight us | Candidate us | Gain over stock | Over fastest | 28 calls saved us |"
)
print("|---|---:|---:|---:|---:|---:|---:|")
for gpu in gpus:
    pair = [r for r in regular if int(r["t"]) == 1 and r["gpu"] == gpu]
    stock, tight, cand, gain, best = [
        median(float(r[k]) for r in pair)
        for k in ("stock_us", "tight_us", "candidate_us", "vs_stock_pct", "gain_pct")
    ]
    print(
        f"| {gpu} | {stock:.3f} | {tight:.3f} | {cand:.3f} | {gain:+.2f}% | {best:+.2f}% | {(stock - cand) * 28:.2f} |"
    )

print("\n## Exploratory screen on block 4\n")
header()
for a in ["warp", "stage128", "stage256", "stage512"]:
    for d in [True, False]:
        take(
            a + (" E512 K6" if d else " other"),
            [
                r
                for r in rows
                if r["kit"] == "test" and r["arm"] == a and default(r) == d
            ],
        )
