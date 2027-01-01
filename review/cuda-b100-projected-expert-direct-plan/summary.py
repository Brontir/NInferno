"""Build the full timing summary from the verified CSV."""

from pathlib import Path
import csv
from statistics import median

rows = list(csv.DictReader((Path(__file__).parent / "cells.csv").open()))


def take(name, rr):
    if not rr:
        return
    g = [float(r["gain_pct"]) for r in rr]
    a = sum(float(r["stock_us"]) for r in rr)
    b = sum(float(r["candidate_us"]) for r in rr)
    print(
        f"| {name} | {len(g)} | {sum(x >= 5 for x in g)} | {median(g):+.2f}% | {min(g):+.2f}% | {max(g):+.2f}% | {a:.2f} | {b:.2f} | {100 * (a / b - 1):+.2f}% |"
    )


def header():
    print(
        "| Population | Cases | >=5% | Median | Min | Max | Before us | After us | Sum gain |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")


print("# Direct projected MoE routing\n")
print(
    "Stock includes the BF16-to-FP32 conversion and selection with a job plan. Each timing counts one route, except that PDL cells also time a common logits producer. See cells.csv for a selection-only control with widening done outside the timed interval, and for the direct-load alternative.\n"
)


def confirmation(kit, heading):
    print("## " + heading + "\n")
    proof = [r for r in rows if r["kit"] == kit and r["arm"] == "candidate"]
    regular = [r for r in proof if int(r["k"]) == 10 and int(r["dep"]) == 0]
    header()
    for section, subset in [
        ("E512 K10", regular),
        ("E512 K10 T1-4", [r for r in regular if int(r["t"]) <= 4]),
        ("E512 K10 T5-8", [r for r in regular if 5 <= int(r["t"]) <= 8]),
        ("E512 K10 T9-12", [r for r in regular if int(r["t"]) > 8]),
        ("K8 control", [r for r in proof if int(r["k"]) == 8]),
        ("Producer with PDL", [r for r in proof if int(r["dep"])]),
        ("All", proof),
    ]:
        take(section, subset)
    gpus = sorted({r["gpu"] for r in proof})
    for gpu in gpus:
        take(gpu + " E512 K10", [r for r in regular if r["gpu"] == gpu])
    print("\n| Control | Width | Cases | Median | Min | Max |")
    print("|---|---|---:|---:|---:|---:|")
    for name, key in [
        ("FP32 already prepared", "vs_ready_pct"),
        ("direct BF16 load", "vs_direct_pct"),
    ]:
        for label, small in [("1-4", True), ("5-12", False)]:
            v = [float(r[key]) for r in regular if (int(r["t"]) <= 4) == small]
            if v:
                print(
                    f"| {name} | {label} | {len(v)} | {median(v):+.2f}% | {min(v):+.2f}% | {max(v):+.2f}% |"
                )
    print("\n## T1 per launch and maximum contribution\n")
    print(
        "NemoChonk has 28 expert calls. With every call eligible, the estimated saving is 28 times the stock launch difference. Stream overlap can hide this time. No expert transfer, router projection or whole-model latency was measured.\n"
    )
    print(
        "| GPU | Stock us | Ready us | Direct us | Candidate us | Gain over stock | Over ready | 28 calls saved us |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for gpu in gpus:
        pair = [r for r in regular if int(r["t"]) == 1 and r["gpu"] == gpu]
        stock, ready, direct, cand, gain, best = [
            median(float(r[k]) for r in pair)
            for k in (
                "stock_us",
                "ready_us",
                "direct_us",
                "candidate_us",
                "gain_pct",
                "vs_ready_pct",
            )
        ]
        print(
            f"| {gpu} | {stock:.3f} | {ready:.3f} | {direct:.3f} | {cand:.3f} | {gain:+.2f}% | {best:+.2f}% | {(stock - cand) * 28:.2f} |"
        )


confirmation("proof", "First confirmation on held-out biases")
print()
confirmation("safe", "Final confirmation after isolating the BF16 pointer")
print("\n## Exploratory screen on block 4\n")
header()
for a in ["direct", "stage", "scores", "scores512"]:
    for d in [True, False]:
        take(
            a + (" T1-4" if d else " T5-16"),
            [
                r
                for r in rows
                if r["kit"] == "test" and r["arm"] == a and (int(r["t"]) <= 4) == d
            ],
        )
