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


print("# Three-stream residual gates\n")
print(
    "Every before time uses the faster stock kernel in each mirrored cycle. Summed times count one launch per cell. They give each tested shape one occurrence. Repeated launches leave the norm tree and FP32 stream update unchanged.\n"
)
print("## Production code on public weights\n")
proof = [r for r in rows if r["kit"] == "proof"]
write = [r for r in proof if int(r["write"])]
header()
for section, subset in [
    ("All writes", write),
    ("T1 to T8", [r for r in write if int(r["t"]) <= 8]),
    ("T17 and T64", [r for r in write if 8 < int(r["t"]) <= 64]),
    ("T256", [r for r in write if int(r["t"]) == 256]),
    ("T1024", [r for r in write if int(r["t"]) == 1024]),
    ("T4096", [r for r in write if int(r["t"]) == 4096]),
    ("Unchanged read-only", [r for r in proof if not int(r["write"])]),
]:
    take(section, subset)
gpus = sorted({r["gpu"] for r in proof})
for gpu in gpus:
    take(gpu, [r for r in write if r["gpu"] == gpu])
    take(gpu + " T1 to T8", [r for r in write if r["gpu"] == gpu and int(r["t"]) <= 8])
print("\n## T1 per launch and estimated residual contribution\n")
print(
    "NemoChonk 95B has 40 mixer and 32 feed-forward writes. A following shortcut needs two reads on 28 of these writes. The other 44 writes have a single read. Estimated time saved is 44 times the single-read difference plus 28 times the dual-read difference. Read-only prefetch calls and the initial read stay unchanged. These are isolated replay estimates, without stream overlap, other model operators, or generation timing.\n"
)
print(
    "| GPU | Single before us | After us | Paired speed | Dual before us | After us | Paired speed | 72 before us | 72 after us | Saved us |"
)
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for gpu in gpus:
    x, y = sorted(
        [r for r in write if r["gpu"] == gpu and int(r["t"]) == 1],
        key=lambda r: r["pair"],
    )
    sx, ax, gx, sy, ay, gy = [
        float(r[k]) for r in [x, y] for k in ("fastest_us", "candidate_us", "gain_pct")
    ]
    a = sx * 44 + sy * 28
    b = ax * 44 + ay * 28
    print(
        f"| {gpu} | {sx:.3f} | {ax:.3f} | {gx:+.2f}% | {sy:.3f} | {ay:.3f} | {gy:+.2f}% | {a:.2f} | {b:.2f} | {a - b:.2f} |"
    )

print("\n## Synthetic exploratory screen\n")
header()
for a in ["gates", "reduce", "both"]:
    for w in [1, 0]:
        take(
            a + (" writes" if w else " read-only"),
            [
                r
                for r in rows
                if r["kit"] == "test" and r["arm"] == a and int(r["write"]) == w
            ],
        )
