"""Summarize every comparison from cells.csv, including the negative controls."""

import csv
from pathlib import Path
from statistics import median

root = Path(__file__).parent
rows = []
for r in csv.DictReader((root / "cells.csv").open()):
    for c in ("h", "t", "k", "mode", "eligible"):
        r[c] = int(r[c])
    for c in ("stock_us", "best_us", "arm_us", "stock_gain_pct", "best_gain_pct"):
        r[c] = float(r[c])
    rows.append(r)


def group(kit="limit", arm="joined", eligible=None):
    return [
        r
        for r in rows
        if r["kit"] == kit and r["arm"] == arm and eligible in (None, r["eligible"])
    ]


def select(g, **kw):
    return [r for r in g if all(r[x] == v for x, v in kw.items())]


def header(name):
    print("\n## " + name + "\n")
    print(
        "| Rows | N | Stock us | Fastest control us | Proposed us | vs stock | Range | >=5% | vs fastest | Range | >=5% |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def emit(label, g):
    if not g:
        return
    line = [label, str(len(g))]
    for col in ("stock_us", "best_us", "arm_us"):
        line.append(f"{median(x[col] for x in g):.3f}")
    for col in ("stock_gain_pct", "best_gain_pct"):
        v = [x[col] for x in g]
        line.extend(
            [
                f"{median(v):+.2f}%",
                f"{min(v):+.2f} to {max(v):+.2f}%",
                str(sum(x >= 5 for x in v)),
            ]
        )
    print("| " + " | ".join(line) + " |")


def boards(g):
    for gpu in sorted(set(r["gpu"] for r in g)):
        emit(gpu, select(g, gpu=gpu))


def model(g, where):
    emit("All", g)
    for t in (2, 3, 4):
        emit("T" + str(t), select(g, t=t))
    boards(g)
    for gpu in sorted(set(r["gpu"] for r in g)):
        for t in (2, 3, 4):
            emit(gpu + " T" + str(t), select(g, gpu=gpu, t=t))
    print("\n" + where)


print("# Ordered expert combine")
print(
    "\nTimes are medians of cell medians. Gains are medians of mirrored ratios within each cell, then across cells. The fastest control is chosen within each mirrored cycle. K means top-k, H is the expert output width and T is the token count."
)
a = group(eligible=1)
q = select(a, h=2560, k=10, mode=1)
n = select(a, h=768, k=10, mode=0)
header("Qwen3.8 Flash-Next, H2560 K10, gated shared expert, Store")
model(
    q,
    "These are the served shape and epilogue for the hyper-connection trunk. Per-layer times exclude the following hyper-connection operation.",
)
header("NemoChonk, H768 K10, Store in the projected space")
model(
    n,
    "Applies only when the Down stage and combine are separate. A shared expert is added later, outside this launch.",
)
header("An additional gated shared expert with AddResidual, H2560 K10")
boards(select(a, h=2560, k=10, mode=3))
print("\nThis epilogue is a generic control, separate from the hyper-connection trunk.")
header("Final eligible rows, including edge cases")
emit("All", a)
boards(a)
for key in ["t", "k", "h", "mode"]:
    for v in sorted(set(x[key] for x in a)):
        emit(key.upper() + str(v), select(a, **{key: v}))
header("Final measurements by exact H and K")
for k in range(9, 17):
    for h in sorted(set(r["h"] for r in select(a, k=k))):
        emit(f"H{h} K{k}", select(a, k=k, h=h))
header("The last full strip within 64 KiB and the first outside it")
for k in range(9, 17):
    edge = 32768 // k // 64 * 64
    for h in (edge, edge + 64):
        emit(
            f"K{k} H{h} " + ("exchange" if h == edge else "bypass"),
            select(group(), h=h, k=k),
        )
header("Bypass checks")
b = group(eligible=0)
emit("All bypass", b)
boards(b)
print(
    "\nThis replays the original production kernel on both sides. Experimental gathers remain faster on many bypasses. The candidate intentionally leaves these launches unchanged."
)
header("Testing the unbounded exchange before choosing the cutoff")
for h in (64, 768, 2560, 4096, 8192, 16384):
    emit(f"H{h}", select(group("proof"), h=h))
for eligible in (0, 1):
    for arm in ("joined", "early", "pairs", "fixed8"):
        emit(
            ("Outside" if not eligible else "Inside") + " " + arm,
            group("proof", arm, eligible),
        )
for h, m in [(768, 0), (2560, 1)]:
    emit(f"H{h} K10 mode {m}", select(group("proof"), h=h, k=10, mode=m))
header("First screen, including rejected wider token grids")
for arm in ("early", "pairs", "fixed8", "sync", "async4", "async16"):
    g = group("test", arm)
    emit(arm + " T2-4", [r for r in g if r["t"] <= 4])
    emit(arm + " T6-16", [r for r in g if r["t"] > 4])
header("Rejected subwarp staging and packed arithmetic")
for arm in ("ffma", "rib4", "rib16", "before", "pack", "tiny", "wide"):
    emit(arm, group("warp", arm))
header("Second synchronous screen at K10")
for arm in ("joined", "swapped", "scalar", "sync", "async4", "async16"):
    emit(arm, group("join", arm))
for h, m in [(768, 0), (2560, 1)]:
    emit(f"H{h} K10 mode {m}", select(group("join"), h=h, k=10, mode=m))
header("Worst eligible cell on each board versus each baseline")
for gpu in sorted(set(x["gpu"] for x in a)):
    for col in ("stock_gain_pct", "best_gain_pct"):
        x = min(select(a, gpu=gpu), key=lambda r: r[col])
        emit(
            gpu
            + " "
            + col.split("_")[0]
            + f" T{x['t']} H{x['h']} K{x['k']} M{x['mode']}",
            [x],
        )
