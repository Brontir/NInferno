"""kMoeNarrowMeanSlots: up to how many slots an expert a verify keeps the streaming tiles (DECISIONS 184).

    python tools/fits/moe/wide_slots.py [--holdout]

A call of T tokens gives an expert T x top_k / E slots on average. A tile of 64 slots reads the
expert's weights once and multiplies its 64 columns whatever it has; the streaming plans (jobs of
eight slots, the gate/up on R8 or on the register MMA by r8_mean_slots) read them again for each
eight. Prints, for each limit of slots, the mean and the worst loss of a call against the better of
the two, and how much slower than the wide tiles the calls below the limit are at most; and for each
board the limit the other boards choose with its loss there. A call of fewer tokens than a wide tile
has columns stays on the streaming tiles (wide_call, src/ops/moe/moe.cpp).

Rows (data/moe/wide_slots.csv): the median microseconds of a call of moe_bench (one layer, --graph 1,
L2 flushed, --plans widths; a8 1: under an A8 expert policy): the plan of a prefill call, and the
streaming plans with the gate/up on R8, where the policy and the format allow it, and on the register
MMA.
"""
import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FORMATS = {"q4_0": "kR8MeanSlotsCheap", "q4_k": "kR8MeanSlotsDear", "q5_k": "kR8MeanSlotsDear",
           "q5_1": "kR8MeanSlotsDear"}
LIMITS = [x / 2 for x in range(0, 65)]
TILE = 64  # kJobColumns


def shipped(name):
    text = (ROOT / "src/ops/moe/moe_internal.h").read_text(encoding="utf-8")
    return float(re.search(rf"{name}\s*=\s*([\d.]+)", text)[1])


def cells():
    limit = {n: shipped(n) for n in ("kR8MeanSlots", *set(FORMATS.values()))}
    with open(ROOT / "tools/fits/data/moe/wide_slots.csv", newline="") as f:
        for r in csv.DictReader(f):
            slots = int(r["tokens"]) * int(r["top_k"]) / int(r["experts"])
            r8 = r["r8"] and slots <= limit[FORMATS.get(r["gate_up"], "kR8MeanSlots")]
            narrow, wide = float(r["r8"] if r8 else r["rmma"]), float(r["wide"])
            yield {"board": r["board"], "slots": slots if int(r["tokens"]) >= TILE else 0,
                   "narrow": narrow / min(narrow, wide) * 100 - 100,
                   "wide": wide / min(narrow, wide) * 100 - 100, "ratio": narrow / wide * 100 - 100}


def losses(rows, limit):
    return [r["narrow" if r["slots"] <= limit else "wide"] for r in rows]


def mean(v):
    return sum(v) / len(v)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    rows, limit, held = list(cells()), shipped("kMoeNarrowMeanSlots"), []
    print(f"kMoeNarrowMeanSlots = {limit:g}: {len(rows)} cells")
    for n in sorted({0, 2, 4, 6, 10, 12, 16, 24, limit}):
        v, below = losses(rows, n), [r["ratio"] for r in rows if r["slots"] <= n]
        print(f"  limit {n:<3g} mean {mean(v):5.2f} %, worst {max(v):5.1f}; the streaming tiles behind "
              f"the wide ones by {max([0, *below]):.1f} at most")
    for board in sorted({r["board"] for r in rows}):
        others, own = [[r for r in rows if (r["board"] == board) == mine] for mine in (False, True)]
        best = min(LIMITS, key=lambda n: mean(losses(others, n)))
        held.append(mean(losses(own, best)))
        print(f"  {board}: the others choose {best:g}, which loses {held[-1]:.2f} % here; {limit:g} "
              f"loses {mean(losses(own, limit)):.2f}, the board's best "
              f"{min(mean(losses(own, n)) for n in LIMITS):.2f}")
    if a.holdout:
        print(f"holdout: a board left out loses {min(held):.1f} to {max(held):.1f} %")


if __name__ == "__main__":
    main()
