"""kR8MeanSlots, ...Cheap, ...Dear: up to how many slots an expert R8 decodes a gate/up (DECISIONS 136).

    python tools/fits/moe/expert_slots.py [--holdout]

Past the widths of the SIMT router (eight tokens) a call of T tokens gives an expert T x top_k / E
slots on average. A register-MMA tile multiplies eight columns for one decode of the weights, R8
decodes them cheaper and pays every slot: the rule takes R8 up to a limit of slots that goes by the
format (r8_mean_slots, src/ops/moe/moe.cpp). Prints, for each limit's formats, the mean and worst
loss of a call against the better of the two routes, and how much slower than the register MMA the
rule's R8 calls are at most; and for each board the limit the other boards choose with its loss
there.

Rows (data/moe/expert_slots.csv): the median microseconds of a call of moe_bench (one layer, --a8 1
--graph 1, L2 flushed) with its gate/up on R8 and on the register MMA, each on the plan's schedule
(--plans gate-up times both).
"""
import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FORMATS = {"kR8MeanSlotsCheap": {"q4_0"}, "kR8MeanSlotsDear": {"q4_k", "q5_k", "q5_1"}}
LIMITS = [x / 4 for x in range(0, 41)]


def shipped(name):
    text = (ROOT / "src/ops/moe/moe_internal.h").read_text(encoding="utf-8")
    return float(re.search(rf"{name}\s*=\s*([\d.]+)", text)[1])


def cells():
    with open(ROOT / "tools/fits/data/moe/expert_slots.csv", newline="") as f:
        for r in csv.DictReader(f):
            r8, rmma = float(r["r8"]), float(r["rmma"])
            name = next((n for n, fs in FORMATS.items() if r["gate_up"] in fs), "kR8MeanSlots")
            yield {"board": r["board"], "limit": name, "gate_up": r["gate_up"],
                   "slots": int(r["tokens"]) * int(r["top_k"]) / int(r["experts"]),
                   "r8": r8 / min(r8, rmma) * 100 - 100, "rmma": rmma / min(r8, rmma) * 100 - 100}


def losses(rows, limit):
    return [r["r8" if r["slots"] <= limit else "rmma"] for r in rows]


def mean(v):
    return sum(v) / len(v)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    rows, held = list(cells()), []
    for name in ("kR8MeanSlots", *FORMATS):
        sel, limit = [r for r in rows if r["limit"] == name], shipped(name)
        print(f"{name} = {limit:g}: {len(sel)} cells, {' '.join(sorted({r['gate_up'] for r in sel}))}")
        for n in sorted({0, 1.25, 2, 2.5, 3, 3.5, 4, 5, 10, limit}):
            v, slower = losses(sel, n), [r["r8"] for r in sel if r["slots"] <= n]
            print(f"  limit {n:<4g} mean {mean(v):5.2f} %, worst {max(v):5.1f}; R8 behind the register "
                  f"MMA by {max(slower, default=0):.1f} at most")
        for board in sorted({r["board"] for r in sel}):
            others = [r for r in sel if r["board"] != board]
            own = [r for r in sel if r["board"] == board]
            best = min(LIMITS, key=lambda n: mean(losses(others, n)))
            held.append(mean(losses(own, best)))
            print(f"  {board}: the others choose {best:g}, which loses {held[-1]:.2f} % here; "
                  f"{limit:g} loses {mean(losses(own, limit)):.2f}, the board's best "
                  f"{min(mean(losses(own, n)) for n in LIMITS):.2f}")
    if a.holdout:
        print(f"holdout: a board left out loses {min(held):.1f} to {max(held):.1f} %")


if __name__ == "__main__":
    main()
