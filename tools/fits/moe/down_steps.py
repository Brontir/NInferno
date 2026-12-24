"""kDownWarpSteps: how the down stage of a routed expert splits a row over a CTA's four warps (DECISIONS 136).

    python tools/fits/moe/down_steps.py [--steps N] [--holdout]

A split is Rows x Warps: 4 x 1, 2 x 2, 1 x 4 or 1 x 8. The rule takes the first of them, the fewest
warps on a row, that leaves a warp at most N steps of the K loop; a step that takes twice the
instructions below sm_80 counts twice there (long_step_without_bf16, src/ops/moe/moe.cpp). Prints
what a call loses against the best of the four, by the steps of a row and by rule.

Rows (data/moe/down_steps.csv): the microseconds of a call of moe_bench (one layer, --a8 1 --graph 1
--plans down --waits 1 --repeat 32, L2 flushed) by the down stage's schedule, the gate/up on one
plan. A cell is a board, a layer and a band of widths (to eight tokens, wider); its loss is the mean
over its widths. --holdout: each board in turn, with the limit of least loss on the others.
"""
import argparse
import collections
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("4x1", "2x2", "1x4", "1x8")
# Values of a row a warp decodes in one step (generic::rmma_step_values), 128 where not named.
STEP = {"q8": 32, "bf16": 32, "fp8": 64, "nvfp4": 64, "q6": 64, "q4": 64}
TWICE = {"bf16", "fp8", "nvfp4", "mxfp4", "iq4_nl", "iq4_xs"}  # below sm_80: the RTX 2080 Ti
BANDS = (("to 8 tokens", False), ("wider", True))


def shipped():
    text = (ROOT / "src/ops/moe/moe_internal.h").read_text(encoding="utf-8")
    return int(re.search(r"kDownWarpSteps\s*=\s*(\d+)", text)[1])


def cells():
    by = collections.defaultdict(list)
    with open(ROOT / "tools/fits/data/moe/down_steps.csv", newline="") as f:
        for r in csv.DictReader(f):
            key = tuple(r[c] for c in ("board", "down", "k", "experts", "top_k", "hidden", "gate_up"))
            by[key + (int(r["tokens"]) > 8,)].append([float(r["w" + s]) for s in SPLITS])
    for (board, down, k, *_, wide), rows in sorted(by.items()):
        steps = -(-int(k) // STEP.get(down, 128))
        steps *= 2 if board == "rtx2080ti" and down in TWICE else 1
        loss = [sum(r[i] / min(r) for r in rows) / len(rows) * 100 - 100 for i in range(len(SPLITS))]
        yield {"board": board, "k": int(k), "wide": wide, "steps": steps, "loss": dict(zip(SPLITS, loss))}


def by_steps(limit):
    return lambda c: next((s for i, s in enumerate(SPLITS) if c["steps"] <= limit << i), SPLITS[-1])


def by_k(c):
    return "1x8" if c["k"] >= 1024 else "1x4" if c["k"] >= 512 else "4x1"


def losses(cells_, pick, wide):
    return [c["loss"][pick(c)] for c in cells_ if c["wide"] == wide]


def score(v):
    return f"{sum(v) / len(v):.1f} % (worst {max(v):.1f}, {len(v)} cells)"


def mean(v):
    return sum(v) / len(v)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=shipped(), help="the limit N (the header's)")
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    all_cells = list(cells())
    for name, wide in BANDS:
        print(f"a row's steps, {name} | " + " | ".join(SPLITS))
        for lo, hi in ((1, 4), (5, 6), (7, 8), (9, 12), (13, 16), (17, 24), (25, 32), (33, 96)):
            of = [c["loss"] for c in all_cells if c["wide"] == wide and lo <= c["steps"] <= hi]
            if of:
                print(f"{lo} to {hi} ({len(of)} cells) | " + " | ".join(
                    f"{mean([x[s] for x in of]):.1f} ({max(x[s] for x in of):.1f})" for s in SPLITS))
    print("rule | " + " | ".join(name for name, _ in BANDS))
    for name, pick in (("by K", by_k), *((f"{n} steps", by_steps(n)) for n in (4, 5, 6, 7, 8, 10, 12)),
                       (f"{a.steps} steps, the header's", by_steps(a.steps))):
        print(name + " | " + " | ".join(score(losses(all_cells, pick, wide)) for _, wide in BANDS))
    out = []
    for board in sorted({c["board"] for c in all_cells}):
        rest, here = [[c for c in all_cells if (c["board"] == board) == own] for own in (False, True)]
        total = lambda of, n: mean([c["loss"][by_steps(n)(c)] for c in of])
        best = min(range(3, 17), key=lambda n: (round(total(rest, n), 2), abs(n - a.steps)))
        out.append(total(here, best))
        print(f"  {board}: the others choose {best}, which loses {out[-1]:.2f} % here; {a.steps} loses "
              f"{total(here, a.steps):.2f}, by K {mean([c['loss'][by_k(c)] for c in here]):.2f}")
    if a.holdout:
        print(f"holdout: a board left out loses {min(out):.1f} to {max(out):.1f} %")


if __name__ == "__main__":
    main()
