"""kMoeWideReadBytes and kMoeStreamReadBytes: how long a verify keeps the streaming expert tiles
(DECISIONS 184).

    python tools/fits/moe/wide_slots.py [--holdout]

A call of T tokens gives an expert T x top_k / E slots on average. The streaming plans (jobs of
eight slots, the gate/up on R8 or on the register MMA by r8_mean_slots) read an expert's weights
again for each eight of them, (slots + 3.5) / 8 times on average; a tile of 64 slots reads them once
and multiplies its 64 columns whatever it has. In the time of reading so many bytes a weight, `b`
those of the format:

    a streaming call   (slots + 3.5) / 8 x max(b, kMoeStreamReadBytes)
    a wide one         kMoeWideReadBytes

A call keeps the streaming tiles while the first is no more than the second and b is not either: of
heavier weights both tiles wait for the memory, and the wide one reads them once
(narrow_mean_slots, src/ops/moe/moe_internal.h). A call of fewer tokens than a wide tile has columns
always does.

The pair is chosen so that no call that keeps the streaming tiles is behind the wide ones (by more
than TIE, the bench's own spread), and among such pairs by the least mean loss against the better of
the two; of equal pairs, the one that changes over first. Prints the shipped pair's score, its
neighbours', and for each board the pair the other boards choose with its score there.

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
R8_SLOTS = {"q4_0": "kR8MeanSlotsCheap", "q4_k": "kR8MeanSlotsDear", "q5_k": "kR8MeanSlotsDear",
            "q5_1": "kR8MeanSlotsDear"}
# Bytes a weight, scales and minima included (core/format_facts.h).
BYTES = {"iq2_xxs": 66 / 256, "iq2_xs": 74 / 256, "iq2_s": 82 / 256, "iq3_xxs": 104 / 256,
         "iq3_s": 110 / 256, "iq4_xs": 136 / 256, "q4_0": 18 / 32, "q4_k": 144 / 256,
         "q5_k": 176 / 256, "q6_k": 210 / 256, "q8": 34 / 32, "mxfp4": 17 / 32, "nvfp4": 9 / 16,
         "fp8": 1, "bf16": 2}
WIDE = [x / 20 for x in range(18, 33)]    # 0.9 to 1.6
STREAM = [x / 20 for x in range(8, 21)]   # 0.4 to 1.0
TILE = 64  # kJobColumns
TIE = 0.5  # %


def shipped(name):
    text = (ROOT / "src/ops/moe/moe_internal.h").read_text(encoding="utf-8")
    return float(re.search(rf"{name}\s*=\s*([\d.]+)", text)[1])


def cells():
    limit = {n: shipped(n) for n in ("kR8MeanSlots", *set(R8_SLOTS.values()))}
    with open(ROOT / "tools/fits/data/moe/wide_slots.csv", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["tokens"]) < TILE:
                continue
            slots = int(r["tokens"]) * int(r["top_k"]) / int(r["experts"])
            r8 = r["r8"] and slots <= limit[R8_SLOTS.get(r["gate_up"], "kR8MeanSlots")]
            size = (2 * BYTES[r["gate_up"]] + BYTES[r["down"]]) / 3
            yield {"board": r["board"], "slots": slots, "bytes": size,
                   "stream": float(r["r8"] if r8 else r["rmma"]), "wide": float(r["wide"])}


def streams(r, wide, stream):
    return r["bytes"] <= wide and r["slots"] <= 8 * wide / max(r["bytes"], stream) - 3.5


def score(rows, wide, stream):
    """Percent: the calls kept on the streaming tiles behind the wide ones at most, the mean loss."""
    behind, loss = 0.0, 0.0
    for r in rows:
        keep = streams(r, wide, stream)
        if keep:
            behind = max(behind, r["stream"] / r["wide"] * 100 - 100)
        loss += r["stream" if keep else "wide"] / min(r["stream"], r["wide"]) * 100 - 100
    return behind, loss / len(rows)


def choose(rows):
    fine = []
    for w in WIDE:
        for s in STREAM:
            behind, loss = score(rows, w, s)
            if s < w and behind <= TIE:
                fine.append((round(loss, 6), w / s, w, s))
    return min(fine)[2:]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    rows, held = list(cells()), []
    own = (shipped("kMoeWideReadBytes"), shipped("kMoeStreamReadBytes"))
    print(f"{len(rows)} calls of {TILE} tokens and more")
    for w, s in sorted({own, choose(rows), (own[0] - .1, own[1]), (own[0] + .1, own[1]),
                        (own[0], own[1] - .1), (own[0], own[1] + .1)}):
        behind, loss = score(rows, w, s)
        kept = sum(streams(r, w, s) for r in rows)
        print(f"  wide {w:.2f} stream {s:.2f}: {kept} keep the streaming tiles, at most {behind:.1f} % "
              f"behind the wide ones; mean loss {loss:.2f} %{'  <- shipped' if (w, s) == own else ''}")
    for board in sorted({r["board"] for r in rows}):
        others, here = [[r for r in rows if (r["board"] == board) == mine] for mine in (False, True)]
        pair = choose(others)
        behind, loss = score(here, *pair)
        held.append(behind)
        print(f"  {board}: the others choose {pair[0]:.2f}, {pair[1]:.2f}: at most {behind:.1f} % "
              f"behind here, mean loss {loss:.2f} % (the shipped {score(here, *own)[1]:.2f})")
    if a.holdout:
        print(f"holdout: a board left out loses {min(held):.1f} to {max(held):.1f} %")


if __name__ == "__main__":
    main()
