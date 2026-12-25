"""kMoeNarrowTileSlots, kMoeMiddleTileSlots, kMoeLightReadClocks, kMoeHeavyReadClocks: which int8
expert tile a wide call takes and how many CTAs of it an SM holds (DECISIONS 195).

    python tools/fits/moe/w4a8_tiles.py [--holdout]

The tile (moe.cpp w4a8_columns): 16 slots while an expert has up to kMoeNarrowTileSlots of them on
average (T x top_k / E), 32 up to kMoeMiddleTileSlots, 64 past it. The count (moe_w4a8_ctas) goes by
the clocks in which an SM's share of the memory brings a weight of the bank, for every sum a block of
32 weights closes:

    bytes a weight x SMs x clock / memory bandwidth / sums

As many CTAs as fit up to kMoeLightReadClocks, then what fits in half of the SM's memory, and three of
16 slots past kMoeHeavyReadClocks on a board of fewer than kMoeFewBanks DRAM banks an SM. Each pair is
the one of least mean loss, on a grid, against the best tile or the best count of the same call; the
shipped values are round ones beside it (kMoeFewBanks lies between the boards that gain by three CTAs,
3.0 and 3.2 banks an SM, and those that lose, from 3.8 on). Prints the shipped values' loss, by board,
and for each board the pair the other boards choose with its loss there.

Rows (data/moe/w4a8_tiles.csv): the median microseconds of a call of moe_bench (one layer, --graph 1
--plans tiles --prefill, L2 flushed) on each tile: at the shipped counts (`law`), and by --ctas at as
many CTAs as fit (`most`), at as many as fit in 64 KiB (`half`: four of 16 slots, two of 32) and at
`three`.
"""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# Bytes a weight, scales and minima included (core/format_facts.h).
BYTES = {"iq2_xxs": 66 / 256, "iq2_xs": 74 / 256, "iq2_s": 82 / 256, "q2_k": 84 / 256,
         "iq3_xxs": 104 / 256, "iq3_s": 110 / 256, "q3_k": 110 / 256, "iq4_xs": 136 / 256,
         "iq4_nl": 18 / 32, "q4_0": 18 / 32, "q4_k": 144 / 256, "q5_k": 176 / 256,
         "q5_1": 24 / 32, "q6_k": 210 / 256, "q8": 34 / 32, "mxfp4": 17 / 32, "nvfp4": 9 / 16}
BOARDS = {"ga106:28sm": "GeForce RTX 3060", "ga102:82sm": "GeForce RTX 3090",
          "ad106:34sm": "GeForce RTX 4060 Ti", "ad104:60sm": "GeForce RTX 4070 Ti",
          "ad103:66sm": "GeForce RTX 4070 Ti SUPER", "ad102:128sm": "GeForce RTX 4090",
          "gb203:70sm": "GeForce RTX 5070 Ti", "gb202:170sm": "GeForce RTX 5090"}
SUMS = {"nvfp4": 2, "q2_k": 4}  # the sums a block of 32 values closes; one otherwise
NARROW = [x / 2 for x in range(16, 37)]     # 8 to 18 slots
MIDDLE = [x for x in range(20, 50, 2)]      # 20 to 48
LIGHT = [x / 200 for x in range(8, 31)]     # 0.04 to 0.15 clocks a weight
HEAVY = [x / 1000 for x in range(140, 221)]  # 0.14 to 0.22


def shipped(name):
    text = (ROOT / "src/ops/moe/moe_internal.h").read_text(encoding="utf-8")
    return float(re.search(rf"{name}\s*=\s*([\d.]+)", text)[1])


def boards():
    """By the data's name of a board: the DRAM bytes an SM may draw a clock, and the DRAM's banks an
    SM, sixteen a channel (generic_ring_shape.h ring_dram_banks)."""
    facts = json.loads((ROOT / "src/core/data/gpu_facts.json").read_text(encoding="utf-8"))
    out = {}
    for name, product in BOARDS.items():
        g = next(g for g in facts["gpus"] if g["name"] == product)
        channel = 8 if g["memory_type"] == "GDDR7" else 16
        out[name] = (g["gbps"] * 1e9 * g["bus_bits"] / 8 / (g["sms"] * g["boost_mhz"] * 1e6),
                     16 * (g["bus_bits"] // channel) / g["sms"])
    return out


def cells():
    board = boards()
    with open(ROOT / "tools/fits/data/moe/w4a8_tiles.csv", newline="") as f:
        for r in csv.DictReader(f):
            us = {k: float(v) for k, v in r.items() if k[0] == "t" and k[1].isdigit() and v}
            rate, banks = board[r["board"]]
            yield {"board": r["board"], "us": us, "banks": banks,
                   "slots": int(r["tokens"]) * int(r["top_k"]) / int(r["experts"]),
                   # Clocks a sum of the two stages and their shares of the layer's weights: two of
                   # its three matrices are the gate/up's, or one of two where there is no gate
                   # (Nemotron's relu2 experts).
                   "stages": [(BYTES[b] / rate / SUMS.get(b, 1), share) for b, share in
                              ((r["gate_up"], 2 / 3 if r["gated"] == "1" else 1 / 2),
                               (r["down"], 1 / 3 if r["gated"] == "1" else 1 / 2))]}


def tile_loss(rows, narrow, middle):
    """Percent over the best tile of each call: the mean, the worst."""
    loss = []
    for r in rows:
        own = "t16_law" if r["slots"] <= narrow else "t32_law" if r["slots"] <= middle else "t64"
        loss.append(r["us"][own] / min(r["us"][k] for k in ("t16_law", "t32_law", "t64")) * 100 - 100)
    return sum(loss) / len(loss), max(loss)


def count_loss(rows, light, heavy, narrow, middle):
    """The same over the best count of the call's own tile, for calls the narrow tiles serve; a
    layer whose stages take different counts, by their shares of the weights."""
    few = shipped("kMoeFewBanks")
    loss = []
    for r in rows:
        if r["slots"] > middle:
            continue
        small = r["slots"] <= narrow
        tile = "t16_" if small else "t32_"
        us = 0
        for clocks, share in r["stages"]:
            three = small and clocks > heavy and r["banks"] < few
            us += share * r["us"][tile + ("most" if clocks <= light else "three" if three else "half")]
        best = min(v for k, v in r["us"].items() if k.startswith(tile) and k != tile + "law")
        loss.append(us / best * 100 - 100)
    return sum(loss) / len(loss), max(loss)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    rows = list(cells())
    slots = (shipped("kMoeNarrowTileSlots"), shipped("kMoeMiddleTileSlots"))
    clocks = (shipped("kMoeLightReadClocks"), shipped("kMoeHeavyReadClocks"))
    choose_tile = lambda some: min((tile_loss(some, n, m)[0], n, m) for n in NARROW for m in MIDDLE)[1:]
    choose_count = lambda some: min((count_loss(some, l, h, *slots)[0], l, h)
                                    for l in LIGHT for h in HEAVY)[1:]
    show = lambda x: f"mean {x[0]:.2f} %, worst {x[1]:.1f} %"
    print(f"{len(rows)} calls, each on three tiles")
    print(f"  tiles: 16 slots to {slots[0]:g}, 32 to {slots[1]:g}: {show(tile_loss(rows, *slots))}; "
          f"best pair {choose_tile(rows)}: {show(tile_loss(rows, *choose_tile(rows)))}")
    print(f"  counts: light {clocks[0]:g}, heavy {clocks[1]:g}: {show(count_loss(rows, *clocks, *slots))}; "
          f"best pair {choose_count(rows)}: {show(count_loss(rows, *choose_count(rows), *slots))}")
    for name, light, heavy in (("as many as fit", 9, 9), ("four of 16, two of 32", 0, 9)):
        print(f"  counts, {name} everywhere: {show(count_loss(rows, light, heavy, *slots))}")
    tiles, counts = [], []
    for board in sorted({r["board"] for r in rows}):
        others, here = [[r for r in rows if (r["board"] == board) == mine] for mine in (False, True)]
        pair, count = choose_tile(others), choose_count(others)
        tiles.append(tile_loss(here, *pair)[0])
        counts.append(count_loss(here, *count, *slots)[0])
        print(f"  {board}: tiles {show(tile_loss(here, *slots))} (the others choose {pair[0]:g}, "
              f"{pair[1]:g}: {tiles[-1]:.2f}); counts {show(count_loss(here, *clocks, *slots))} "
              f"({count[0]:g}, {count[1]:g}: {counts[-1]:.2f})")
    if a.holdout:
        print(f"holdout: a board left out loses {min(tiles):.1f} to {max(tiles):.1f} % by the tiles, "
              f"{min(counts):.1f} to {max(counts):.1f} % by the counts")


if __name__ == "__main__":
    main()
