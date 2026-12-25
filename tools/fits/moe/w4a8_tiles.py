"""kMoeNarrowTileSlots, kMoeMiddleTileSlots, kMoeLightReadClocks, kMoeHeavyReadClocks: which int8
expert tile a wide call takes and how many CTAs of it an SM holds (DECISIONS 195).

    python tools/fits/moe/w4a8_tiles.py [--holdout]

The tile (moe.cpp w4a8_columns): 16 slots while an expert has up to kMoeNarrowTileSlots of them on
average (T x top_k / E), 32 up to kMoeMiddleTileSlots, 64 past it on a board whose SM holds two such
CTAs (moe_w4a8_wide_pays: not Turing's), 32 on the others. The count (moe_w4a8_ctas) goes by the
clocks in which an SM's share of the memory brings a weight of the bank, for every sum a block of 32
weights closes (moe_w4a8_sums):

    bytes a weight x SMs x clock / memory bandwidth / sums

As many CTAs as fit up to kMoeLightReadClocks, then what fits in half of the SM's memory, and three of
16 slots past kMoeHeavyReadClocks on a board of fewer than kMoeFewBanks DRAM banks an SM. Each pair is
the one of least mean loss, on a grid, against the best tile or the best count of the same call, or a
round one that loses no more (kMoeFewBanks lies between the boards that gain by three CTAs, 3.0 and
3.2 banks an SM, and those that lose, from 3.8 on). Prints the shipped values' loss, by board,
and for each board the pair the other boards choose with its loss there.

Rows (data/moe/w4a8_tiles.csv): the median microseconds of a call of moe_bench (one layer, --graph 1
--plans tiles --prefill, L2 flushed) on each tile, by --ctas at as many CTAs as fit (`most`), at as
many as fit in 64 KiB (`half`: four of 16 slots, two of 32) and at `three`. Turing's SM has 64 KiB:
its `most` and `half` are one run. A call at the shipped counts is priced from these columns; where
its two stages take different counts, by their shares of the weights. That is an estimate, good
enough beside another tile but not beside another count (it put a Q3_K gate/up at as many as fit
ahead by 1 %, and measured so it is 3 to 6 % behind), so the counts are judged by the calls whose
stages take one count.
"""
import argparse
import csv
import functools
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
          "gb203:70sm": "GeForce RTX 5070 Ti", "gb202:170sm": "GeForce RTX 5090",
          "tu102:68sm": "GeForce RTX 2080 Ti"}
NARROW = [x / 2 for x in range(16, 37)]     # 8 to 18 slots
MIDDLE = [x for x in range(20, 50, 2)]      # 20 to 48
LIGHT = [x / 1000 for x in range(40, 151)]  # 0.04 to 0.15 clocks a weight
HEAVY = [x / 200 for x in range(28, 45)]    # 0.14 to 0.22


@functools.cache
def header():
    return (ROOT / "src/ops/moe/moe_internal.h").read_text(encoding="utf-8")


@functools.cache
def shipped(name):
    return float(re.search(rf"{name}\s*=\s*([\d.]+)", header())[1])


def sums():
    """moe_w4a8_sums: the sums a block of 32 values closes, by the names of BYTES; one otherwise."""
    body = re.search(r"int moe_w4a8_sums\(QType format\) \{(.*?)\n\}", header(), re.S)[1]
    out, waiting = {}, []
    for case, count in re.findall(r"case QType::(\w+):|return (\d+);", body):
        if case:
            waiting.append(case.removeprefix("GGML_").lower())
        else:
            out.update((f, int(count)) for f in waiting)
            waiting = []
    return out


def boards():
    """By the data's name of a board: the DRAM bytes an SM may draw a clock, the DRAM's banks an SM,
    sixteen a channel (generic_ring_shape.h ring_dram_banks), and whether an SM's shared memory holds
    two CTAs of the 64-slot tile (moe_w4a8_wide_pays: 40 KiB each and what the driver keeps)."""
    facts = json.loads((ROOT / "src/core/data/gpu_facts.json").read_text(encoding="utf-8"))
    archs = {a["cc"]: a for a in facts["archs"]}
    out = {}
    for name, product in BOARDS.items():
        g = next(g for g in facts["gpus"] if g["name"] == product)
        arch = archs[g["cc"]]
        channel = 8 if g["memory_type"] == "GDDR7" else 16
        out[name] = (g["gbps"] * 1e9 * g["bus_bits"] / 8 / (g["sms"] * g["boost_mhz"] * 1e6),
                     16 * (g["bus_bits"] // channel) / g["sms"],
                     2 * (40960 + arch["smem_reserved_per_block"]) <= arch["build_smem_per_sm_kib"] * 1024)
    return out


def cells():
    board, closed = boards(), sums()
    with open(ROOT / "tools/fits/data/moe/w4a8_tiles.csv", newline="") as f:
        for r in csv.DictReader(f):
            us = {k: float(v) for k, v in r.items() if k[0] == "t" and k[1].isdigit() and v}
            rate, banks, wide = board[r["board"]]
            yield {"board": r["board"], "us": us, "banks": banks, "wide": wide,
                   "slots": int(r["tokens"]) * int(r["top_k"]) / int(r["experts"]),
                   # Clocks a sum of the two stages and their shares of the layer's weights: two of
                   # its three matrices are the gate/up's, or one of two where there is no gate
                   # (Nemotron's relu2 experts).
                   "stages": [(BYTES[b] / rate / closed.get(b, 1), share) for b, share in
                              ((r["gate_up"], 2 / 3 if r["gated"] == "1" else 1 / 2),
                               (r["down"], 1 / 3 if r["gated"] == "1" else 1 / 2))]}


def counts_of(r, tile, light, heavy):
    """What each stage of a call on the tile of 16 or 32 slots takes at the two limits."""
    three = tile == 16 and r["banks"] < shipped("kMoeFewBanks")
    return ["most" if clocks <= light else "three" if three and clocks > heavy else "half"
            for clocks, _ in r["stages"]]


def tile_us(r, tile, light, heavy):
    """A call on that tile at those counts."""
    return sum(share * r["us"][f"t{tile}_{count}"]
               for count, (_, share) in zip(counts_of(r, tile, light, heavy), r["stages"]))


def tile_of(r, narrow, middle):
    return 16 if r["slots"] <= narrow else 32 if r["slots"] <= middle or not r["wide"] else 64


def tile_loss(rows, narrow, middle):
    """Percent over the best tile of each call at the shipped counts: the mean, the worst."""
    loss = [r["tiles"][tile_of(r, narrow, middle)] / min(r["tiles"].values()) * 100 - 100
            for r in rows]
    return sum(loss) / len(loss), max(loss)


def count_loss(rows, light, heavy, narrow, middle):
    """The same over the best count of the call's own tile, for calls the narrow tiles serve."""
    loss = []
    for r in rows:
        tile = tile_of(r, narrow, middle)
        if tile == 64:
            continue
        best = min(v for k, v in r["us"].items() if k.startswith(f"t{tile}_"))
        loss.append(max(0.0, tile_us(r, tile, light, heavy) / best * 100 - 100))  # the shares round
    return sum(loss) / len(loss), max(loss)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    rows = list(cells())
    slots = (shipped("kMoeNarrowTileSlots"), shipped("kMoeMiddleTileSlots"))
    clocks = (shipped("kMoeLightReadClocks"), shipped("kMoeHeavyReadClocks"))
    for r in rows:
        r["tiles"] = {tile: tile_us(r, tile, *clocks) for tile in (16, 32)} | {64: r["us"]["t64"]}
    # The calls that the columns price as they run.
    even = [r for r in rows if (tile := tile_of(r, *slots)) < 64 and
            len(set(counts_of(r, tile, *clocks))) == 1]
    choose_tile = lambda some: min((tile_loss(some, n, m)[0], n, m) for n in NARROW for m in MIDDLE)[1:]
    choose_count = lambda some: min((count_loss(some, l, h, *slots)[0], l, h)
                                    for l in LIGHT for h in HEAVY)[1:]
    show = lambda x: f"mean {x[0]:.2f} %, worst {x[1]:.1f} %"
    print(f"{len(rows)} calls, each on three tiles")
    print(f"  tiles: 16 slots to {slots[0]:g}, 32 to {slots[1]:g}: {show(tile_loss(rows, *slots))}; "
          f"best pair {choose_tile(rows)}: {show(tile_loss(rows, *choose_tile(rows)))}")
    print(f"  counts, {len(even)} calls: light {clocks[0]:g}, heavy {clocks[1]:g}: "
          f"{show(count_loss(even, *clocks, *slots))}; best pair {choose_count(even)}: "
          f"{show(count_loss(even, *choose_count(even), *slots))}")
    for name, light, heavy in (("as many as fit", 9, 9), ("four of 16, two of 32", 0, 9)):
        print(f"  counts, {name} everywhere: {show(count_loss(even, light, heavy, *slots))}")
    tiles, counts = [], []
    of = lambda some, board, mine: [r for r in some if (r["board"] == board) == mine]
    for board in sorted({r["board"] for r in rows}):
        pair, count = choose_tile(of(rows, board, False)), choose_count(of(even, board, False))
        here, here_even = of(rows, board, True), of(even, board, True)
        tiles.append(tile_loss(here, *pair)[0])
        counts.append(count_loss(here_even, *count, *slots)[0])
        print(f"  {board}: tiles {show(tile_loss(here, *slots))} (the others choose {pair[0]:g}, "
              f"{pair[1]:g}: {tiles[-1]:.2f}); counts {show(count_loss(here_even, *clocks, *slots))} "
              f"({count[0]:g}, {count[1]:g}: {counts[-1]:.2f})")
    if a.holdout:
        print(f"holdout: a board left out loses {min(tiles):.1f} to {max(tiles):.1f} % by the tiles, "
              f"{min(counts):.1f} to {max(counts):.1f} % by the counts")


if __name__ == "__main__":
    main()
