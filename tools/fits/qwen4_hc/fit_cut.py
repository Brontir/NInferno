#!/usr/bin/env python3
"""The law that cuts a call of Qwen4's int8 hyper-connection mix into CTAs (src/ops/qwen4_hc/
int8_cut.h: cut_of and its costs) from tools/fits/data/qwen4_hc/cuts.csv: the mix of 9 to 4096
columns, up in Q8_0 and in Q4_K, timed in the cuts a call can take on nine boards. A cut is
eights:slices:bands:tiles, as in the header. Microseconds, medians of a benchmark that runs the
mixes one behind another.

The data has every cut of down and every one of up, not every pair: a pair's time is the sum of what
its two halves add to a pair that was timed. The loss of a call: how much slower the cut of the
fewest steps is than the call's best one. The costs are the least mean loss on a grid, one set for
the boards whose kernels start before their input is there (RTX 50) and one for the others. The
boards of HELD are left out of the fit.

    python tools/fits/qwen4_hc/fit_cut.py             the fit, and the stated costs' loss by board
    python tools/fits/qwen4_hc/fit_cut.py --holdout   the stated costs' loss on the boards left out
    python tools/fits/qwen4_hc/fit_cut.py --cuts      tests/fixtures/qwen4_hc/cuts.csv: the law's
                                                      cuts, which the host test holds the header to

Python 3 alone.
"""
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tools/fits/data/qwen4_hc/cuts.csv"
HEADER = ROOT / "src/ops/qwen4_hc/int8_cut.h"
FACTS = ROOT / "src/core/data/gpu_facts.json"
HELD = ("RTX 5090", "RTX 3090", "RTX 2080 Ti")
COSTS = ("up_start", "down_start", "band_start", "slice_load", "read_again")
# The mix of Qwen4: 4 streams of 2048 channels, 256 + 4 rows of down, whose K go in slices of 512.
SLICES, TURN, GROUPS = 16, 4, 32
DOWN_BYTES, UP_BYTES = 8192 * 260, {"q8": 8192 * 256, "q4k": 8192 * 144}
COLUMN_BYTES = 2048 * (4 * 4 + 2)  # the residual and the block's output
WIDTHS = (9, 12, 16, 17, 24, 32, 33, 40, 48, 56, 64, 80, 96, 128, 192, 256, 512, 1024, 2048, 4096)


def ceil_div(a, b):
    return -(-a // b)


class Board:
    def __init__(self, name, sms, l2_mib):
        self.name, self.sms, self.l2 = name, sms, int(l2_mib * 2**20)
        self.early = name.startswith("RTX 50")
        # Turing's 64 KB of shared memory take a tile of 16 columns, not of 32.
        self.eights = 2 if name.startswith("RTX 20") else 4
        self.four_bands = 4 if self.early else 8


def boards():
    out = {}
    for row in json.loads(FACTS.read_text(encoding="utf-8"))["gpus"]:
        name = row["name"].removeprefix("GeForce ")
        out.setdefault(name, Board(name, row["sms"], row.get("l2_mib", 0)))
    return out


def calls(facts):
    """(board, up, tokens) -> {cut: microseconds}, a cut that was not timed made up of two halves."""
    out = {}
    for line in DATA.read_text(encoding="utf-8").splitlines()[1:]:
        board, up, tokens, cuts = line.split(",")
        timed = {}
        for cut in cuts.split():
            shape, us = cut.split("=")
            timed[tuple(map(int, shape.split(":")))] = float(us)
        whole = {}
        for eights in {cut[0] for cut in timed}:
            half = {cut[1:]: us for cut, us in timed.items() if cut[0] == eights}
            # The pair the others differ from in one half.
            base = max(half, key=lambda c: sum(c[:2] == d[:2] or c[2] == d[2] for d in half))
            downs = {c[:2]: us for c, us in half.items() if c[2] == base[2]}
            ups = {c[2]: us for c, us in half.items() if c[:2] == base[:2]}
            for (down, x), (tiles, y) in itertools.product(downs.items(), ups.items()):
                whole[(eights, *down, tiles)] = half.get((*down, tiles), x + y - half[base])
        out[facts[board], up, int(tokens)] = whole
    return out


def cut_of(board, up, tokens, costs):
    """The header's cut_of."""
    up_start, down_start, band_start, slice_load, read_again = costs

    def busiest(ctas, steps):
        return ceil_div(ctas, board.sms) * steps

    def again(size, passes):
        return 0.0 if 2 * size <= board.l2 else read_again * size / 2**20 * (passes - 1)

    def runs(side, tiles):
        return ceil_div(tiles, max(1, board.sms // side))

    best, least, eights = None, float("inf"), board.eights
    while eights:
        tiles = ceil_div(tokens, 8 * eights)
        offers = [(1, 1), (1, 2)]
        if eights == 1 and tokens <= board.four_bands:
            offers.append((1, 4))
        offers.append((TURN, 1))
        down, half = float("inf"), None
        for in_turn, bands in offers:
            side, share = SLICES // in_turn * bands, in_turn / bands
            start = band_start if bands > 1 else down_start
            steps = busiest(side * tiles, start + share * (slice_load + eights))
            steps += again(DOWN_BYTES, runs(side, tiles))
            steps += again(tokens * COLUMN_BYTES, bands if side * tiles > board.sms else 1)
            if steps < down:
                down, half = steps, (in_turn, bands)
        rest, turns, run = float("inf"), None, 1
        while run < 2 * tiles:
            in_turn = min(run, tiles)
            side = ceil_div(tiles, in_turn)
            steps = busiest(GROUPS * side, up_start + eights * in_turn)
            steps += again(UP_BYTES[up], runs(GROUPS, side))
            if steps < rest:
                rest, turns = steps, in_turn
            run *= 2
        if down + rest < least:
            least, best = down + rest, (eights, *half, turns)
        eights //= 2
    return best


def loss(call, cuts, costs):
    """How much slower the law's cut is than the best; the nearest timed one stands for a cut that
    was not timed."""
    board, up, tokens = call
    cut = cut_of(board, up, tokens, costs)
    if cut not in cuts:
        cut = min(cuts, key=lambda c: (c[0] != cut[0], c[1:3] != cut[1:3], abs(c[3] - cut[3])))
    return cuts[cut] / min(cuts.values()) - 1


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def stated():
    """{early: the costs in the header}"""
    text = HEADER.read_text(encoding="utf-8")
    out = {}
    for early, name in ((False, "kCutCosts"), (True, "kEarlyCutCosts")):
        values = re.search(r"CutCosts %s\{([^}]*)\}" % name, text).group(1)
        out[early] = tuple(float(v.strip().rstrip("F")) for v in values.split(","))
    return out


def fitted(data, early):
    """The five least mean losses on the grid, by costs."""
    seen = {c: cuts for c, cuts in data.items() if c[0].early == early and c[0].name not in HELD}
    grid = itertools.product((0.5, 1.0, 1.5), (1.0, 2.0, 3.0, 4.0, 5.0), (0.0, 1.0, 2.0, 3.0),
                             (0.0, 0.25, 0.5, 0.75, 1.0, 2.0), (0.0, 0.5, 1.0, 1.5))
    scored = sorted((mean(loss(c, cuts, costs) for c, cuts in seen.items()), costs) for costs in grid)
    return scored[:5]


def main(args):
    facts = boards()
    costs = stated()
    if args == ["--cuts"]:
        sys.stdout.reconfigure(newline="\n")
        print("board,sms,l2_bytes,early,eights,four_bands_tokens,up_bytes,tokens,cut")
        for name in ("RTX 5090", "RTX 5070 Ti", "RTX 5070", "RTX 5060 Ti", "RTX 4090", "RTX 4080",
                     "RTX 4070 Ti SUPER", "RTX 4070 Ti", "RTX 4060 Ti", "RTX 3090", "RTX 3070",
                     "RTX 3060", "RTX 2080 Ti"):
            b = facts[name]
            for up, tokens in itertools.product(UP_BYTES, WIDTHS):
                cut = ":".join(map(str, cut_of(b, up, tokens, costs[b.early])))
                print(f"{name},{b.sms},{b.l2},{int(b.early)},{b.eights},{b.four_bands},"
                      f"{UP_BYTES[up]},{tokens},{cut}")
        return
    data = calls(facts)
    if args == ["--holdout"]:
        held = {c: cuts for c, cuts in data.items() if c[0].name in HELD}
        score = mean(loss(c, cuts, costs[c[0].early]) for c, cuts in held.items())
        print(f"{len(held)} calls of {', '.join(sorted({c[0].name for c in held}))}")
        print(f"holdout: {100 * score:.1f} %")
        return
    for early in (False, True):
        print("RTX 50:" if early else "the others:", ", ".join(COSTS))
        for score, values in fitted(data, early):
            print(f"  {100 * score:.2f} %  {values}")
        print(f"  stated {costs[early]}")
    for name in dict.fromkeys(c[0].name for c in data):
        losses = [loss(c, cuts, costs[c[0].early]) for c, cuts in data.items() if c[0].name == name]
        print(f"{name:18s} {'left out' if name in HELD else 'fitted  '} {len(losses):3d} calls, "
              f"mean loss {100 * mean(losses):.1f} %, worst {100 * max(losses):.0f} %")


if __name__ == "__main__":
    main(sys.argv[1:])
