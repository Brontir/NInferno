#!/usr/bin/env python3
"""The wide tile's law (src/ops/generic/generic_wide_shape.h: wide_clocks and its constants) from
tools/fits/data/wide_tile/plans.csv: 440 prefill calls of the tile (five Q4_K matrices, 32 to 1,024
tokens) on eight boards, their weights read from the DRAM as a prompt finds them. Each is timed at the
three unit widths and at several ways to share the last wave (`own`, the parts of K that the CTA which
stores a unit sums itself; 0: every SM sums parts and a second kernel adds them up; the parts' count:
one CTA a unit). Microseconds, the best of three runs.

The law gives a plan's clocks as a sum of counts, each a constant times what the plan has of it, and
the slower of two CTAs where one waits for the other. The constants are fitted in two steps: by least
squares on the logarithm of the times, with a speed a board; from there, by steps of one constant at a
time, for the least mean loss. The loss of a call: how much slower the plan of the fewest clocks is than
the call's best one, the plans within a few percent of the fewest clocks weighed in, so that it moves
with the constants. The RTX 5090 is left out of the fit: its loss is that of a board the law has not
seen.

    python tools/fits/wide_tile/fit_plan.py             the fit, and the stated constants' loss
    python tools/fits/wide_tile/fit_plan.py --holdout   the RTX 5090's loss under that fit
    python tools/fits/wide_tile/fit_plan.py --each      each board's loss under a fit without it

Python 3 alone.
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tools/fits/data/wide_tile/plans.csv"
HEADER = ROOT / "src/ops/generic/generic_wide_shape.h"
FACTS = ROOT / "src/core/data/gpu_facts.json"
WIDTHS = (32, 64, 96)
NAMES = ("superblock 32", "superblock 64", "superblock 96", "start", "start a token", "handed",
         "added", "added a token", "collected 256 bytes", "spilled")
UNIT = NAMES.index("superblock 96")  # the constant the others are in terms of
# Where the fit starts, and how far a constant the data says little of stays from it.
FROM = (6400.0, 9500.0, 13600.0, 6500.0, 70.0, 2100.0, 900.0, 25.0, 30.0, 1.5)
PRIOR = 1.0
SUMS_OF_L2 = 4  # kWideSumsOfL2
HELD = "RTX 5090"


def boards():
    """name -> (L2 bytes, DRAM bytes a clock of the SMs)"""
    out = {}
    for row in json.loads(FACTS.read_text(encoding="utf-8"))["gpus"]:
        rate = row["bus_bits"] / 8 * row["gbps"] * 1e9
        out[row["name"].removeprefix("GeForce ")] = (row.get("l2_mib", 0) * 2**20,
                                                     rate / (row["boost_mhz"] * 1e6))
    return out


def calls():
    """(board, sms, rows, superblocks, tokens) -> [(columns, own, microseconds, preparation)]"""
    out = {}
    for line in DATA.read_text(encoding="utf-8").splitlines()[1:]:
        board, sms, rows, k, tokens, columns, prepare, plans = line.split(",")
        key = (board, int(sms), int(rows), int(k) // 256, int(tokens))
        for plan in plans.split():
            own, us = plan.split(":")
            out.setdefault(key, []).append((int(columns), int(own), float(us), float(prepare)))
    return out


BOARDS = boards()


def counts(call, columns, own, constants):
    """What the plan has of each constant, by the branch `constants` say is the slower one: the
    counts of wide_clocks."""
    board, sms, rows, superblocks, tokens = call
    part = (superblocks + 15) // 16
    parts = -(-superblocks // part)
    units = -(-rows // 256) * -(-tokens // columns)
    at = WIDTHS.index(columns)
    n = [0.0] * len(NAMES)
    over = units % sms
    if over == 0 or own >= parts:
        waves = -(-units // sms)
        n[at], n[3], n[4] = waves * superblocks, waves, waves * columns
        return n
    whole = units // sms
    n[at], n[3], n[4] = whole * superblocks, whole + 1, (whole + 1) * columns
    handed = over * (parts - own)
    helpers = min(handed, sms - over if own > 0 else sms)
    each = -(-handed // helpers)
    helper = each * (part * constants[at] + constants[5])
    if own > 0 and own * part * constants[at] >= helper:
        n[at] += own * part
    else:
        n[at] += each * part
        n[5] = each
    of_part = (columns // 8 + 1) * 4096
    l2, dram = BOARDS[board]
    n[9] = max(0, handed * of_part - l2 / SUMS_OF_L2) / dram
    if own > 0:
        n[6], n[7] = parts - own, (parts - own) * columns
    else:
        warps = max(1, min(8, -(-over * 8 // sms)))
        n[8] = parts * of_part / 8 * warps / 256
    return n


def clocks(call, columns, own, constants):
    return sum(c * v for c, v in zip(counts(call, columns, own, constants), constants))


def solved(matrix, right):
    """Gaussian elimination with pivoting."""
    n = len(right)
    rows = [list(row) + [r] for row, r in zip(matrix, right)]
    for i in range(n):
        p = max(range(i, n), key=lambda j: abs(rows[j][i]))
        rows[i], rows[p] = rows[p], rows[i]
        for j in range(i + 1, n):
            f = rows[j][i] / rows[i][i]
            for k in range(i, n + 1):
                rows[j][k] -= f * rows[i][k]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (rows[i][n] - sum(rows[i][k] * x[k] for k in range(i + 1, n))) / rows[i][i]
    return x


def fitted(timed):
    """Gauss-Newton on log(clocks / speed / time), over the plans within a third of their call's
    best: the ones a choice is among. The constants, and each board's clocks a nanosecond."""
    near = []
    for call, plans in timed.items():
        best = min(us for _, _, us, _ in plans)
        near += [(call, c, own, us) for c, own, us, _ in plans if us <= best * 4 / 3]
    names = sorted({call[0] for call in timed})
    constants = list(FROM)
    size = len(constants)
    speeds = {}
    for _ in range(14):
        n = size + len(names)
        normal = [[0.0] * n for _ in range(n)]
        right = [0.0] * n
        lines = []
        for call, c, own, us in near:
            has = counts(call, c, own, constants)
            total = sum(h * v for h, v in zip(has, constants))
            lines.append((call[0], [h * v / total for h, v in zip(has, constants)],
                          math.log(total / us)))
        for board in names:
            ratios = [e for b, _, e in lines if b == board]
            speeds[board] = sum(ratios) / len(ratios)
        for board, share, ratio in lines:
            at = size + names.index(board)
            error = speeds[board] - ratio
            used = [(i, s) for i, s in enumerate(share) if s] + [(at, -1.0)]
            for i, a in used:
                right[i] += a * error
                for j, b in used:
                    normal[i][j] += a * b
        for i in range(size):
            normal[i][i] += PRIOR
            right[i] += PRIOR * math.log(FROM[i] / constants[i])
        step = solved(normal, right)
        constants = [v * math.exp(max(-0.5, min(0.5, s))) for v, s in zip(constants, step)]
    return constants, {b: math.exp(v) / 1000 for b, v in speeds.items()}


def loss(timed, constants, near=0.02):
    """The mean over the calls, a plan weighed by how near its clocks are to the fewest."""
    total = 0.0
    for call, plans in timed.items():
        best = min(us + prepare for _, _, us, prepare in plans)
        cost = [clocks(call, p[0], p[1], constants) for p in plans]
        least = min(cost)
        weight = [math.exp((1 - c / least) / near) for c in cost]
        total += sum(w * ((p[2] + p[3]) / best - 1) for w, p in zip(weight, plans)) / sum(weight)
    return total / len(timed)


def tuned(timed, constants):
    """The constants of the least loss that steps of one of them at a time come to."""
    best = loss(timed, constants)
    for step in (0.15, 0.08, 0.04, 0.02):
        for _ in range(3):
            moved = False
            for i in (i for i in range(len(constants)) if i != UNIT):
                for factor in (1 + step, 1 / (1 + step)):
                    while True:
                        tried = list(constants)
                        tried[i] *= factor
                        got = loss(timed, tried)
                        if got >= best - 1e-6:
                            break
                        constants, best, moved = tried, got, True
            if not moved:
                break
    return constants


def losses(timed, constants):
    """By board: how much slower than its best plan each call runs at the law's, the preparation of
    the activation counted."""
    out = {}
    for call, plans in timed.items():
        taken = min(plans, key=lambda p: clocks(call, p[0], p[1], constants))
        best = min(us + prepare for _, _, us, prepare in plans)
        out.setdefault(call[0], []).append((taken[2] + taken[3]) / best - 1)
    return out


def stated():
    """The header's constants."""
    text = HEADER.read_text(encoding="utf-8")
    m = re.search(r"return \{columns == 96\s*\? (\d+)\s*: columns == 64 \? (\d+)\s*: (\d+),\s*"
                  r"(\d+) \+ (\d+) \* columns, (\d+), (\d+) \+ (\d+) \* columns\};", text)
    rate = re.search(r"kWideCollectBytes = (\d+);", text)
    spill = re.search(r"kWideSpillTenths\s*= (\d+);", text)
    share = re.search(r"kWideSumsOfL2\s*= (\d+);", text)
    if not (m and rate and spill and share and int(share[1]) == SUMS_OF_L2):
        sys.exit(f"{HEADER}: wide_clocks_of is not as this script reads it")
    v = [float(x) for x in m.groups()]
    return [v[2], v[1], v[0], v[3], v[4], v[5], v[6], v[7], 256 / float(rate[1]),
            float(spill[1]) / 10]


def line(name, values):
    return (f"{name:<28} {len(values):>4} calls, mean {100 * sum(values) / len(values):4.1f} %, "
            f"worst {100 * max(values):4.1f} %, over 3 %: {sum(v > 0.03 for v in values)}")


def left_out(timed, board):
    """A board's losses under a fit without it."""
    others = {c: p for c, p in timed.items() if c[0] != board}
    constants = tuned(others, fitted(others)[0])
    return losses({c: p for c, p in timed.items() if c[0] == board}, constants)[board]


def main():
    timed = calls()
    if "--holdout" in sys.argv[1:]:
        mine = left_out(timed, HELD)
        print(line(HELD, mine))
        print(f"holdout: {100 * sum(mine) / len(mine):.1f} %")
        return
    if "--each" in sys.argv[1:]:
        every = []
        for board in sorted({call[0] for call in timed}):
            mine = left_out(timed, board)
            print(line(board, mine), flush=True)
            every += mine
        print(line("each left out", every))
        return
    seen = {c: p for c, p in timed.items() if c[0] != HELD}
    constants, speeds = fitted(seen)
    constants = tuned(seen, constants)
    scale = stated()[UNIT] / constants[UNIT]
    print("fitted, in the clocks of the stated superblock of 96 tokens, and stated:")
    for name, v, s in zip(NAMES, constants, stated()):
        # the last one is a factor of bytes over the DRAM's own rate
        print(f"  {name:<20} {v * scale:9.2f} {s:9.2f}")
    for name, values in (("fitted", constants), ("stated", stated())):
        by = losses(timed, values)
        for board, mine in sorted(by.items()):
            print(line(f"{name}: {board}", mine))
        print(line(name, [v for mine in by.values() for v in mine]))
    for board, speed in sorted(speeds.items()):
        print(f"{board:<20} {speed * scale:.2f} of those clocks a nanosecond")


if __name__ == "__main__":
    main()
