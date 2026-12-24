#!/usr/bin/env python3
"""The prompt attention's costs a CTA (src/product/choice/choice_constants.h: kAttentionTileCost,
kFp8AttentionTileCost, kBf16AttentionTileCost) from tools/fits/data/prefill/attention_tiles.json: the time of
one layer's call of 1024 tokens after a prefix, by card and KV codec (Qwen3.5 9B's 16 heads over 4).

    python tools/fits/prefill/fit_attention_tiles.py [--holdout]
    python tools/fits/prefill/fit_attention_tiles.py --collect CARD=CSV[,CSV...] ...

A CTA costs `cta` SM-clocks at the board's reference clock, and the keys it reads theirs; the grid is dealt
to the SMs as the kernel issues it (choice.cpp prefill_attention_tiled_seconds, whose deal this repeats:
ninferno_choice_test holds the constants to the same rows). A generation's cards are fitted together, least
squares of the relative error. --holdout predicts each card by the fit of its generation's others.

--collect puts a card's rows in the file, the median over its runs of ninferno_causal_softmax_attention_bench:
    ninferno_causal_softmax_attention_bench --entry append --geometry d256-h16-kv4 --kv-dtype all
        --tokens 1024 --context 0,1024,...,20480 --execution eager --cache cold --csv-out CARD.csv
"""
import csv
import heapq
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ROWS = ROOT / "tools/fits/data/prefill/attention_tiles.json"
FACTS = ROOT / "src/core/data/gpu_facts.json"
NOTE = ("us: the median time of one layer's prompt attention over 1024 tokens after `prefix` "
        "(ninferno_causal_softmax_attention_bench, d256-h16-kv4, cold L2); fit_attention_tiles.py")
WIDTH, HEADS = 1024, 16
PREFIXES = (0, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 20480)
GENERATIONS = {86: "ga10x", 89: "ada", 120: "gb20x"}
KINDS = {"int8": ("in_chunk", "prefix", "cta"), "fp8": ("key", "cta"), "bf16": ("in_chunk", "prefix")}
START = {"int8": (300, 180, 10000), "fp8": (180, 30000), "bf16": (170, 140)}
HALF_CTA = 0.72         # ops/softmax_attention/dense/causal_cache/int8/prompt_fast_cost.h
MERGE_DRAM_SHARE = 0.9  # choice_constants.h kAttentionMergeDramShare
MERGE_L2_SHARE = 3.0    # kAttentionMergeL2Share


def deal(ctas, sms):
    """The time of a grid whose CTAs go, in order, to the SM that frees first."""
    free = [0.0] * min(sms, len(ctas))
    for c in ctas:
        heapq.heapreplace(free, free[0] + c)
    return max(free)


def int8_layout(width, heads, sms):
    """(half-height CTAs throughout, leading half-height slots): int8_prompt_fast_layout."""
    def up(a, b):
        return -(-a // b)

    def makespan(wide, narrow):
        return deal([1.0] * wide + [HALF_CTA] * narrow, sms) if wide + narrow else 0.0

    best, slots = makespan(up(width, 128) * heads, 0), 0
    for s in range(1, min(up(width, 64), 2 * up(2 * sms, heads)) + 1):
        cost = makespan(up(max(width - s * 64, 0), 128) * heads, s * heads)
        if cost < best - 1e-9:
            best, slots = cost, s
    return (True, 0) if HALF_CTA * up(up(width, 64) * heads, sms) <= best + 1e-9 else (False, slots)


def seconds(kv, x, card, prefix, width=WIDTH, heads=HEADS):
    sms, clock = card["sms"], card["boost_mhz"] * 1e6
    if kv == "fp8":
        key, cta = x
        tiles = math.ceil(width / 128)
        target, waves = 1, math.ceil(heads * tiles / sms)
        for s in range(2, 9):
            n = math.ceil(heads * tiles * s / sms)
            if n * target < waves * s:
                target, waves = s, n
        active = min(math.ceil((prefix + width) / 512), target)
        keys, grid = math.ceil((prefix + width) / 64), []
        for z in range(active):
            first, end = z * keys // active, (z + 1) * keys // active
            for _ in range(heads):
                for t in range(tiles):
                    last = (prefix + min(t * 128 + 128, width) - 1) // 64
                    grid.append(cta + max(0, min(end, last + 1) - first) * 64 * key)
        moved = width * heads * (active * (256 * 4 + 8) + 256 * 2)
        share = MERGE_L2_SHARE if moved < card["l2_mib"] * 2**20 else MERGE_DRAM_SHARE
        return deal(grid, sms) / clock + moved / (card["gbps"] * card["bus_bits"] / 8 * 1e9 * share)
    if kv == "bf16":
        in_chunk, before = x
        grid = [prefix * before + min((b + 1) * 64, width) * in_chunk
                for _ in range(heads) for b in range(math.ceil(width / 64))]
        return deal(grid, sms) / clock
    in_chunk, before, cta = x
    half, slots = int8_layout(width, heads, sms)
    narrow = math.ceil(width / 64) if half else slots
    wide = 0 if half else math.ceil(max(width - narrow * 64, 0) / 128)

    def cost(last):
        return cta + prefix * before + min(last, width) * in_chunk

    grid = [cost(narrow * 64 + (s + 1) * 128) for s in reversed(range(wide)) for _ in range(heads)]
    grid += [HALF_CTA * cost((s + 1) * 64) for s in reversed(range(narrow)) for _ in range(heads)]
    return deal(grid, sms) / clock


def solve(m, v):
    """The solution of a small symmetric system."""
    n, m = len(v), [row[:] + [b] for row, b in zip(m, v)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [a - f * b for a, b in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def errors(kv, x, rows, cards):
    return [seconds(kv, x, cards[r["card"]], r["prefix"]) / (r["us"] * 1e-6) - 1 for r in rows]


def fit(kv, rows, cards):
    """Gauss-Newton on the relative errors, each step halved until it gains; no constant falls below zero."""
    x = [float(v) for v in START[kv]]
    e = errors(kv, x, rows, cards)
    while True:
        columns = []
        for i, v in enumerate(x):
            d = max(v * 1e-3, 1.0)
            moved = errors(kv, x[:i] + [v + d] + x[i + 1:], rows, cards)
            columns.append([(a - b) / d for a, b in zip(moved, e)])
        slope = [math.sumprod(p, e) for p in columns]
        free = [i for i, v in enumerate(x) if v > 0 or slope[i] < 0]
        move = solve([[math.sumprod(columns[i], columns[j]) for j in free] for i in free], [-slope[i] for i in free])
        step, before = 1.0, math.sumprod(e, e)
        while step > 1e-3:
            y = x[:]
            for i, m in zip(free, move):
                y[i] = max(x[i] + step * m, 0.0)
            after = errors(kv, y, rows, cards)
            if math.sumprod(after, after) < before * (1 - 1e-6):
                break
            step /= 2
        else:
            return x
        x, e = y, after


def collect(args):
    rows = json.loads(ROWS.read_text(encoding="utf-8"))["rows"] if ROWS.exists() else []
    for item in args:
        card, runs = item.split("=", 1)
        times = {}
        for run in runs.split(","):
            for r in csv.DictReader(open(run, encoding="utf-8")):
                times.setdefault((r["kv_dtype"], int(r["row_contexts"])), []).append(float(r["median_us"]))
        rows = [r for r in rows if r["card"] != card]
        rows += [{"card": card, "kv": kv, "prefix": p, "us": round(statistics.median(times[kv, p]), 1)}
                 for kv in KINDS for p in PREFIXES]
    lines = ",\n".join("  " + json.dumps(r) for r in rows)
    ROWS.write_text(f'{{\n "note": "{NOTE}",\n "rows": [\n{lines}\n ]\n}}\n', encoding="utf-8", newline="\n")


def main():
    if sys.argv[1:2] == ["--collect"]:
        return collect(sys.argv[2:])
    data = json.loads(ROWS.read_text(encoding="utf-8"))["rows"]
    facts = {g["name"]: g for g in json.loads(FACTS.read_text(encoding="utf-8"))["gpus"]}
    cards = {c: facts[c] for c in sorted({r["card"] for r in data})}
    held = {}
    for kv, names in KINDS.items():
        for gen in GENERATIONS.values():
            on = [c for c, g in cards.items() if GENERATIONS[g["cc"]] == gen]
            if not on:
                continue
            rows = [r for r in data if r["kv"] == kv and r["card"] in on]
            of = {c: [r for r in rows if r["card"] == c] for c in on}
            if "--holdout" in sys.argv[1:]:
                for c in on:
                    x = fit(kv, [r for r in rows if r["card"] != c], cards)
                    e = errors(kv, x, of[c], cards)
                    held.setdefault(kv, []).extend(e)
                    print(f"{kv:5} {c} by the others of {gen}: {100 * min(e):+.1f} .. {100 * max(e):+.1f} %")
                continue
            x = fit(kv, rows, cards)
            print(f"{kv:5} {gen:6} " + ", ".join(f"{n} {v:.0f}" for n, v in zip(names, x)) + "; " + ", ".join(
                f"{c} {100 * min(e):+.1f} .. {100 * max(e):+.1f} %" for c in on for e in [errors(kv, x, of[c], cards)]))
    if held:
        print("holdout: rms " + ", ".join(f"{kv} {100 * math.hypot(*e) / len(e) ** 0.5:.1f} %" for kv, e in held.items()))


if __name__ == "__main__":
    main()
