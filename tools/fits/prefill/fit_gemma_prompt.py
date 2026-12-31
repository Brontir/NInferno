#!/usr/bin/env python3
"""The costs of Gemma 4's prompt kernels (src/product/choice/choice_constants.h: kGemmaPromptCost) from
tools/fits/data/prefill/gemma_prompt.json: the time of one layer's attention call over one-byte rows (int8 codes on
RTX 20 and 30, E4M3 from sm_89 on), by card, layer geometry, tokens of the call and tokens before it.

    python tools/fits/prefill/fit_gemma_prompt.py [--holdout]

An SM of full work gives `start` SM-clocks at the board's reference clock and `key` a key to each of its CTAs,
dealt as the launch deals them (src/ops/softmax_attention/gemma4/prompt_cut.h), and the call takes 5 us besides. A
CTA of heads of 256 fills half of an SM and takes `lone` times that where nothing runs beside it: no call is
shorter than its longest one so. In a full layer a sweep takes `turn` more for every key block after its first. A
CTA of 16 rows has an SM to itself (Turing's of heads of 256 half of one, as the wide) and takes `narrow` times the
clocks of one of 64. And no call is shorter than the
reads of its keys and values, once each at nine tenths of the DRAM's rate.
choice.cpp gemma_prompt_call_seconds repeats this, and ninferno_choice_test holds the constants to the same rows.
A generation's cards are fitted together, least squares of the relative error. --holdout predicts each card by
the fit of its generation's others.

The rows: ninferno_gemma4_attention_bench --kv fp8 --mode prefill, the median of a call.
"""
import heapq
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KEYS, BLOCK, WIDE, NARROW = 32, 2048, 64, 16
LAUNCH_US = 5  # kGemmaPromptLaunchSeconds
DRAM_SHARE = 0.9  # kGemmaPromptDramShare
NAMES = {256: ("start", "key", "lone", "narrow"), 512: ("start", "key", "turn", "narrow")}
FROM = {256: [15000.0, 100.0, 1.5, 0.4], 512: [15000.0, 130.0, 10000.0, 0.4]}
FROM_TURING = {256: [20000.0, 80.0, 1.5, 0.6], 512: [20000.0, 160.0, 10000.0, 0.7]}  # from FROM the search ends at no start


def deal(ctas, sms):
    """The time of a grid whose CTAs go, in order, to the SM that frees first."""
    free = [0.0] * min(sms, len(ctas))
    for c in ctas:
        heapq.heapreplace(free, free[0] + c)
    return max(free)


def items_of(geometry, tokens, rows):
    return math.ceil(tokens * geometry["group"] / rows) * geometry["kv_heads"]


def schedule(geometry, tokens, keys, sms, int8):
    """prompt_cut.h gemma4_prompt_schedule: the rows of an item, how many are swept, whether the call is cut."""
    blocks = math.ceil(keys / BLOCK) if geometry["head_dim"] == 512 else 1
    wide, narrow = items_of(geometry, tokens, WIDE), items_of(geometry, tokens, NARROW)
    whole = (keys + BLOCK // 2) // BLOCK if blocks > 1 else 1
    beside = 1 if geometry["head_dim"] == 512 else 2
    fifths = 3 if int8 and geometry["head_dim"] == 512 else 2
    if fifths * math.ceil(narrow * whole / sms) < 5 * math.ceil(wide * whole / (beside * sms)):
        return NARROW, 0, blocks > 1
    if blocks == 1:
        return WIDE, 0, False
    tail = wide % sms
    parts = tail * blocks
    side = (keys / BLOCK + 0.05 * blocks) * tail / sms + 0.4 * math.ceil(parts / min(parts, 3 * sms)) if parts else 0
    return WIDE, wide if side >= keys / BLOCK else wide - tail, blocks > 1


def keys_of(geometry, tokens, prefix, rows):
    """The keys of each item, in launch order: the last rows of a KV head first."""
    step, window = rows // geometry["group"], geometry["window"]
    out = []
    for block in reversed(range(items_of(geometry, tokens, rows) // geometry["kv_heads"])):
        last = prefix + min((block + 1) * step, tokens)
        first = max(0, prefix + block * step - window + 1) if window else 0
        out.append((math.ceil(last / KEYS) - first // KEYS) * KEYS)
    return out * geometry["kv_heads"]


def launches(geometry, tokens, prefix, sms, int8):
    """Whether the items have 16 rows, and each launch's CTAs: the keys of one and its turns, None for a CTA that
    finds no key in its block."""
    rows, sweeps, cut = schedule(geometry, tokens, prefix + tokens, sms, int8)
    keys = keys_of(geometry, tokens, prefix, rows)
    if not cut:
        return rows == NARROW, [[(k, 0) for k in keys]]
    swept = [(k, math.ceil(k / BLOCK) - 1) for k in keys[:sweeps]]
    parts = [(min(k - b * BLOCK, BLOCK), 0) if k > b * BLOCK else None
             for b in range(math.ceil((prefix + tokens) / BLOCK)) for k in keys[sweeps:]]
    wave = 3 * sms
    return rows == NARROW, [swept + parts[:wave]] + [parts[at:at + wave] for at in range(wave, len(parts), wave)]


def clocks(row, sms, x):
    share = x[3] if row["narrow"] else 1.0
    if row["head"] == 256:
        ctas = [share * (x[0] + x[1] * k) for k, _ in row["launches"][0]]
        return max(deal(ctas, sms), (1.0 if row["narrow"] and not row["pairs"] else x[2]) * max(ctas))
    return sum(deal([share * (x[0] + x[1] * c[0]) + x[2] * c[1] if c else 0.0 for c in launch], sms)
               for launch in row["launches"])


def read_us(geometry, tokens, prefix, card):
    """The reads of the keys and values that some row of the call sees, a byte a value."""
    keys, window = prefix + tokens, geometry["window"]
    if window:
        keys = min(keys, window + tokens - 1)
    bytes_a_us = card["bus_bits"] / 8 * card["gbps"] * 1e3
    return 2 * geometry["head_dim"] * geometry["kv_heads"] * keys / (DRAM_SHARE * bytes_a_us)


def seconds(row, cards, x):
    card = cards[row["card"]]
    return LAUNCH_US + max(clocks(row, card["sms"], x) / card["boost_mhz"], row["read_us"])


def fit(rows, cards, head, x):
    """The figures of NAMES, least squares of the relative error by a shrinking pattern search."""
    def error(x):
        return sum((seconds(r, cards, x) / r["us"] - 1) ** 2 for r in rows)

    step = 0.5
    best = error(x)
    while step > 1e-3:
        moves = [[v * (1 + s) ** d if i == j else v for i, v in enumerate(x)]
                 for j in range(len(x)) for s, d in ((step, 1), (step, -1))]
        found, at = min((error(m), m) for m in moves)
        if found < best:
            best, x = found, at
        else:
            step /= 2
    return x


def main():
    data = json.loads((ROOT / "tools/fits/data/prefill/gemma_prompt.json").read_text(encoding="utf-8"))
    cards = {g["id"]: g for g in json.loads(
        (ROOT / "src/core/data/gpu_facts.json").read_text(encoding="utf-8"))["gpus"]}
    rows = []
    for card, calls in data["us"].items():
        for (layer, tokens, prefix), us in zip(data["calls"], calls):
            geometry = data["layers"][layer]
            narrow, ctas = launches(geometry, tokens, prefix, cards[card]["sms"], cards[card]["cc"] < 89)
            rows.append({"card": card, "layer": layer, "tokens": tokens, "prefix": prefix, "us": us,
                         "head": geometry["head_dim"], "narrow": narrow, "launches": ctas, "pairs": cards[card]["cc"] < 80,
                         "read_us": read_us(geometry, tokens, prefix, cards[card])})
    left_out = []
    for generation, names in data["generations"].items():
        if "--holdout" in sys.argv and len(names) < 2:
            continue  # Turing's one card has no other to be predicted by
        for head in (256, 512):
            mine = [r for r in rows if r["card"] in names and r["head"] == head]
            sets = [(n, [r for r in mine if r["card"] != n], [r for r in mine if r["card"] == n])
                    for n in names] if "--holdout" in sys.argv else [("all", mine, mine)]
            for name, train, test in sets:
                x = fit(train, cards, head, (FROM_TURING if generation == "turing" else FROM)[head])
                errors = sorted(((seconds(r, cards, x) / r["us"] - 1) * 100, r["card"], r["layer"], r["tokens"],
                                 r["prefix"]) for r in test)
                left_out += [e[0] for e in errors]
                rms = math.sqrt(sum(e[0] ** 2 for e in errors) / len(errors))
                print(f"{generation} heads of {head}, {name}: "
                      + ", ".join(f"{n} {v:.4g}" if v < 1000 else f"{n} {v:.0f}" for n, v in zip(NAMES[head], x))
                      + f"; rms {rms:.1f} %, {errors[0][0]:+.1f} % {errors[0][1:]} .. {errors[-1][0]:+.1f} % "
                      f"{errors[-1][1:]}")
    if "--holdout" in sys.argv:
        rms = math.sqrt(sum(e * e for e in left_out) / len(left_out))
        print(f"holdout: {rms:.1f} % rms, {min(left_out):+.0f} .. {max(left_out):+.0f} %")


if __name__ == "__main__":
    main()
