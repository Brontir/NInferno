#!/usr/bin/env python3
"""The costs of Gemma 4's prompt kernel (src/product/choice/choice_constants.h: kGemmaPromptCost) from
tools/fits/data/prefill/gemma_prompt.json: the time of one layer's attention call over FP8 rows, by card,
layer geometry, tokens of the call and tokens before it.

    python tools/fits/prefill/fit_gemma_prompt.py [--holdout]

A CTA takes 64 packed rows of a KV head over the union of their keys, in tiles of 32. An SM of full work gives
`start` SM-clocks at the board's reference clock and `key` a key to each of them, the grid dealt as the launch
issues it, and the call takes 5 us besides. A CTA of heads of 256 fills half of an SM and takes `lone` times that where nothing runs beside it:
no call is shorter than its longest one so (choice.cpp gemma_attention_tiled_seconds, which repeats this:
ninferno_choice_test holds the constants to the same rows). A generation's cards are fitted together, least
squares of the relative error. --holdout predicts each card by the fit of its generation's others.

The rows: ninferno_gemma4_attention_bench --kv fp8 --mode prefill, the median of a call.
"""
import heapq
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ROWS, KEYS = 64, 32
LAUNCH_US = 5  # kGemmaPromptLaunchSeconds


def deal(ctas, sms):
    """The time of a grid whose CTAs go, in order, to the SM that frees first."""
    free = [0.0] * min(sms, len(ctas))
    for c in ctas:
        heapq.heapreplace(free, free[0] + c)
    return max(free)


def keys_of(geometry, tokens, prefix):
    """The keys of each CTA, in launch order: the last rows of a KV head first."""
    step, window = ROWS // geometry["group"], geometry["window"]
    out = []
    for block in reversed(range(math.ceil(tokens / step))):
        last = prefix + min((block + 1) * step, tokens)
        first = max(0, prefix + block * step - window + 1) if window else 0
        out.append((math.ceil(last / KEYS) - first // KEYS) * KEYS)
    return out * geometry["kv_heads"]


def fit(rows, cards, head):
    """(start, key, lone), least squares of the relative error by a shrinking pattern search."""
    def error(x):
        return sum((seconds(r, cards, x) / r["us"] - 1) ** 2 for r in rows)

    x, step = [15000.0, 100.0, 1.5 if head == 256 else 1.0], 0.5
    best = error(x)
    while step > 1e-3:
        moves = [[v * (1 + s) ** d if i == j else v for i, v in enumerate(x)]
                 for j in range(3 if head == 256 else 2) for s, d in ((step, 1), (step, -1))]
        found, at = min((error(m), m) for m in moves)
        if found < best:
            best, x = found, at
        else:
            step /= 2
    return x


def seconds(row, cards, x):
    card = cards[row["card"]]
    ctas = [x[0] + x[1] * k for k in row["keys"]]
    return LAUNCH_US + max(deal(ctas, card["sms"]), x[2] * max(ctas)) / card["boost_mhz"]


def main():
    data = json.loads((ROOT / "tools/fits/data/prefill/gemma_prompt.json").read_text(encoding="utf-8"))
    cards = {g["id"]: g for g in json.loads(
        (ROOT / "src/core/data/gpu_facts.json").read_text(encoding="utf-8"))["gpus"]}
    rows = [{"card": card, "layer": layer, "tokens": tokens, "prefix": prefix, "us": us,
             "keys": keys_of(data["layers"][layer], tokens, prefix)}
            for card, calls in data["us"].items() for (layer, tokens, prefix), us in zip(data["calls"], calls)]
    left_out = []
    for generation, names in data["generations"].items():
        for head in (256, 512):
            mine = [r for r in rows if r["card"] in names and data["layers"][r["layer"]]["head_dim"] == head]
            sets = [(n, [r for r in mine if r["card"] != n], [r for r in mine if r["card"] == n])
                    for n in names] if "--holdout" in sys.argv else [("all", mine, mine)]
            for name, train, test in sets:
                x = fit(train, cards, head)
                errors = sorted(((seconds(r, cards, x) / r["us"] - 1) * 100, r["card"], r["layer"], r["tokens"],
                                 r["prefix"]) for r in test)
                left_out += [e[0] for e in errors]
                rms = math.sqrt(sum(e[0] ** 2 for e in errors) / len(errors))
                print(f"{generation} heads of {head}, {name}: start {x[0]:.0f}, key {x[1]:.1f} clocks, lone {x[2]:.2f}; "
                      f"rms {rms:.1f} %, {errors[0][0]:+.1f} % {errors[0][1:]} .. {errors[-1][0]:+.1f} % "
                      f"{errors[-1][1:]}")
    if "--holdout" in sys.argv:
        rms = math.sqrt(sum(e * e for e in left_out) / len(left_out))
        print(f"holdout: {rms:.1f} % rms, {min(left_out):+.0f} .. {max(left_out):+.0f} %")


if __name__ == "__main__":
    main()
