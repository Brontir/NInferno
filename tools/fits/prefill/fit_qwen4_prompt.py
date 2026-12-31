#!/usr/bin/env python3
"""What a row of Qwen4's sparse attention costs a prompt past the keys it selects whole, from the time of one layer's
calls (tools/fits/data/prefill/qwen4_prompt_attention.json):

    kQwen4PromptCost                                           product/choice/choice_constants.h

    python tools/fits/prefill/fit_qwen4_prompt.py [--holdout]
    python tools/fits/prefill/fit_qwen4_prompt.py --collect CARD=OUT[,OUT...] ...

A query row of a call goes through the keys of its kernel (ops/qwen4_qsa/prompt_paths.h): all that it sees behind the
key mask, its own 2052 in the row kernel, those of eight rows or of two in the union-sparse and the pair kernel. A key
costs it so many times the prompt kernel's own key (kAttentionPromptCost: a format's CTA on a generation over its rows
and 2048 keys), and behind the mask its 2052 chosen ones cost it more once again: `seen` and `chosen` of the table, the
same on every board and generation. The union-sparse kernel multiplies in BF16 whatever the cache holds, so its keys and
the pairs' count in BF16's. The least squares are of a call's relative error. The calls over BF16 and FP8 are those
whose rows choose far apart, where the union of n rows' choices is known: N (1 - (1 - 2052 / N)^n) keys. INT8's are
those whose rows choose alike, as a text's do: far apart, their keys leave the L2 of a small board, and a row of the
RTX 3060 takes 1.7 times as long behind 32K keys as behind 4K, alike the same.
--holdout predicts each board by the figures of the others.
The last lines are what the figures are for, two formats against each other: the calls and the whole prompts that the
estimate gives the slower one, and the most that costs.

--collect puts a card's rows in the file, the least median over its runs of
    ninferno_qwen4_qsa_test --bench-prefill "TOKENS WIDTH" KV SPREAD      (1.0, and 0.1 for int8)
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ROWS = ROOT / "tools/fits/data/prefill/qwen4_prompt_attention.json"
FACTS = ROOT / "src/core/data/gpu_facts.json"
CONSTANTS = ROOT / "src/product/choice/choice_constants.h"
FIELDS = ("card", "kv", "width", "keys", "us")
NOTE = ("us: the least median time of one layer's sparse attention in a prompt's call of `width` tokens that ends at "
        "`keys`, 16 query heads, the rows' choices far apart, int8's alike (ninferno_qwen4_qsa_test --bench-prefill); "
        "fit_qwen4_prompt.py")
GENERATIONS = {86: "ga10x", 89: "ada", 120: "gb20x"}
STORAGES = {"bf16": ("BFloat16", 128), "int8": ("Int8Group64", 128), "fp8": ("Fp8E4M3Row256", 128)}
HEADS, OWN = 16, 2052


def union(keys, rows):
    return keys * (1 - (1 - OWN / keys) ** rows)


def path(kv, width, keys):
    """The kernel of a call and the keys a row of it goes through: prompt_paths.h."""
    seen = keys - width / 2
    if kv == "int8":
        return "int8 rows", 0, OWN
    if kv == "fp8":
        grouped = -(-width // 8) * 8
        masked = 1.5 * grouped * union(keys, 8) >= max(width, 64) * seen
        return ("fp8 mask", seen, OWN) if masked else ("union of eight", 0, union(keys, 8))
    return ("bf16 pairs", 0, union(keys, 2)) if width >= 512 and seen >= 24 * OWN else ("bf16 mask", seen, OWN)


def clocks():
    """A prompt kernel's SM-clocks a query row and key, by generation and format."""
    text = CONSTANTS.read_text(encoding="utf-8")
    found = {}
    for kv, (name, rows) in STORAGES.items():
        for gen, cta in re.findall(r'\{"(\w+)", KvCacheStorage::' + name + r", (\d+), \d\}", text):
            found[gen, kv] = int(cta) / rows / 2048
    return found


def fit(calls):
    """The two figures of every kernel, `seen` 0 for one that goes through the chosen keys alone."""
    figures = {}
    for kernel in sorted({c["kernel"] for c in calls}):
        own = [(c["seen"] / c["took"], c["chosen"] / c["took"]) for c in calls if c["kernel"] == kernel]
        aa, ab, bb = (math.fsum(x) for x in zip(*((a * a, a * b, b * b) for a, b in own)))
        ra, rb = (math.fsum(x) for x in zip(*own))
        if aa == 0:
            figures[kernel] = (0.0, rb / bb)
        else:
            figures[kernel] = ((ra * bb - rb * ab) / (aa * bb - ab * ab), (aa * rb - ab * ra) / (aa * bb - ab * ab))
    return figures


def error(c, figures):
    seen, chosen = figures[c["kernel"]]
    return (seen * c["seen"] + chosen * c["chosen"]) / c["took"] - 1


def misranked(calls, figures_of):
    """Of the pairs of formats timed on one call, and on the first tokens of one prompt in chunks of one width: how
    many there are, how many the estimate ranks the wrong way round, and the dearest of those."""
    cells, prompts = {}, {}
    for c in sorted(calls, key=lambda c: c["keys"]):
        priced = c["us"] * (1 + error(c, figures_of[c["card"]]))
        cells.setdefault((c["card"], c["width"], c["keys"]), {})[c["kv"]] = (c["us"], priced)
        told = prompts.setdefault((c["card"], c["width"], c["kv"]), {})
        before = told.get(c["keys"] - c["width"], (0.0, 0.0) if c["keys"] - c["width"] < OWN + c["width"] else None)
        if before:
            told[c["keys"]] = (before[0] + c["us"], before[1] + priced)
    whole = {}
    for (card, width, kv), told in prompts.items():
        for keys, times in told.items():
            whole.setdefault((card, width, keys), {})[kv] = times
    for name, table in (("calls", cells), ("prompts", whole)):
        pairs, wrong = 0, []
        for cell, by in table.items():
            for a in by:
                for b in by:
                    if a < b:
                        pairs += 1
                        (ta, pa), (tb, pb) = by[a], by[b]
                        if (ta < tb) != (pa < pb):
                            wrong.append((max(ta, tb) / min(ta, tb) - 1, cell, a, b, ta, tb))
        print(f"{name}: {len(wrong)} of {pairs} pairs the wrong way round")
        for over, cell, a, b, ta, tb in sorted(wrong, reverse=True)[:3]:
            print(f"    {100 * over:.0f} % slower at most: {cell[0]}, {cell[1]} tokens a call to {cell[2]}: "
                  f"{a} {ta:.0f} us, {b} {tb:.0f} us")


def collect(args):
    data = json.loads(ROWS.read_text(encoding="utf-8")) if ROWS.exists() else {"rows": []}
    rows = data["rows"]
    for item in args:
        card, runs = item.split("=", 1)
        times = {}
        for run in runs.split(","):
            calls = []
            for line in Path(run).read_text(encoding="utf-8").splitlines():
                if m := re.match(r"bench (\w+) ctx +(\d+) T +(\d+) H 16: .* masked +([\d.]+) us", line):
                    calls.append((m[1], int(m[3]), int(m[2]), float(m[4])))
                elif m := re.match(r"prefill .* spread ([\d.]+):", line):
                    for kv, width, keys, us in calls:
                        if float(m[1]) != (0.1 if kv == "int8" else 1.0):
                            continue
                        # A prompt's chunks, behind the rows that select every key.
                        if width >= 512 and keys - width >= OWN - 1:
                            times.setdefault((kv, width, keys), []).append(us)
                    calls = []
        rows = [r for r in rows if r[0] != card]
        rows += [[card, *key, round(min(us), 1)] for key, us in sorted(times.items())]
    lines = ",\n".join("  " + json.dumps(r) for r in rows)
    ROWS.write_text(f'{{\n "note": "{NOTE}",\n "fields": {json.dumps(FIELDS)},\n "rows": [\n{lines}\n ]\n}}\n',
                    encoding="utf-8", newline="\n")


def main():
    if sys.argv[1:2] == ["--collect"]:
        return collect(sys.argv[2:])
    facts = {g["name"]: g for g in json.loads(FACTS.read_text(encoding="utf-8"))["gpus"]}
    key = clocks()
    calls = []
    for row in json.loads(ROWS.read_text(encoding="utf-8"))["rows"]:
        r = dict(zip(FIELDS, row))
        card = facts[r["card"]]
        kernel, seen, chosen = path(r["kv"], r["width"], r["keys"])
        in_kv = "bf16" if kernel == "union of eight" else r["kv"]
        took = r["us"] * card["boost_mhz"] * card["sms"] / r["width"] / HEADS / key[GENERATIONS[card["cc"]], in_kv]
        calls.append({**r, "kernel": kernel, "seen": seen, "chosen": chosen, "took": took})
    holdout = "--holdout" in sys.argv[1:]
    if not holdout:
        for kernel, (seen, chosen) in fit(calls).items():
            print(f"{kernel}: seen {seen:.2f}, chosen {chosen:.2f}")
    worst, by_card = {}, {}
    for card in sorted({c["card"] for c in calls}):
        figures = by_card[card] = fit([c for c in calls if c["card"] != card] if holdout else calls)
        line = []
        for kernel in figures:
            e = [100 * error(c, figures) for c in calls if c["card"] == card and c["kernel"] == kernel]
            if e:
                line.append(f"{kernel} {min(e):+.0f} .. {max(e):+.0f} %")
                worst[kernel] = max(worst.get(kernel, 0), *map(abs, e))
        print(card + (" by the others" if holdout else "") + ": " + "; ".join(line))
    misranked(calls, by_card)
    # The last line: tests/test_fitted_holdouts.cpp holds the record's score to it.
    print(("holdout: " if holdout else "") + "at most " + ", ".join(f"{k} {w:.0f} %" for k, w in worst.items()))


if __name__ == "__main__":
    main()
