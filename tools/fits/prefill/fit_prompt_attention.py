#!/usr/bin/env python3
"""The prompt kernel's schedule and its price from the time of one layer's calls under forced schedules
(tools/fits/data/prefill/prompt_attention.json):

    kCausalPromptLaunchPercent, kCausalPromptParallelPercent   ops/softmax_attention/dense/causal_cache/prompt/schedule.h
    kAttentionPromptCost (a CTA's SM-clocks)                   product/choice/choice_constants.h

    python tools/fits/prefill/fit_prompt_attention.py [--holdout]
    python tools/fits/prefill/fit_prompt_attention.py --collect CARD=CSV[,CSV...] ...

A call of a prompt gives its first tokens to sweeps, CTAs that go through every key block of their rows, some of half
the height, and the others to parallel launches, whose CTAs take a block each. `cost` is causal_prompt_schedule's cost
of one such split, in the time of a sweep's CTA over 2048 keys: the waves of the sweeps, longest first, and the load of
the parallel launches, each no shorter than one of its CTAs. A call takes the cheapest. The two figures, the same for
every codec and board, are what a launch and a CTA of a parallel launch cost beside their keys, in whole percents:
those whose cheapest schedules take the least over the fastest ones measured, by the mean square, a prompt's full
chunks of 1024 tokens counting as much as the other calls; of the pairs within a twentieth of the least, which no
schedule tells apart, the one whose price errs least. The clocks of that CTA, a codec's on a generation, are the
least squares of the relative error of a call's time. Three kinds of calls are not in them: a prompt's first, whose
rows differ most in their keys, those of a token, which wait for the DRAM (not in the cost), and sweeps of fewer rows
than a CTA has, which are never the fastest.
--holdout predicts each board by the figures and the clocks of the others.

--collect puts a card's rows of the runs' codecs in the file, the least median over its runs of
    NINFERNO_LAB_SWEPT=TOKENS NINFERNO_LAB_HALF=SLOTS ninferno_causal_softmax_attention_bench --entry append
        --routes prefill --geometry d256-h24-kv4 --kv-dtype bf16 --tokens W,... --context L,... --execution eager
        --cache cold
whose first column `arm` is s.hN (all tokens swept, N slots of half the height a head), p (none) or mM.hN (M of them);
the switches are a lab build's. The blocks a launch follow from the workspace of the run.
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ROWS = ROOT / "tools/fits/data/prefill/prompt_attention.json"
FACTS = ROOT / "src/core/data/gpu_facts.json"
NOTE = ("us: the least median time of one layer's prompt attention over `width` tokens after `prefix`, the first "
        "`swept` of them in sweeps with `slots` CTAs of half the height a head, the others over `at_once` key blocks a "
        "launch "
        "(ninferno_causal_softmax_attention_bench, cold L2); fit_prompt_attention.py")
FIELDS = ("card", "kv", "heads", "kv_heads", "width", "prefix", "swept", "slots", "at_once", "us")
GENERATIONS = {86: "ga10x", 89: "ada", 120: "gb20x"}
# A sweep's query rows a CTA, the parallel CTAs an SM holds, a sweep's CTA of half the rows against a full one, a
# parallel CTA's rows and its time, alone, against a sweep's, and both where SMs are to spare: schedule.h.
CTAS = {"bf16": (128, 1, 0.65, 128, 1.0, 64, 0.45), "fp8": (128, 2, 0.65, 64, 0.65, 0, 0),
        "int8": (128, 2, 0.65, 64, 0.65, 0, 0), "nvfp4": (128, 1, 0.65, 128, 1.0, 64, 0.45),
        "k8v4": (128, 2, 0.65, 64, 0.65, 0, 0)}


def up(a, b):
    return -(-a // b)


def blocks_of(keys, kv_heads):
    """CausalPromptCuts::count: eight blocks of 1024 keys, then of 2048."""
    phase, n = 4 * (min(kv_heads, 4) - 1), 1
    while (n + max(n - 8, 0)) * 16 - (phase if n > 1 else 0) < up(max(keys, 1), 64):
        n += 1
    return n


def blocks_at_once(heads, rest, blocks, room):
    """causal_prompt_blocks_at_once: 520 bytes hold a token's partials of a block."""
    block = heads * rest * 520
    if blocks == 1 or block * blocks <= room:
        return blocks
    held = room // block - 1
    return up(blocks, up(blocks, held)) if held > 0 else 0


def makespan(full, half, part, sms):
    """causal_prompt_makespan, in the time of a full CTA: `half` of them take `part` of it."""
    partial = full % sms
    early, late = full // sms, full // sms + 1
    end = late if partial else early
    while half > 0:
        if partial == 0 or early <= late:
            early += part
            half -= sms - partial
            end = max(end, early)
        else:
            late += part
            half -= partial
            end = max(end, late)
    return end


def call(r, sms):
    """Of a call under its schedule: the sweeps' time, the launches, the load of the parallel ones and their CTAs, both
    of an SM, and the least that those launches take."""
    rows, paired, part, parallel_rows, alone, few_rows, few_alone = CTAS[r["kv"]]
    heads, kv_heads, width, before, swept = r["heads"], r["kv_heads"], r["width"], r["prefix"], r["swept"]
    keys, rest = before + width, width - swept
    blocks = blocks_of(keys, kv_heads)
    time, launches, load, ctas, least = 0.0, 0, 0.0, 0.0, 0.0
    if swept:
        full, half = up(max(swept - r["slots"] * rows // 2, 0), rows) * heads, r["slots"] * heads
        waves = makespan(full, half, part, sms)
        own = waves - max(waves - 1, 0) * waves / (2 * full + half) * sms  # longest first: a wave begins further back
        time, launches = (waves * before + own * swept) / 2048, 1
    if rest:
        parallel, block, own = up(blocks, r["at_once"]), kv_heads * up(heads // kv_heads * rest, parallel_rows) / sms, 1 / paired
        few = kv_heads * up(heads // kv_heads * rest, few_rows) / sms if few_rows else 0
        if few_rows and few * r["at_once"] <= (2 if r["at_once"] == 1 else 1):  # causal_prompt_few
            block, own, alone = few, few_alone, few_alone
        load, ctas = block * own * (before + swept + rest / 2) / 2048, block * blocks
        least = parallel * alone * min(keys / 2048, 1.0 if blocks > 9 else 0.5)
        launches += parallel
    return time, launches, load, ctas, least


def cost(c, by):
    """causal_prompt_schedule's, in the time of a sweep's CTA over 2048 keys; `by`: a launch, a parallel CTA."""
    time, launches, load, ctas, least = c["parts"]
    return time + by[0] / 100 * launches + max(load + by[1] / 100 * ctas, least)


def clocks(calls, by):
    """That CTA's SM-clocks by codec and generation, the least squares of the calls' relative errors."""
    ratios = {}
    for c in calls:
        if c["fitted"]:
            ratios.setdefault((c["kv"], c["gen"]), []).append(cost(c, by) / c["clock"] / c["s"])
    return {k: sum(r) / math.sumprod(r, r) for k, r in ratios.items()}


def errors(calls, by, cta):
    return [cost(c, by) * cta[c["kv"], c["gen"]] / c["clock"] / c["s"] - 1 for c in calls if c["fitted"]]


def choices(calls):
    """The calls that were timed under several schedules: those the rule may take, and the time of the fastest. A call
    of one block has all its rows side by side."""
    groups = {}
    for c in calls:
        groups.setdefault((c["kv"], c["card"], c["heads"], c["kv_heads"], c["width"], c["prefix"]), []).append(c)
    found = []
    for g in groups.values():
        one = blocks_of(g[0]["prefix"] + g[0]["width"], g[0]["kv_heads"]) == 1
        may = [c for c in g if c["swept"] == 0 or not one]
        if len(g) > 1 and may:
            found.append((may, min(c["s"] for c in g)))
    return found


def regrets(found, by):
    """What the cheapest schedule of each call takes over its fastest."""
    return [min(may, key=lambda c: cost(c, by))["s"] / fastest - 1 for may, fastest in found]


def fit(calls):
    kinds = [choices(c for c in calls if (c["width"] == 1024) == chunks) for chunks in (True, False)]

    def score(by):
        return sum(math.sumprod(over, over) / len(over) for over in (regrets(found, by) for found in kinds))

    scores = {by: score(by) for by in ((launch, parallel) for launch in range(41) for parallel in range(13))}
    near = [by for by, s in scores.items() if s <= 1.05 * min(scores.values())]
    return min(near, key=lambda by: math.hypot(*errors(calls, by, clocks(calls, by))))


def collect(args):
    data = json.loads(ROWS.read_text(encoding="utf-8")) if ROWS.exists() else {"rows": []}
    rows = [dict(zip(FIELDS, r)) for r in data["rows"]]
    for item in args:
        card, runs = item.split("=", 1)
        times = {}
        for run in runs.split(","):
            for r in csv.DictReader(open(run, encoding="utf-8")):
                _, heads, kv_heads = r["geometry"].split("-")
                width, (arm, _, slots) = int(r["W"]), r["arm"].partition(".h")
                swept = width if arm == "s" else 0 if arm == "p" else min(int(arm[1:]), width)
                # As the lab's switch: one more where the count of half CTAs is odd, never more than there are.
                halves = up(swept, CTAS[r["kv_dtype"]][0] // 2)
                slots = min(int(slots or 0) + (int(slots or 0) + halves) % 2, halves)
                prefix, q_heads, kv_heads = int(r["row_contexts"]), int(heads[1:]), int(kv_heads[2:])
                blocks, room = blocks_of(prefix + width, kv_heads), int(r["workspace_bytes"])
                at_once = blocks_at_once(q_heads, width - swept, blocks, room) if swept < width else 0
                if swept < width and at_once == 0:
                    continue  # no room: the kernel ran another schedule
                key = (r["kv_dtype"], q_heads, kv_heads, width, prefix, swept, slots, at_once)
                times.setdefault(key, []).append(float(r["median_us"]))
        rows = [r for r in rows if r["card"] != card or r["kv"] not in {key[0] for key in times}]
        rows += [dict(zip(FIELDS, (card, *key, round(min(us), 1)))) for key, us in sorted(times.items())]
    lines = ",\n".join("  " + json.dumps([r[f] for f in FIELDS]) for r in rows)
    ROWS.write_text(f'{{\n "note": "{NOTE}",\n "fields": {json.dumps(FIELDS)},\n "rows": [\n{lines}\n ]\n}}\n',
                    encoding="utf-8", newline="\n")


def main():
    if sys.argv[1:2] == ["--collect"]:
        return collect(sys.argv[2:])
    facts = {g["name"]: g for g in json.loads(FACTS.read_text(encoding="utf-8"))["gpus"]}
    calls = []
    for row in json.loads(ROWS.read_text(encoding="utf-8"))["rows"]:
        r = dict(zip(FIELDS, row))
        card = facts[r["card"]]
        fitted = r["width"] >= 17 and r["prefix"] > 0 and (r["swept"] == 0 or r["swept"] >= CTAS[r["kv"]][0])
        calls.append({**r, "parts": call(r, card["sms"]), "s": r["us"] * 1e-6, "clock": card["boost_mhz"] * 1e6,
                      "gen": GENERATIONS[card["cc"]], "fitted": fitted})
    cards = sorted({c["card"] for c in calls})
    holdout = "--holdout" in sys.argv[1:]
    figures = fit(calls)
    if not holdout:
        print("a launch {}, a parallel CTA {}".format(*figures))
    seen = {kv: ([], []) for kv in CTAS}
    for card in cards:
        others = [c for c in calls if c["card"] != card] if holdout else calls
        by = fit(others) if holdout else figures
        line = []
        for kv in CTAS:
            own = [c for c in calls if c["card"] == card and c["kv"] == kv]
            if not own:
                continue
            e = errors(own, by, clocks([c for c in others if c["kv"] == kv], by))
            over = regrets(choices(own), by)
            seen[kv][0].extend(e)
            seen[kv][1].extend(over)
            line.append(f"{kv} {100 * min(e):+.0f} .. {100 * max(e):+.0f} %, {100 * sum(over) / len(over):.1f}, "
                        f"{100 * max(over):.0f} at most")
        print(card + (" by the others ({}, {})".format(*by) if holdout else "") + ": " + "; ".join(line))
    if not holdout:
        for (kv, gen), v in sorted(clocks(calls, figures).items()):
            print(f"{kv} {gen} {v:.0f}")
    print(("holdout: " if holdout else "") + "rms " + ", ".join(
        f"{kv} {100 * math.hypot(*e) / len(e) ** 0.5:.1f} % and {100 * sum(o) / len(o):.1f}"
        for kv, (e, o) in seen.items()))


if __name__ == "__main__":
    main()
