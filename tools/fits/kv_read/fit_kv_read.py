#!/usr/bin/env python3
"""How fast one token's attention reads each KV codec (src/product/choice/choice_constants.h: kKvReadFactor
and kKvSmRate's rows of Qwen3.5's geometry), from tools/fits/data/kv_read/rows.json: per card, codec and
context, the median time of one layer's call of one token (16 heads over 4, 256 wide).

    python tools/fits/kv_read/fit_kv_read.py
    python tools/fits/kv_read/fit_kv_read.py --collect CARD=CSV[,CSV...] ...

The time a further token of context adds is the read alone. A codec that reads near the DRAM's rate on every
card of a generation takes a factor against int8 (kKvReadFactor); another is bound by the SMs and takes the
bytes a SM reads a clock (kKvSmRate, at the board's reference clock), and a factor for the geometries
without such a row. A row is its cards' mean.

--collect puts a card's rows in the file, the median over its runs of ninferno_causal_softmax_attention_bench:
    ninferno_causal_softmax_attention_bench --entry append --geometry d256-h16-kv4 --kv-dtype all
        --tokens 1 --context 8192,24576,40960,65536 --execution graph --cache cold --csv-out CARD.csv
"""
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ROWS = ROOT / "tools/fits/data/kv_read/rows.json"
FACTS = ROOT / "src/core/data/gpu_facts.json"
NOTE = ("us: the median time of one layer's one-token attention over `context` tokens of `bytes` each "
        "(ninferno_causal_softmax_attention_bench, d256-h16-kv4, graph, cold L2); fit_kv_read.py")
KV_HEADS = 4
GENERATIONS = {70: "volta", 75: "turing", 80: "ampere", 86: "ga10x", 89: "ada", 120: "gb20x"}
DRAM_ETA, VOLTA_ETA = 0.946, 660 / 870  # choice_constants.h kDramEta, kDramEtaOf: what a kernel gets of the DRAM's rate
DRAM_BOUND = 0.9  # of that share


def collect(args):
    rows = json.loads(ROWS.read_text(encoding="utf-8"))["rows"] if ROWS.exists() else []
    for item in args:
        card, runs = item.split("=", 1)
        times, size = {}, {}
        for run in runs.split(","):
            for r in csv.DictReader(open(run, encoding="utf-8")):
                times.setdefault((r["kv_dtype"], int(r["row_contexts"])), []).append(float(r["median_us"]))
                size[r["kv_dtype"]] = KV_HEADS * (int(r["key_vector_bytes"]) + int(r["value_vector_bytes"]))
        rows = [r for r in rows if r["card"] != card]
        rows += [{"card": card, "kv": kv, "bytes": size[kv], "context": c, "us": round(statistics.median(t), 1)}
                 for (kv, c), t in times.items()]
    lines = ",\n".join("  " + json.dumps(r) for r in rows)
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    ROWS.write_text(f'{{\n "note": "{NOTE}",\n "rows": [\n{lines}\n ]\n}}\n', encoding="utf-8", newline="\n")


def main():
    if sys.argv[1:2] == ["--collect"]:
        return collect(sys.argv[2:])
    data = json.loads(ROWS.read_text(encoding="utf-8"))["rows"]
    facts = {g["name"]: g for g in json.loads(FACTS.read_text(encoding="utf-8"))["gpus"]}
    rate = {}  # generation -> codec -> card -> bytes a second
    for card, kv in sorted({(r["card"], r["kv"]) for r in data}):
        rows = [r for r in data if (r["card"], r["kv"]) == (card, kv)]
        us = statistics.linear_regression([r["context"] for r in rows], [r["us"] for r in rows]).slope
        rate.setdefault(GENERATIONS[facts[card]["cc"]], {}).setdefault(kv, {})[card] = rows[0]["bytes"] / us * 1e6
    for gen, codecs in sorted(rate.items()):
        eta = VOLTA_ETA if gen == "volta" else DRAM_ETA
        for kv, cards in sorted(codecs.items()):
            dram = {c: v / (facts[c]["gbps"] * facts[c]["bus_bits"] / 8 * 1e9) for c, v in cards.items()}
            clock = {c: v / (facts[c]["sms"] * facts[c]["boost_mhz"] * 1e6) for c, v in cards.items()}
            of_dram = min(dram.values()) >= DRAM_BOUND * eta
            factor = {c: codecs["int8"][c] / v if of_dram else eta / dram[c] for c, v in cards.items()}
            print(f"{gen:6} {kv:5} {'DRAM' if of_dram else 'SMs '} factor {statistics.mean(factor.values()):.3f}, "
                  f"bytes a SM-clock {statistics.mean(clock.values()):.3f}: " + ", ".join(
                      f"{c} {factor[c]:.3f} {clock[c]:.2f} ({100 * dram[c]:.0f} % of the DRAM's rate)" for c in cards))


if __name__ == "__main__":
    main()
