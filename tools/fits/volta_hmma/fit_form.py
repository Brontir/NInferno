#!/usr/bin/env python3
"""The law of the form in which Volta's tile runs a call of up to eight columns
(src/ops/generic/volta_hmma_form.cpp) from tools/fits/data/volta_hmma/forms.csv: calls of a Quadro
GV100 in one team of four warps or two, x converted by a launch or by the CTAs, microseconds with
the weights in the DRAM. A field is empty where that form was not timed.

The loss of a call: how much slower the form of the fewest steps is than its best one. Three
constants: the least mean loss of a set and its neighbours on a grid, so that it stands on a plateau
and not at an edge. The registers, the shared memory and the instructions of the forms are the
kernels' own (src/ops/generic/data/kernel_facts/sm_70.txt). The formats of HELD are left out of the
fit.

    python tools/fits/volta_hmma/fit_form.py             the fit, and the loss of each format
    python tools/fits/volta_hmma/fit_form.py --holdout   the loss on the formats left out

Python 3 alone.
"""
import csv
import itertools
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tools/fits/data/volta_hmma/forms.csv"
FACTS = ROOT / "src/ops/generic/data/kernel_facts/sm_70.txt"
LAW = ROOT / "src/ops/generic/volta_hmma_form.cpp"
CODECS = ROOT / "src/ops/generic/compiled_codecs.h"
CONSTANTS = ("kVoltaAloneSteps", "kVoltaAroundSteps", "kVoltaConvertSteps")
GRID = (range(900, 2101, 200), range(3000, 10001, 1000), range(0, 2601, 650))
HELD = ("iq3s", "q5k")
FORMS = (("0", "0"), ("0", "1"), ("1", "0"), ("1", "1"))  # (two teams, the CTAs convert x)
CODEC = {"iq1s": "GgmlIq1S", "iq1m": "GgmlIq1M", "iq2xxs": "GgmlIq2Xxs", "iq2s": "GgmlIq2S",
         "iq3xxs": "GgmlIq3Xxs", "iq3s": "GgmlIq3S", "iq4xs": "GgmlIq4Xs", "q3k": "GgmlQ3K",
         "q4k": "GgmlQ4K", "q5k": "GgmlQ5K", "q6k": "GgmlQ6K", "q8": "Q8"}
EPILOGUE = {"store": "0", "add": "1", "swiglu": "2"}
SMS, WARPS, REGISTERS, SHARED = 80, 4, 65536, 98304  # the board's, of a team, and an SM's


def tiles():
    """(codec, epilogue, two teams, own) -> (CTAs an SM holds, instructions a superblock)."""
    text = CODECS.read_text(encoding="utf-8")
    listed = text[text.index("#define NINFERNO_VOLTA_HMMA_CODECS"):].split("\n\n")[0]
    names = {kernel: codec for codec, kernel in re.findall(r"X\((\w+), (.+?)\) *\\?$", listed, re.M)}
    columns, out = [], {}
    for line in FACTS.read_text(encoding="utf-8").splitlines():
        if line.startswith("family_columns "):
            columns = line.split()[1:]
        if not line.startswith("vhmma "):
            continue
        row = dict(zip(columns, line.split()))
        if row["NG"] != "1":
            continue
        warps = WARPS * (1 + int(row["halves"]))
        registers = -(-int(row["registers"]) // 8) * 8 * 32 * warps
        held = max(1, min(REGISTERS // registers, SHARED // int(row["shared"])))
        out[names[row["fmt"]], row["E"], row["halves"], row["own"]] = held, int(row["total"])
    return out


def calls():
    out = []
    with DATA.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            timed = [row[k] for k in ("one_launch", "one_own", "two_launch", "two_own")]
            out.append((row["format"], EPILOGUE[row["epilogue"]], int(row["rows"]), int(row["k"]),
                        int(row["tokens"]), {f: float(us) for f, us in zip(FORMS, timed) if us}))
    return out


def steps(facts, call, form, constants):
    """The header's count of a form's steps."""
    alone, around, convert = constants
    name, epilogue, rows, k, tokens, _ = call
    teams, share = 1 + int(form[0]), rows / 32 / SMS
    loops = math.ceil(math.ceil(k / 256) / teams)
    instructions = facts[CODEC[name], epilogue, form[0], "0"][1]
    held, own = facts[CODEC[name], epilogue, *form]
    if form[1] == "1":
        instructions += (own - instructions) * tokens / 8

    def wave(ctas):
        return loops * max(alone, ctas * teams * instructions) + around

    count = 0 if form[1] == "1" else convert
    if share > 8 * held:
        return count + share / held * wave(held)
    full, rest = divmod(math.ceil(share), held)
    return count + full * wave(held) + (wave(rest) if rest else 0)


def loss(facts, call, constants):
    timed = call[5]
    form = min(timed, key=lambda f: steps(facts, call, f, constants))
    return timed[form] / min(timed.values()) - 1


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def stated():
    text = LAW.read_text(encoding="utf-8")
    return tuple(float(re.search(name + r" *= ([0-9.]+);", text).group(1)) for name in CONSTANTS)


def fitted(facts, data):
    alone = {c: mean(loss(facts, call, c) for call in data) for c in itertools.product(*GRID)}

    def around(constants):
        near = [alone[constants]]
        for i, axis in enumerate(GRID):
            at = axis.index(constants[i])
            near += [alone[(*constants[:i], axis[k], *constants[i + 1:])] for k in (at - 1, at + 1)
                     if 0 <= k < len(axis)]
        return mean(near)

    return sorted((around(c), alone[c], c) for c in alone)


def main(args):
    facts, data, constants = tiles(), calls(), stated()
    if args == ["--holdout"]:
        held = [loss(facts, call, constants) for call in data if call[0] in HELD]
        print(f"{len(held)} calls of {', '.join(HELD)}")
        print(f"holdout: {100 * mean(held):.1f} %")
        return
    print(", ".join(CONSTANTS), "- the mean loss with the neighbours', and alone")
    for near, alone, values in fitted(facts, [c for c in data if c[0] not in HELD])[:5]:
        print(f"  {values}  {100 * near:.2f} %  {100 * alone:.2f} %")
    print(f"  stated {constants}")
    for name in CODEC:
        losses = [loss(facts, call, constants) for call in data if call[0] == name]
        print(f"{name:7s} {'left out' if name in HELD else 'fitted  '} {len(losses):3d} calls: "
              f"{100 * mean(losses):.1f} %, worst {100 * max(losses):.0f} %")
    print(f"all {len(data)}: {100 * mean(loss(facts, call, constants) for call in data):.2f} %")


if __name__ == "__main__":
    main(sys.argv[1:])
