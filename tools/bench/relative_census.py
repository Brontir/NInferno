#!/usr/bin/env python3
"""The projections a relative fit is raced on, and the calls of one board.

The census (tools/bench/data/relative/census.jsonl) lists projection shapes: weight format,
activation policy, epilogue, N and K. A shape served models run names them under `models`,
each with its layers: the calls of the shape one round of that model makes, which are the
model's weights of that shape. A served shape is raced at every width a decode or verify
round takes; a shape that only spreads the geometry, at fewer.

A projection record (NINFERNO_PROJECTION_RECORD) says which shapes go through the generic
decode projection, each once a graph capture however many layers have it. The artifact's
conversion.json beside it lists the weights, so the two together give the layers. A model
served with a drafter of its own artifact needs both conversion files.

  relative_census.py add --model NAME --conversion ARTIFACT.conversion.json... -- RECORD...
                                            merge one served model: the generic decode
                                            shapes of its records, with their layers; a
                                            shape none of the artifacts has a weight of is
                                            printed and counts once, as every shape does
                                            without a conversion.json
  relative_census.py calls --pci-id 0x2684  the board's races, the input of
                                            route_race.py --fit-races

See docs/maintainer/route-regret.md for the collection and the fit.
"""
import argparse
import collections
import json
from pathlib import Path
import re
import sys

CENSUS = Path(__file__).resolve().parent / "data/relative/census.jsonl"
FORMAT_FACTS = Path(__file__).resolve().parents[2] / "src/core/format_facts.h"
SHAPE = ("format", "policy", "epilogue", "n", "k")
# Every width of 1..32 a speculative round reaches (rows x (depth + 1)), then the wide bands.
SERVED_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 16, 18, 20, 21, 24, 25, 28, 30, 32,
                 40, 48, 64, 96, 128)
SPREAD_WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64)
RECORD = re.compile(r"^(?:capture\.\d+\.)?generic\.(\w+)\.(a\d+)\.(\w+)\.decode\.l\d+$")


def read(path):
    """{shape: {model: layers}} of a census file, no model for a shape none serves.

    A missing file is an empty census.
    """
    census = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            shape = tuple(row[name] for name in SHAPE)
            if shape in census:
                raise ValueError(f"duplicate census shape {line}")
            census[shape] = dict(row.get("models", {}))
    return census


def members(path):
    """{model: {its served shape: calls}} of a census file, from the rows' `models`.

    A row's `models` maps each served model that runs the shape to its layers of it. A
    measured round does not take every width alike: where a row carries `widths`
    ({model: {tokens: share of the model's calls of the shape}}), calls is
    {tokens: layers x share} instead of the layers alone. No census has to carry it.
    """
    models = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            shape = tuple(row[key] for key in SHAPE)
            for name, layers in row.get("models", {}).items():
                shares = row.get("widths", {}).get(name)
                models.setdefault(name, {})[shape] = (
                    {int(tokens): layers * share for tokens, share in shares.items()}
                    if shares else layers)
    return models


def round_calls(shapes, query):
    """The calls of a race's query a round of the model makes (members' `shapes`)."""
    calls = shapes[(query["format"], query.get("policy", "a8"), query.get("epilogue", "store"),
                    query["n"], query["k"])]
    return calls.get(query["tokens"], 0) if isinstance(calls, dict) else calls


def write(path, census):
    lines = (json.dumps(dict(zip(SHAPE, shape),
                             **({"models": dict(sorted(models.items()))} if models else {})))
             for shape, models in sorted(census.items()))
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")


def recorded_shapes(text):
    """The generic decode projections of a projection record, each once."""
    shapes = set()
    for line in text.splitlines():
        fields = line.split()
        match = RECORD.match(fields[0]) if len(fields) == 5 else None
        if match:
            shapes.add((*match.groups(), int(fields[3]), int(fields[4])))
    return shapes


def route_formats(header=FORMAT_FACTS):
    """{a weight format's name: its route spelling}, as core/format_facts.h pairs them."""
    return dict(re.findall(r'\.name\s*=\s*"([^"]+)",\s*\.route\s*=\s*"([^"]+)"',
                           header.read_text(encoding="utf-8")))


def weights(conversions, formats):
    """{(format, rows, K): weights} of conversion.json documents, formats as routes spell.

    One matrix weight is one projection call a round; a weight of a format without a route
    spelling is no projection's.
    """
    count = collections.Counter()
    for conversion in conversions:
        for weight in conversion["methods"]:
            if len(weight["shape"]) == 2 and weight["format"] in formats:
                count[(formats[weight["format"]], *weight["shape"])] += 1
    return count


def layers_of(shape, count):
    """The weights a recorded shape is the call of, 0 where the artifacts list none.

    A fused gate and up call is recorded with the rows of one of the two: its weight holds
    both.
    """
    kind, _, epilogue, n, k = shape
    return count.get((kind, 2 * n if epilogue == "swiglu" else n, k), 0)


def layers(census, query):
    """The layers of a race's query in the served model that has most, 0 where none runs it.

    A query without a policy or an epilogue is the execution tool's default one.
    """
    shape = (query["format"], query.get("policy", "a8"), query.get("epilogue", "store"),
             query["n"], query["k"])
    return max(census.get(shape, {}).values(), default=0)


def calls(census, pci_id):
    """One query a shape and width, in census order."""
    for shape, served in sorted(census.items()):
        for tokens in SERVED_WIDTHS if served else SPREAD_WIDTHS:
            yield dict(zip(SHAPE, shape), pci_id=pci_id, tokens=tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--census", type=Path, default=CENSUS)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add")
    add.add_argument("--model", required=True, help="the served model's name in the census")
    add.add_argument("--conversion", type=Path, nargs="*", default=[],
                     help="the conversion.json of every artifact the records were taken with")
    add.add_argument("records", type=Path, nargs="+")
    out = commands.add_parser("calls")
    out.add_argument("--pci-id", type=lambda s: int(s, 0), required=True)
    args = parser.parse_args()
    census = read(args.census)
    if args.command == "add":
        before = sum(map(bool, census.values()))
        count = weights((json.loads(path.read_text(encoding="utf-8"))
                         for path in args.conversion), route_formats())
        shapes = set().union(*(recorded_shapes(record.read_text(encoding="utf-8"))
                               for record in args.records))
        if not args.conversion:
            print(f"no conversion.json of {args.model}: every shape counted once")
        for shape in sorted(shapes):
            found = layers_of(shape, count)
            if not found and args.conversion:
                print("no weight of", *shape, "in the artifacts: counted once")
            census.setdefault(shape, {})[args.model] = found or 1
        write(args.census, census)
        print(f"{sum(map(bool, census.values())) - before} shapes became served, "
              f"{len(census)} in the census")
        return
    for call in calls(census, args.pci_id):
        sys.stdout.write(json.dumps(call) + "\n")


if __name__ == "__main__":
    main()
