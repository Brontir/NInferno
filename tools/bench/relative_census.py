#!/usr/bin/env python3
"""The projections a relative fit is raced on, and the calls of one board.

The census (tools/bench/data/relative/census.jsonl) lists projection shapes: weight format,
activation policy, epilogue, N and K. A shape served models run names them under `models`,
each with its layers: the calls of the shape one round of that model makes, which are the
model's weights of that shape. A served shape gets the base grid and the widths its
models ran in recorded rounds. Shapes added for geometry alone get a smaller grid.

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
  relative_census.py widths --model NAME PROJECTION_RECORD GRAPH_RECORD...
                                            merge how one served model's rounds spread
                                            over the widths: a pair of records a load
                                            (NINFERNO_PROJECTION_RECORD and
                                            NINFERNO_GRAPH_RECORD of one server run),
                                            every load counting alike
  relative_census.py calls --pci-id 0x2684  the board's races, the input of
                                            route_race.py --fit-races. Use --extra-widths
                                            for just the observations off the base grid

A model's spread over the widths is its speculation profile's and its load's, not the
board's: at one, two, four and eight sequences an RTX 5090 and an RTX 4090 gave the same
shares to three percent of the calls, while two loads of one board share a tenth of them.

See docs/maintainer/route-regret.md for the collection and the fit.
"""
import argparse
import collections
import json
from pathlib import Path
import re
import sys

from route_race import MAX_TOKENS

CENSUS = Path(__file__).resolve().parent / "data/relative/census.jsonl"
FORMAT_FACTS = Path(__file__).resolve().parents[2] / "src/core/format_facts.h"
SHAPE = ("format", "policy", "epilogue", "n", "k")
# The common grid, including shapes with no recorded rounds yet.
SERVED_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 16, 18, 20, 21, 24, 25, 28, 30, 32,
                 40, 48, 64, 96, 128)
SPREAD_WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64)
RECORD = re.compile(r"^(?:capture\.(\d+)\.)?generic\.(\w+)\.(a\d+)\.(\w+)\.decode\.l\d+$")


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


def read_widths(path):
    """{shape: {model: {tokens: share}}} of a census file, for the rows that carry `widths`."""
    widths = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "widths" in row:
                widths[tuple(row[name] for name in SHAPE)] = row["widths"]
    return widths


def write(path, census, widths):
    """One line a shape: its models' layers, and their width shares where measured."""
    def row(shape, models):
        shares = {name: widths[shape][name] for name in sorted(widths.get(shape, {}))
                  if name in models}
        return dict(zip(SHAPE, shape),
                    **({"models": dict(sorted(models.items()))} if models else {}),
                    **({"widths": shares} if shares else {}))
    lines = (json.dumps(row(shape, models)) for shape, models in sorted(census.items()))
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")


def recorded_shapes(text):
    """The generic decode projections of a projection record, each once."""
    shapes = set()
    for line in text.splitlines():
        fields = line.split()
        match = RECORD.match(fields[0]) if len(fields) == 5 else None
        if match:
            shapes.add((*match.groups()[1:], int(fields[3]), int(fields[4])))
    return shapes


def width_shares(loads):
    """{shape: {tokens: share of the shape's calls}} over loads, every load counting alike.

    loads: (projection record, graph record) texts, a pair a server run. The projection
    record names the shapes and width of each captured graph, the graph record one line a
    replay with the graph's number last, so a shape's calls at a width are the replays of
    the graphs that ran it there. A load counts by its shares, not by its rounds: eight
    sequences finish the same prompts in a sixth of the rounds one sequence takes.
    """
    calls = collections.defaultdict(collections.Counter)
    for projections, graphs in loads:
        replays = collections.Counter(line.split()[-1] for line in graphs.splitlines() if line)
        rounds = sum(replays.values())
        ran = set()
        for line in projections.splitlines():
            fields = line.split()
            match = RECORD.match(fields[0]) if len(fields) == 5 else None
            if match and match.group(1):
                ran.add((match.group(1), (*match.groups()[1:], int(fields[3]), int(fields[4])),
                         int(fields[2])))
        for graph, shape, tokens in ran:
            calls[shape][tokens] += replays[graph] / rounds if rounds else 0
    return {shape: {str(tokens): round(count / sum(by.values()), 4)
                    for tokens, count in sorted(by.items()) if count}
            for shape, by in calls.items() if sum(by.values())}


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


def calls(path, pci_id, *, extra_widths=False):
    """Keep the original grid first so completed chunks of a board can be reused."""
    widths = read_widths(path)
    extra = []
    outside = set()
    for shape, served in sorted(read(path).items()):
        query = dict(zip(SHAPE, shape), pci_id=pci_id)
        if not extra_widths:
            for tokens in SERVED_WIDTHS if served else SPREAD_WIDTHS:
                yield dict(query, tokens=tokens)
        observed = {int(t) for name, shares in widths.get(shape, {}).items() if name in served
                    for t, share in shares.items() if share > 0}
        for tokens in sorted(observed.difference(SERVED_WIDTHS)):
            if 1 <= tokens <= MAX_TOKENS:
                extra.append(dict(query, tokens=tokens))
            else:
                outside.add(tokens)
    if outside:
        print(f"Skipping recorded widths {sorted(outside)} outside the fit range 1..{MAX_TOKENS}",
              file=sys.stderr)
    yield from extra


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
    spread = commands.add_parser("widths")
    spread.add_argument("--model", required=True, help="the served model's name in the census")
    spread.add_argument("records", type=Path, nargs="+",
                        help="PROJECTION_RECORD GRAPH_RECORD of each load")
    out = commands.add_parser("calls")
    out.add_argument("--pci-id", type=lambda s: int(s, 0), required=True)
    out.add_argument("--extra-widths", action="store_true",
                     help="emit only recorded widths missing from the base grid")
    args = parser.parse_args()
    if args.command == "calls":
        for call in calls(args.census, args.pci_id, extra_widths=args.extra_widths):
            sys.stdout.write(json.dumps(call) + "\n")
        return
    census = read(args.census)
    widths = read_widths(args.census)
    if args.command == "widths":
        if len(args.records) % 2:
            raise ValueError("widths takes a projection record and a graph record a load")
        texts = [path.read_text(encoding="utf-8") for path in args.records]
        shares = width_shares(zip(texts[::2], texts[1::2]))
        served = [shape for shape, models in census.items() if args.model in models]
        for shape in served:
            widths.setdefault(shape, {}).pop(args.model, None)
            if shape in shares:
                widths[shape][args.model] = shares[shape]
        write(args.census, census, widths)
        missing = [shape for shape in served if shape not in shares]
        base = sum(share for shape in served for tokens, share in shares.get(shape, {}).items()
                   if int(tokens) in SERVED_WIDTHS)
        print(f"{len(served) - len(missing)} of {len(served)} shapes of {args.model} got widths; "
              f"{100 * base / max(len(served) - len(missing), 1):.1f} % of a shape's calls are "
              "on the base grid")
        for shape in sorted(missing):
            print("no round of the loads ran", *shape, ": every width alike")
        return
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
        write(args.census, census, widths)
        print(f"{sum(map(bool, census.values())) - before} shapes became served, "
              f"{len(census)} in the census")


if __name__ == "__main__":
    main()
