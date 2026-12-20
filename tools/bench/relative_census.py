#!/usr/bin/env python3
"""The projections a relative fit is raced on, and the calls of one board.

The census (tools/bench/data/relative/census.jsonl) lists projection shapes: weight format,
activation policy, epilogue, N and K. A shape recorded from a served model is raced at every
width a decode or verify round takes; a shape that only spreads the geometry, at fewer.

  relative_census.py add RECORD...          merge the generic decode shapes of projection
                                            records (NINFERNO_PROJECTION_RECORD) as served
  relative_census.py calls --pci-id 0x2684  the board's races, the input of
                                            route_race.py --fit-races

See docs/maintainer/route-regret.md for the collection and the fit.
"""
import argparse
import json
from pathlib import Path
import re
import sys

CENSUS = Path(__file__).resolve().parent / "data/relative/census.jsonl"
SHAPE = ("format", "policy", "epilogue", "n", "k")
# Every width of 1..32 a speculative round reaches (rows x (depth + 1)), then the wide bands.
SERVED_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 16, 18, 20, 21, 24, 25, 28, 30, 32,
                 40, 48, 64, 96, 128)
SPREAD_WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64)
RECORD = re.compile(r"^(?:capture\.\d+\.)?generic\.(\w+)\.(a\d+)\.(\w+)\.decode\.l\d+$")


def read(path):
    """{shape: served} of a census file; a missing file is an empty census."""
    census = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            shape = tuple(row[name] for name in SHAPE)
            if shape in census:
                raise ValueError(f"duplicate census shape {line}")
            census[shape] = bool(row.get("served", False))
    return census


def write(path, census):
    lines = (json.dumps(dict(zip(SHAPE, shape), **({"served": True} if served else {})))
             for shape, served in sorted(census.items()))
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


def served(census, query):
    """Whether the census marks the shape of a race's query served.

    A query without a policy or an epilogue is the execution tool's default one.
    """
    shape = (query["format"], query.get("policy", "a8"), query.get("epilogue", "store"),
             query["n"], query["k"])
    return census.get(shape, False)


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
    add.add_argument("records", type=Path, nargs="+")
    out = commands.add_parser("calls")
    out.add_argument("--pci-id", type=lambda s: int(s, 0), required=True)
    args = parser.parse_args()
    census = read(args.census)
    if args.command == "add":
        before = sum(census.values())
        for record in args.records:
            for shape in recorded_shapes(record.read_text(encoding="utf-8")):
                census[shape] = True
        write(args.census, census)
        print(f"{sum(census.values()) - before} shapes became served, {len(census)} in the census")
        return
    for call in calls(census, args.pci_id):
        sys.stdout.write(json.dumps(call) + "\n")


if __name__ == "__main__":
    main()
