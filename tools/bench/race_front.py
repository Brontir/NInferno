#!/usr/bin/env python3
"""The front of a board's earlier fit races, as input of a race timed as in a round.

    python3 tools/bench/race_front.py --board 0x2705 ARCHIVE... > calls.jsonl
    python3 tools/bench/route_race.py --fit-races --round --samples 3 --input calls.jsonl ...

A race row (tools/bench/data/relative/README.md) becomes its query with a shortlist: the eight
routes the earlier race timed fastest, and the fastest of every other family that took at most
three times as long as the race's first. A route further back keeps the label it has.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys

FIRST = 8
WITHIN = 3.


def front(times):
    order = sorted(times, key=times.get)
    routes = order[:FIRST]
    held = {name.split('.')[0] for name in routes}
    for name in order[FIRST:]:
        family = name.split('.')[0]
        if family not in held and times[name] <= WITHIN * times[order[0]]:
            routes.append(name)
            held.add(family)
    return routes


def rows(paths, board):
    seen = set()
    for path in paths:
        with gzip.open(path, 'rt', encoding='utf-8') as file:
            for line in file:
                row = json.loads(line)
                query = row['query']
                if query['pci_id'] != board or len(row['times_us']) < 2:
                    continue
                key = json.dumps(query, sort_keys=True)
                if key in seen:
                    raise ValueError(f'{path}: a query raced twice: {key}')
                seen.add(key)
                yield dict(query, shortlist=front(row['times_us']))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--board', required=True, type=lambda s: int(s, 0), help='PCI device id')
    parser.add_argument('archives', nargs='+', type=Path)
    args = parser.parse_args()
    # The calls of one weight together: a race builds each weight once.
    picked = sorted(rows(args.archives, args.board),
                    key=lambda q: (q['format'], q['k'], q['n'], q['epilogue'], q['policy'],
                                   q['tokens']))
    for row in picked:
        json.dump(row, sys.stdout, sort_keys=True)
        print()


if __name__ == '__main__':
    main()
