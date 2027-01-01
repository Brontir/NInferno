#!/usr/bin/env python3
"""Replay the stored races: what the ranking puts first today against what it put first at its fit.

The trees read inputs the analyzer makes (a price, the CTAs an SM holds), so a change of a kernel's
facts or of a law can move them. tests/test_relative_selector.py sees such a change by a digest
(relative_fit_digest.input_digest) and asks this replay what it does: how many first candidates
moved, and whether a group of a board, a band of widths, a format and a policy takes over 1 % longer
by the stored times. It needs a host build of the architecture and no GPU.

  relative_replay.py --host 86=build-86/tests/ninferno_route_analyzer_host          compare
  relative_replay.py --host 86=... --host 89=... --write                            after a fit

After a fit --write stores the first candidates, of hosts built with the new relative_model.inc.
"""
import argparse
import collections
import gzip
import json
from pathlib import Path
import subprocess

DATA = Path(__file__).resolve().parent / "data/relative"
WORSE = 1.01
BANDS = (1, 8, 16, 32, 64)


def races(arch, data=DATA):
    """The rows of an architecture's stored races: as a round runs them, or where no board of it
    has those (SM75) as a race does."""
    found = sorted(data.glob(f"rounds/{arch}-*.jsonl.gz")) or sorted(
        data.glob(f"races/{arch}-*.jsonl.gz"))
    for path in found:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            yield from map(json.loads, file)


def first_candidates(host, rows):
    """The ranking's first candidate of each call, "-" where it has none."""
    asked = "".join(json.dumps(dict(row["query"], relative=True)) + "\n" for row in rows)
    reply = subprocess.run([host, "route-analyzer", "--execution", "--launch", "graph"],
                           input=asked, text=True, capture_output=True, check=True)
    return [next(iter(json.loads(line)["shortlist"]), "-") for line in reply.stdout.splitlines()]


def stored(arch, data=DATA):
    with gzip.open(data / f"firsts/{arch}.txt.gz", "rt", encoding="utf-8") as file:
        return file.read().splitlines()


def write(arch, firsts, data=DATA):
    path = data / f"firsts/{arch}.txt.gz"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(gzip.compress("".join(f"{name}\n" for name in firsts).encode(), mtime=0))


def compare(rows, before, after):
    """(calls whose first candidate moved, [(group, time after / before)] of the groups over the
    gate, the slowest first). A call either candidate of which has no stored time counts as moved
    alone."""
    sums, moved = collections.defaultdict(lambda: [0.0, 0.0]), 0
    for row, old, new in zip(rows, before, after, strict=True):
        moved += old != new
        times, query = row["times_us"], row["query"]
        if old in times and new in times:
            band = next((f"to {top}" for top in BANDS if query["tokens"] <= top), "wider")
            of_group = sums[query["pci_id"], band, query["format"], query["policy"]]
            of_group[0] += times[old]
            of_group[1] += times[new]
    worse = [(key, new / old) for key, (old, new) in sums.items() if new > WORSE * old]
    return moved, sorted(worse, key=lambda entry: -entry[1])


def verdict(rows, before, after):
    """What to do about inputs that moved, in words."""
    moved, worse = compare(rows, before, after)
    told = f"{moved} of {len(before)} first candidates of the stored races moved"
    if not worse:
        return (f"{told}, and no group is over 1 % slower: list the new digest in "
                "src/ops/generic/relative_fit_aged.txt with the reason")
    groups = ", ".join(f"{pci:#06x} {band} tokens {form} {policy} {100 * (ratio - 1):+.1f} %"
                       for (pci, band, form, policy), ratio in worse[:5])
    return (f"{told}, and {len(worse)} groups are over 1 % slower ({groups}): fit again from the "
            "stored races (docs/maintainer/route-regret.md), 40 minutes of a CPU and no GPU. Where "
            "the change made a kernel faster or slower the stored times are not its own: race "
            "those calls, and list the digest with what they say")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", action="append", required=True, metavar="ARCH=PATH")
    parser.add_argument("--write", action="store_true",
                        help="store the first candidates of these hosts as the fit's")
    args = parser.parse_args()
    for arch, host in (item.split("=", 1) for item in args.host):
        rows = list(races(arch))
        firsts = first_candidates(Path(host).resolve(), rows)
        if args.write:
            write(arch, firsts)
        print(f"SM{arch}: {verdict(rows, stored(arch), firsts)}")


if __name__ == "__main__":
    main()
