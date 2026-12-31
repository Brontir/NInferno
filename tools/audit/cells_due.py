#!/usr/bin/env python3
"""Which measured cells of the step exam are old, and which six are timed again before a release.

  cells_due.py [--root DIR] [--head REF] [--sample VERSION] [--driver VERSION]

The law of a decode step's time is judged on cells timed on the lab's boards
(tests/fixtures/round_cost: tunes.json, one request; steady.json, one to eight). An engine that got
faster since runs other rounds than those, and a constant that fits them fits nothing that is served:
of the cells of 24 December 2026 one in four was more than 5 % off a week later (#2327). So every row
says the `build` it was timed with (a commit), the `date` and the board's `driver`, and
tests/test_spec_step_exam.cpp refuses a row that does not.

A row is old where a commit between its build and --head changed a kernel, the decode step or what
runs it (PATHS), and where the board has another driver now (--driver; the lab updates its boards
together). --sample draws six rows by the version's name, each on another board, so nobody picks
them, and prints how each is timed. More than one of them off by more than 5 %: time all old rows of
those boards again.

Exit: 0 nothing old, 1 old rows, 2 error (a row without its build, date or driver).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

FIXTURES = "tests/fixtures/round_cost"
FILES = ("tunes.json", "steady.json")
# What a decode step is made of: the kernels, the passes, the engine that launches them. Not the
# store of contexts, which works between steps, nor the record of how well constants fit.
PATHS = ("src/core", "src/ops", "src/models", "src/runtime",
         ":(exclude)src/runtime/engine/context_cache", ":(exclude)src/core/fitted_holdouts.h")
SAMPLE = 6
FIELDS = {"build": re.compile(r"[0-9a-f]{9,40}\Z"), "date": re.compile(r"\d{4}-\d\d-\d\d\Z"),
          "driver": re.compile(r"\d+(\.\d+)+\Z")}


def rows_of(documents):
    """[(file, row)] of {file: its JSON}; ValueError names a row without its age."""
    rows = []
    for name, document in documents.items():
        for row in document["rows"]:
            for field, form in FIELDS.items():
                if not form.match(str(row.get(field, ""))):
                    raise ValueError(f"{name}: {label(row)} has no {field}")
            rows.append((name, row))
    return rows


def label(row):
    mode = row.get("activations", "fast")
    return (f"{row.get('host', '?')} {row.get('repo', '?').split('/')[-1]} {row.get('quant', '?')}"
            + ("" if mode == "fast" else f" {mode}"))


def reasons(row, changes, driver):
    """Why a row is old, [] where it is not. changes: {build: commits to PATHS since it}."""
    out = []
    if changes[row["build"]]:
        out.append(f"{changes[row['build']]} commits to the step since {row['build'][:9]}")
    if driver and driver != row["driver"]:
        out.append(f"driver {row['driver']}, now {driver}")
    return out


def sample(rows, version):
    """SAMPLE rows in an order that only the version's name decides, a board once while others are
    left."""
    order = sorted(rows, key=lambda r: hashlib.sha256(
        f"{version} {r[0]} {label(r[1])}".encode()).hexdigest())
    seen, first, rest = set(), [], []
    for r in order:
        (rest if r[1]["board"] in seen else first).append(r)
        seen.add(r[1]["board"])
    return (first + rest)[:SAMPLE]


def command(name, row):
    """How the row's cells are timed."""
    model = f"{row['repo']} --quant {row['quant']}"
    configs = [c for c in row["ms"] if c != "plain"]
    if name == "tunes.json":
        return f"ninferno spec-tune <the converted {model}> --configs {','.join(configs)}"
    streams = sorted({int(c) for by in row["ms"].values() for c in by})
    return (f"ninferno-serve {model} --activations {row.get('activations', 'fast')} "
            f"--max-concurrency {max(streams)} --max-context 4096 --with-drafters --spec KIND "
            f"--draft-tokens K --spec-load none --ngram-draft-tokens 0 --side-drafts off, for each "
            f"of {', '.join(row['ms'])}; tools/bench/steady_rounds.py --streams "
            f"{' '.join(map(str, streams))} --tokens 384")


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--sample", metavar="VERSION", help="draw the rows to time before it")
    ap.add_argument("--driver", help="the boards' driver now")
    args = ap.parse_args(argv)
    try:
        rows = rows_of({name: json.loads((args.root / FIXTURES / name).read_text(encoding="utf-8"))
                        for name in FILES})
        changes = {build: len(git(args.root, "rev-list", f"{build}..{args.head}", "--",
                                  *PATHS).split())
                   for build in {row["build"] for _, row in rows}}
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        print(f"cells_due: {getattr(e, 'stderr', None) or e}", file=sys.stderr)
        return 2
    old = [(name, row, why) for name, row in rows if (why := reasons(row, changes, args.driver))]
    for name, row, why in sorted(old, key=lambda o: (o[1]["date"], o[0], label(o[1]))):
        print(f"{row['date']} {name[:-5]:6} {label(row)}: {'; '.join(why)}")
    print(f"{len(old)} of {len(rows)} rows are old")
    if args.sample:
        print(f"\nTo time before {args.sample}:")
        for name, row in sample(rows, args.sample):
            print(f"- {label(row)} ({name})\n    {command(name, row)}")
    return 1 if old else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
