#!/usr/bin/env python3
"""Race one board for the relative fit and write its archive: one command a GPU.

  relative_board.py --pci-id 0x2684 --run fit-run-01 \\
      --analyzer build/tests/ninferno_route_analyzer_host --tuner build/bench/ninferno_route_tune

It asks the host for the menu of every census call (relative_census.py) on that board, races
them on the idle GPU a chunk at a time (route_race.py --fit-races), and packs the result as
tools/bench/data/relative/races/<arch>-<chip>-<pci>.jsonl.gz: rows sorted, the device as its
chip and SM count only (a GPU's UUID stays on the machine), bytes that do not depend on when
or where the pack ran.

A chunk's races are written when the chunk ends. The same command after an interruption keeps
every finished chunk of the run directory and goes on with the next one. A run directory holds
one GPU and one build: chunks of another are refused before anything is raced.

  --plan         stop after the menus: needs no GPU and no tuner. Says how many calls the
                 board races, and fails where the host does not know the board
  --calls N      race the first N calls only: a trial that shows the time a chunk takes. The
                 archive is not written

The archive is the contribution. A fit of it needs the host of every architecture and is
described in docs/maintainer/route-regret.md (Reproducing the ranker).
"""
import argparse
import collections
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import relative_census
import route_race

BENCH = Path(__file__).resolve().parent
RACES = BENCH / "data/relative/races"
FROZEN = BENCH / "data/relative/train.jsonl.gz"
CHUNK = 250


def name_of(query):
    """A query as text, whatever order its fields came in."""
    return json.dumps(query, sort_keys=True)


def frozen_queries(pci_id):
    """The queries of the board the frozen first archive holds: a fit takes a query once."""
    with gzip.open(FROZEN, "rt", encoding="utf-8") as file:
        queries = [json.loads(line)["query"] for line in file]
    return {name_of(query) for query in queries if query["pci_id"] == pci_id}


def archive_name(row):
    """<arch>-<chip>-<pci>.jsonl.gz of a race row, as the archives of the fit are named."""
    chip = row["device"].split()[0].split(":")[0]
    return f"{row['arch']}-{chip}-{row['query']['pci_id']:04x}.jsonl.gz"


def one_board(rows):
    """Raise unless the rows are races of one GPU, timed with one build."""
    for value, what in ((lambda r: r["device"], "GPUs"),
                        (lambda r: r["fit_kernel_sha256"], "kernel builds"),
                        (lambda r: r["arch"], "architectures"),
                        (lambda r: r["query"]["pci_id"], "PCI device ids")):
        values = sorted({str(value(row)) for row in rows})
        if len(values) != 1:
            raise ValueError(f"the races are of several {what}: {', '.join(values)}")


def pack(rows):
    """(file name, bytes) of a board's archive from the collector's rows.

    The device keeps its chip and SM count: the collector's row also names the GPU.
    """
    if not rows:
        raise ValueError("no races to pack")
    one_board(rows)
    packed = {}
    for row in rows:
        key = name_of(row["query"])
        if key in packed:
            raise ValueError(f"a query was raced twice: {key}")
        packed[key] = dict(row, device=row["device"].split()[0])
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as file:
        for key in sorted(packed):
            file.write((json.dumps(packed[key], sort_keys=True, separators=(",", ":"))
                        + "\n").encode())
    return archive_name(rows[0]), buffer.getvalue()


def finished(directory, calls):
    """The races of a chunk, or None where the directory does not hold every one of them.

    The file is read, not its presence: a machine that lost power may leave it cut short.
    """
    try:
        with gzip.open(directory / "fit-races.jsonl.gz", "rt", encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]
        raced = sorted(name_of(row["query"]) for row in rows)
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        return None
    return rows if raced == sorted(map(name_of, calls)) else None


def check_board(analyzer, call):
    """Raise, saying what to do, where races of this board on this build are of no use."""
    asked = dict(call, relative=True, features_for=[], fit_candidates=True)
    reply = subprocess.run([analyzer, "route-analyzer", "--execution", "--launch", "graph"],
                           input=json.dumps(asked) + "\n", stdout=subprocess.PIPE, text=True)
    answer = json.loads(reply.stdout.splitlines()[0]) if reply.stdout else {}
    board = f"{call['pci_id']:#06x}"
    if "fit_arch" not in answer:
        raise ValueError(f"the host has no facts of PCI device {board} "
                         f"({answer.get('error', f'exit {reply.returncode}')}): add its row to "
                         "src/core/data/gpu_facts.json and rebuild")
    if answer.get("relative_abstain") == "device":
        raise ValueError(f"the host is a build for SM{answer['fit_arch']} and {board} "
                         f"({answer['chip']}) is a board of another architecture")
    if answer["fit_arch"] < 75:
        raise ValueError(f"SM{answer['fit_arch']} has no tensor mma.sync: the launch replaces a "
                         "route's kernel there, so a race does not time the route it names")
    if answer.get("relative_fit") == "active" and not answer.get("relative_fit_raced"):
        print(f"note: the stored races of SM{answer['fit_arch']} timed other kernels than this "
              "build's. A fit takes one build's races an architecture, so this archive enters "
              "one only when every stored board of the architecture is raced again", flush=True)


def menus(analyzer, pci_id, calls):
    """(the calls the host has a fit menu for, the build's kernel digest)."""
    asked = {tuple(call[field] for field in route_race.KEYS): None for call in calls}
    args = argparse.Namespace(analyzer=analyzer, launch="graph", explore=False)
    plans, (_, digest) = route_race.prepare_fit(args, pci_id, asked)
    return [call for call, key in zip(calls, asked, strict=True) if key in plans], digest


def race(args, calls, digest):
    """The rows of every call: finished chunks are kept, the others are raced."""
    chunks = [calls[i:i + CHUNK] for i in range(0, len(calls), CHUNK)]
    held = {i: rows for i, chunk in enumerate(chunks)
            if (rows := finished(args.run / f"chunk-{i:03}", chunk)) is not None}
    if held:
        one_board([row for rows in held.values() for row in rows])
        if (was := held[min(held)][0]["fit_kernel_sha256"]) != digest:
            raise ValueError(f"{args.run} holds races of another build ({was[:12]}, this one is "
                             f"{digest[:12]}): use a new run directory")
        print(f"{len(held)} of {len(chunks)} chunks are done", flush=True)
    spent = []
    for i, chunk in enumerate(chunks):
        if i in held:
            continue
        output, queries = args.run / f"chunk-{i:03}", args.run / f"chunk-{i:03}.jsonl"
        if output.exists():
            shutil.rmtree(output)  # an interrupted chunk of this run
        args.run.mkdir(parents=True, exist_ok=True)
        queries.write_text("".join(json.dumps(call) + "\n" for call in chunk), encoding="utf-8",
                           newline="\n")
        start = time.monotonic()
        code = subprocess.run(
            [sys.executable, "-B", str(BENCH / "route_race.py"), "--fit-races", "--input",
             str(queries), "--output", str(output), "--analyzer", args.analyzer, "--tuner",
             args.tuner, "--samples", str(args.samples)], stdout=subprocess.DEVNULL).returncode
        rows = finished(output, chunk)
        if code or rows is None:
            raise ValueError(f"chunk {i + 1} of {len(chunks)} failed (exit {code}), its files are "
                             f"in {output}. The same command keeps the {len(held)} done")
        held[i] = rows
        one_board([r for done in held.values() for r in (done[0], done[-1])])
        spent.append(time.monotonic() - start)
        left = (len(chunks) - len(held)) * sum(spent) / len(spent) / 60
        print(f"chunk {i + 1} of {len(chunks)}: {len(chunk)} races in {spent[-1]:.0f} s, "
              f"about {left:.0f} min left", flush=True)
    return [row for i in sorted(held) for row in held[i]]


def collect(args):
    census = list(relative_census.calls(relative_census.read(args.census), args.pci_id))
    check_board(args.analyzer, census[0])
    calls, digest = menus(args.analyzer, args.pci_id, census)
    without = collections.Counter(c["format"] for c in census)
    without.subtract(c["format"] for c in calls)
    held = frozen_queries(args.pci_id)
    frozen = sum(name_of(call) in held for call in calls)
    calls = [call for call in calls if name_of(call) not in held]
    print(f"{args.pci_id:#06x}: {len(calls)} of {len(census)} census calls race on this build"
          + "".join(f", {n} {f} calls have no menu" for f, n in sorted(without.items()) if n)
          + (f", {frozen} are in {FROZEN.name}" if frozen else ""), flush=True)
    if args.plan:
        return
    rows = race(args, calls[:args.calls], digest)
    if args.calls:
        print(f"a trial of {len(rows)} races is complete: run without --calls for the archive")
        return
    name, data = pack(rows)
    (args.run / name).write_bytes(data)
    unstable = sum(bool(row["unstable"]) for row in rows)
    print(f"{len(rows)} races, {unstable} with an unstable route, SHA-256 "
          f"{hashlib.sha256(data).hexdigest()}")
    target = args.races / name
    if target.exists() and target.read_bytes() != data:
        print(f"{target} holds other races of this board and is left as it is. The new archive "
              f"is {args.run / name}")
        return
    args.races.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    print(f"the archive is {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pci-id", type=lambda s: int(s, 0), required=True,
                        help="the board's PCI device id, 0x2684 for an RTX 4090")
    parser.add_argument("--run", type=Path, required=True, help="the run directory")
    parser.add_argument("--analyzer", required=True,
                        help="ninferno_route_analyzer_host of the board's architecture")
    parser.add_argument("--tuner", help="ninferno_route_tune of the same build")
    parser.add_argument("--census", type=Path, default=relative_census.CENSUS)
    parser.add_argument("--races", type=Path, default=RACES, help="where the archive goes")
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--calls", type=int, help="race the first N calls only, as a trial")
    args = parser.parse_args()
    if not args.plan and not args.tuner:
        parser.error("--tuner is required unless --plan")
    if args.samples < 1 or (args.calls is not None and args.calls < 1):
        parser.error("--samples and --calls take a positive count")
    try:
        collect(args)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"relative_board.py: {error}") from None


if __name__ == "__main__":
    main()
