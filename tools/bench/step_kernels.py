#!/usr/bin/env python3
"""The kernels of a plain decode step, from an nsys capture of a running `ninferno-serve`.

    nsys launch --trace=cuda --cuda-graph-trace=node --session-new=step \\
        ninferno-serve MODEL --port 8080 --max-concurrency 1 --spec none
    # once it answers:
    nsys start --session=step -o step.nsys-rep;  (one request);  nsys stop --session=step
    nsys export --type sqlite -o step.sqlite step.nsys-rep
    python tools/bench/step_kernels.py step.sqlite [--table]

Prints one JSON line a capture: the median step, how long its matrices run (where two overlap, once)
and how many kernels stand beside them: tests/fixtures/round_cost/beside.json, which the price of a
step takes the small kernels from (DECISIONS 193). --table adds the kernels, the costliest first.
Standard library only.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import sqlite3
import statistics

# Of a kernel that multiplies by a weight matrix (a prefix of one another: moe_r8_kernel). The small
# projection fused into a recurrent layer's gate is not told apart from the gate.
MATRICES = ("ring_kernel", "r8_kernel", "rmma_kernel", "vec_kernel", "gemm_kernel", "hmma_kernel",
            "gemv_kernel", "i8_kernel", "mmq_kernel")
COMPANION = "weight_walk"  # runs beside the whole step
PAUSE_NS = 60_000          # between two steps; within one the kernels follow at once
FEWEST = 100               # kernels of a step


def kernels(path: str) -> list[tuple[int, int, str]]:
    """(start, end, name) of the capture's kernels in the order they began, ns."""
    with contextlib.closing(sqlite3.connect(path)) as db:
        names = dict(db.execute("select id, value from StringIds"))
        rows = db.execute("select start, end, demangledName from CUPTI_ACTIVITY_KIND_KERNEL "
                          "order by start").fetchall()
    return [(a, b, names[n]) for a, b, n in rows if COMPANION not in names[n]]


def is_matrix(name: str) -> bool:
    return any(m in name for m in MATRICES)


def steps(run: list[tuple[int, int, str]]) -> list[list[tuple[int, int, str]]]:
    """The steps of the commonest length. Pauses part them; steps that follow at once begin at the
    embedding of their token."""
    parts, last = [], []
    for kernel in run:
        if last and kernel[0] - last[-1][1] > PAUSE_NS:
            parts.append(last)
            last = []
        last.append(kernel)
    parts.append(last)
    if sum(len(p) >= FEWEST for p in parts) < 5:
        begins = [i for i, k in enumerate(run) if "embed_gather" in k[2]]
        parts = [run[a:b] for a, b in zip(begins, begins[1:])]
    lengths = collections.Counter(len(p) for p in parts if len(p) >= FEWEST)
    if not lengths:
        raise SystemExit("no decode steps in the capture")
    length = lengths.most_common(1)[0][0]
    return [p for p in parts if len(p) == length]


def split(step: list[tuple[int, int, str]]) -> dict:
    """A step's time, its matrices' (overlaps once), and the kernels of each kind."""
    begun, busy, until, count = step[0][0], 0, 0, 0
    for a, b, name in step:
        if is_matrix(name):
            busy += max(0, b - max(until, a))
            until = max(until, b)
            count += 1
    return {"step_ms": round((max(k[1] for k in step) - begun) / 1e6, 3),
            "matrices_ms": round(busy / 1e6, 3), "matrices": count, "beside": len(step) - count}


def median_step(all_steps: list[list[tuple[int, int, str]]]) -> list[tuple[int, int, str]]:
    length = [step[-1][1] - step[0][0] for step in all_steps]
    middle = statistics.median_low(length)
    return all_steps[length.index(middle)]


def table(step: list[tuple[int, int, str]]) -> str:
    by_name: dict[str, list[int]] = collections.defaultdict(list)
    for a, b, name in step:
        by_name[name[:110]].append(b - a)
    rows = sorted(by_name.items(), key=lambda row: -sum(row[1]))
    return "\n".join(f"{len(t):4d} x {sum(t) / len(t) / 1e3:8.2f} us = {sum(t) / 1e3:8.1f}  {name}"
                     for name, t in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("captures", nargs="+", help="nsys export --type sqlite")
    parser.add_argument("--table", action="store_true", help="the step's kernels, the costliest first")
    args = parser.parse_args()
    for path in args.captures:
        step = median_step(steps(kernels(path)))
        print(json.dumps({"capture": path} | split(step)))
        if args.table:
            print(table(step))


if __name__ == "__main__":
    main()
