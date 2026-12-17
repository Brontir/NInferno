#!/usr/bin/env python3
"""Replay grouped measurements on boards and matrix sizes excluded from fitting."""
import argparse
import collections
import csv
import json
import subprocess
from pathlib import Path

import check_execution_prices as prices
import fit_execution_transfer as fit


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return fit.measurements(src)


def check_split(training, evaluation):
    def cases(batches):
        return [q for batch in batches.values() for q, _, _ in batch]

    train, test = cases(training), cases(evaluation)
    for name, key in (("PCI id", lambda q: q["pci_id"]),
                      ("matrix size", lambda q: (q["n"], q["k"]))):
        overlap = set(map(key, train)).intersection(map(key, test))
        if overlap:
            raise ValueError(f"{name} also present in training: {sorted(overlap)}")


def evaluate(batches, analyzer, overrides):
    jobs = collections.defaultdict(list)
    for launch, batch in batches.items():
        for q, route, ns in batch:
            case = tuple(q[k] for k in ("format", "epilogue", "n", "k", "tokens"))
            jobs[launch, q["pci_id"], q["policy"]].append((case, route, ns))

    pairs = collections.defaultdict(list)
    for (launch, pci, policy), rows in jobs.items():
        binary = overrides.get(pci, analyzer)
        answers = prices.predict(binary, launch, pci, [r[0] for r in rows],
                                 policy=policy, finite_launch=True)
        for (case, route, measured), a in zip(rows, answers, strict=True):
            if a.get("executed") != route:
                raise ValueError(f"{pci:#x} {case}: expected {route}, got {a.get('executed')}")
            forecast = prices.forecast_fields(a, True)["forecast_ns"]
            if forecast is None or not fit.finite(a["ns"]) or a["ns"] <= 0:
                raise ValueError(f"{pci:#x} {case}: missing or invalid execution price or forecast")
            for key in ("all", hex(pci), launch, route.partition(".")[0]):
                pairs[key].append((measured, a["ns"], forecast))
    return {key: {"ns": prices.paired_errors(group, 1),
                  "forecast_ns": prices.paired_errors(group, 2)}
            for key, group in pairs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyzer", required=True, help="default host analyzer")
    parser.add_argument("--for-cc", action="append", default=[], metavar="CC=PATH")
    parser.add_argument("--training", type=Path, default=fit.DATA)
    parser.add_argument("--holdout", type=Path, default=fit.DATA.with_name("holdout.csv"))
    args = parser.parse_args()
    try:
        batches = read(args.holdout)
        check_split(read(args.training), batches)
        print(json.dumps(evaluate(batches, args.analyzer, fit.analyzers(args.for_cc)), indent=2))
    except (OSError, ValueError, ArithmeticError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
