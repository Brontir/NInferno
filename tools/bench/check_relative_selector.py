#!/usr/bin/env python3
"""Replay three independent exhaustive sweeps. Use only pass three to score decisions.

The input contains the actual evidence selection and the frozen native ranking
per call. Optional --host ARCH=PATH scores the current native builds instead: the route
each serves under the relative policy, then the rest of its ranking.
A missing measured candidate, duplicate case or incomplete sweep is an error. A case where a
present build serves a kernel the sweeps never timed (the ring tile, which came after them)
is left out and counted (`untimed`).
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import statistics
import subprocess

from route_race import decide, finalists


def validate(case, order):
    times = case["times_us"]
    if (case["stock"] not in times or not order or len(set(order)) != len(order)
            or not set(order) <= times.keys()):
        raise ValueError(f"unmeasured or duplicate schedule for {case['query']}")
    if any(len(v) != 3 or not all(math.isfinite(x) and x > 0 for x in v) for v in times.values()):
        raise ValueError("expected three positive independent measurements per candidate")


def evaluate(case, order):
    validate(case, order)
    times = case["times_us"]
    top = order[:6]
    screen = {r: times[r][0] for r in top}
    again = finalists(top, screen)
    confirmed = {r: times[r][1] for r in again[::-1]}
    winner, _ = decide(top, screen, confirmed)
    held = {r: t[2] for r, t in times.items()}
    return dict(best=min(held.values()), evidence=held[case["stock"]], relative=held[top[0]],
                race=held[winner], top6_bound=min(held[r] for r in top))


def summary(rows, policy):
    gaps = sorted(100 * (r[policy] / r["best"] - 1) for r in rows)
    total = sum(r[policy] for r in rows)
    return dict(cases=len(rows), exact=sum(x <= 1e-8 for x in gaps),
                within_3pct=sum(x <= 3.0000001 for x in gaps),
                mean_pct=statistics.mean(gaps), p95_pct=gaps[math.ceil(.95 * len(gaps)) - 1],
                worst_pct=max(gaps), total_pct=100 * (total / sum(r["best"] for r in rows) - 1),
                faster=sum(r[policy] < r["evidence"] for r in rows),
                slower=sum(r[policy] > r["evidence"] for r in rows))


def native(host, rows):
    """A build's own order of each case: the route it serves first, which is the evidence
    walk's where the ranking leaves the call (`relative_abstain`), then the ranking's rest."""
    queries = "".join(json.dumps(dict(r["query"], relative=True)) + "\n" for r in rows)
    result = subprocess.run([host, "route-analyzer", "--execution", "--launch", "graph"],
                            text=True, input=queries, check=True, capture_output=True)
    for line in result.stdout.splitlines():
        answer = json.loads(line)
        served, ranked = answer["executed"], answer["shortlist"]
        if answer["relative_fit"] != "active":
            raise ValueError(f"the build holds no active fit: {line[:200]}")
        if answer["authority"] == "relative" and ranked[0] != served:
            raise ValueError(f"the ranking's first route was demoted: {line[:200]}")
        yield [served, *(route for route in ranked if route != served)]


def replay(path, hosts, missing_dir=None):
    groups, batches = defaultdict(list), defaultdict(list)
    coverage = {key: defaultdict(Counter) for key in ("board", "format", "tokens")}
    missing, routes = defaultdict(list), Counter()
    seen = set()
    changed = untimed = 0
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            case = json.loads(line)
            identity = json.dumps(case["query"], sort_keys=True)
            if identity in seen:
                raise ValueError(f"duplicate query {identity}")
            seen.add(identity)
            # A new unmeasured winner must not hide a broken control sweep.
            if hosts:
                validate(case, case["order"])
            batches[case["arch"]].append(case)
    if not batches:
        raise ValueError("empty replay")
    for arch, cases in batches.items():
        for start in range(0, len(cases), 128):
            batch = cases[start:start + 128]
            orders = native(hosts[arch], batch) if hosts else (r["order"] for r in batch)
            for case, order in zip(batch, orders, strict=True):
                query = case["query"]
                absent = order[0] not in case["times_us"]
                for key, value in (("board", case["board"]), ("format", query["format"]),
                                   ("tokens", query["tokens"])):
                    counts = coverage[key][value]
                    counts["total"] += 1
                    counts["scored"] += int(not absent)
                    counts["untimed"] += int(absent)
                if hosts and absent:
                    untimed += 1
                    routes[order[0]] += 1
                    missing[int(str(query["pci_id"]), 0)].append(query)
                    continue
                changed += order != case["order"]
                row = evaluate(case, order)
                novel = case["group"] in ("extra", "large")
                for group in ("all", "unseen_shapes" if novel else "model_shapes", case["board"]):
                    groups[group].append(row)
    if missing_dir is not None:
        # One board per route_race input. Never mix with a previous build's gaps.
        missing_dir.mkdir(parents=True, exist_ok=False)
        for pci, queries in sorted(missing.items()):
            with (missing_dir / f"{pci:04x}.jsonl").open("w", encoding="utf-8") as file:
                for query in queries:
                    print(json.dumps(query), file=file)
    policies = ("evidence", "relative", "race", "top6_bound")
    return dict(total=len(seen), scored=len(seen) - untimed,
                coverage=coverage, untimed_routes=routes,
                changed_lists=changed, untimed=untimed, groups={
        group: {name: summary(rows, name) for name in policies} for group, rows in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("races", type=Path)
    parser.add_argument("--host", action="append", default=[], metavar="ARCH=PATH")
    parser.add_argument("--missing-dir", type=Path,
                        help="write untimed calls by PCI device ID to a new directory for route_race")
    parser.add_argument("--require-complete", action="store_true",
                        help="fail after printing the report if any served route was untimed")
    args = parser.parse_args()
    hosts = {int(s): Path(name).resolve() for s, name in (item.split("=", 1) for item in args.host)}
    if args.missing_dir and not hosts:
        parser.error("--missing-dir requires --host")
    report = replay(args.races, hosts, args.missing_dir)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.require_complete and report["untimed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
