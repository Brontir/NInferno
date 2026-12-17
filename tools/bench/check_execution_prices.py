#!/usr/bin/env python3
r"""Check route-analyzer --execution against a fixed route-tune grid, one board per invocation.

Run route-tune with --decode-only 1 --a8-candidates 1 --graph 1 on recorded shapes, with
the release tables, evidence policy and no group-sums plane. Use the same build for each pass.
Example (the optional shapes and points also detect cases absent from *both* CSVs):

    python3 tools/bench/check_execution_prices.py --analyzer build/ninferno_route_analyzer_host \
        --selected s1.csv s2.csv --routes r1.csv r2.csv --shapes grid.txt --points 9,16,24,32

For stream timings use --launch stream. A graph sweep can include flushed single calls when
weights are too large for a second copy. Use --launch recorded to split by protocol. This checks timing
predictions only. Use stock, full devices. The CSVs lack memory partitions, subsystem ids
and build revisions, and do not certify numerical correctness.
"""
import argparse
import csv
import json
import math
import statistics
import subprocess
import sys


def rows(path, extra):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        required = ("format compute epilogue n k T run device pci_device_id " + extra).split()
        missing = set(required) - set(fields)
        if missing or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: missing {sorted(missing)} or duplicate columns")
        for r in reader:
            if None in r or any(not (r[k] or "").strip() for k in required):
                raise ValueError(f"{path}:{reader.line_num}: malformed or incomplete row")
            if r["compute"] != "a8" or r["epilogue"] not in ("store", "add", "swiglu"):
                raise ValueError(f"{path}:{reader.line_num}: expected an AllowA8 projection")
            case = (r["format"], r["epilogue"], int(r["n"]), int(r["k"]), int(r["T"]))
            pci = int(r["pci_device_id"], 16)
            if min(case[2:]) <= 0 or not 0 < pci <= 0xffff:
                raise ValueError(f"{path}:{reader.line_num}: invalid dimensions or PCI id")
            yield (r["run"], r["device"], pci), case, r


def expected_cases(shapes, points):
    if shapes is None and points is None:
        return None
    if not shapes or not points:
        raise ValueError("supply --shapes and --points together")
    tokens = [int(x) for x in points.split(",")]
    expected = set()
    with open(shapes, encoding="utf-8") as f:
        for line in f:
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            fmt, compute, ep, n, k = fields
            if ep not in ("store", "add", "swiglu") or compute != ("a8" if fmt == "fp8" else "a16"):
                raise ValueError(f"{shapes}: expected an AllowA8 input: {line.strip()}")
            expected.update((fmt, ep, int(n), int(k), t) for t in tokens)
    return expected


def measurements(args):
    if len(args.selected) != len(args.routes):
        raise ValueError("supply one --selected CSV for each --routes CSV, in pass order")
    expected = expected_cases(args.shapes, args.points)
    runs, boards, selected, protocols, times = set(), set(), {}, {}, {}
    for sel, routes in zip(args.selected, args.routes):
        identities, picks, seen = set(), {}, set()
        for identity, case, row in rows(sel, "selected"):
            identities.add(identity)
            if case in picks or selected.setdefault(case, row["selected"]) != row["selected"]:
                raise ValueError(f"{sel}: repeated or changed selection at {case}")
            picks[case] = row["selected"]
        if not picks:
            raise ValueError(f"{sel}: no selections")
        if expected is None:
            # route-tune visits every point for every shape.
            widths = {c[-1] for c in picks}
            expected = {shape + (t,) for shape in {c[:-1] for c in picks} for t in widths}
        if expected != picks.keys():
            raise ValueError(f"{sel}: missing {expected - picks.keys()}, extra {picks.keys() - expected}")
        for identity, case, row in rows(routes, "route median_us protocol calls samples"):
            identities.add(identity)
            route = row["route"]
            if case not in picks or (case, route) in seen:
                raise ValueError(f"{routes}: unexpected or repeated timing at {case} {route}")
            seen.add((case, route))
            kind, calls, samples = row["protocol"], int(row["calls"]), int(row["samples"])
            if (kind not in ("graph", "copies", "flushed", "warm")
                    or (args.launch != "recorded" and (kind == "graph") != (args.launch == "graph"))
                    or calls < 1 or samples < 1
                    or (kind in ("graph", "copies")) != (calls > 1)
                    or protocols.setdefault(case, (kind, calls, samples)) != (kind, calls, samples)):
                raise ValueError(f"{routes}: incompatible timing protocol at {case}: {kind} {calls} {samples}")
            ns = float(row["median_us"]) * 1000
            if not math.isfinite(ns) or ns <= 0:
                raise ValueError(f"{routes}: invalid median at {case} {route}")
            if route == picks[case]:
                times.setdefault(case, []).append(ns)
        missing = picks.items() - seen
        if missing:
            raise ValueError(f"{routes}: selected routes without timings: {sorted(missing)}")
        if len(identities) != 1:
            raise ValueError(f"{sel} and {routes}: mixed runs or devices")
        run, board, pci = identities.pop()
        boards.add((board, pci))
        if run in runs or len(boards) != 1 or "-policy.legacy" in run or "-routedir." in run:
            raise ValueError(f"{routes}: repeated run, different board or non-default routing")
        runs.add(run)
    return (pci, board.split()[0], selected, {c: statistics.median(v) for c, v in times.items()},
            {case: value[0] for case, value in protocols.items()})


def predict(binary, launch, pci, cases, device=None, *, lab_timing=None, residency=False):
    # route-tune installs no ScopedRoundLanes. A single sequence (lanes=1) changes verify.
    queries = [dict(pci_id=pci, format=fmt, epilogue=ep, n=n, k=k, tokens=t,
                    lanes=0, policy="a8") for fmt, ep, n, k, t in cases]
    cmd = [binary, "route-analyzer", "--execution", "--launch", launch]
    if lab_timing:
        cmd += ["--lab-timing", lab_timing]
    if residency:
        for query in queries:
            query["compare"] = True
    run = subprocess.run(cmd,
                         input="".join(json.dumps(q) + "\n" for q in queries),
                         stdout=subprocess.PIPE, text=True)
    lines = run.stdout.splitlines()
    if run.returncode:
        detail = next((line for line in lines if '"error"' in line), "")
        raise ValueError(f"analyzer exited {run.returncode}: {detail}")
    if len(lines) != len(cases):
        raise ValueError(f"expected {len(cases)} answers, got {len(lines)}")
    answers = [json.loads(line) for line in lines]
    for case, answer in zip(cases, answers):
        if not isinstance(answer, dict) or answer.get("launch") != launch or answer.get("route_policy") != "evidence":
            raise ValueError(f"{case}: analyzer used a different launch or policy")
        if device and f"{answer['chip']}:{answer['sms']}sm" != device:
            raise ValueError(f"{case}: device {device} differs from the registry board")
        if bool(lab_timing) != (answer.get("timing_source") == "lab"):
            raise ValueError(f"{case}: timing source mismatch")
    return answers


def errors(values):
    """Absolute relative error in percent. p95 uses the nearest rank, including small samples."""
    values = sorted(values)
    return {"count": len(values), "median_pct": statistics.median(values) if values else None,
            "p95_pct": values[math.ceil(0.95 * len(values)) - 1] if values else None}


def residency_price(answer, route):
    rows = [r for r in answer["comparison"]["candidates"] if r["route"] == route]
    if not rows and answer["ns"] is None:
        return None
    if (len(rows) != 1 or rows[0].get("executed") != route or rows[0]["ns"] != answer["ns"]
            or rows[0]["source"] != answer["source"]):
        raise ValueError(f"comparison differs from execution of {route}")
    ns = rows[0].get("residency", {}).get("ns")
    if ns is not None and (type(ns) not in (int, float) or not math.isfinite(ns) or ns <= 0):
        raise ValueError(f"invalid residency price for {route}")
    return ns


def score(selected, measured, answers, details=False, *, residency=False):
    groups = {"analyzer": [], "selector": []}
    paired, proxy, different, different_proxy, unavailable, rows = [], [], [], [], [], []
    replaced, original, trial, covered = [], [], [], []
    for (case, route), answer in zip(selected.items(), answers, strict=True):
        if not isinstance(answer, dict) or "error" in answer:
            raise ValueError(f"{case}: analyzer failed: {answer}")
        if answer.get("executed") != route:
            raise ValueError(f"{case}: measured {route}, analyzer executed {answer.get('executed')}")
        source, ns = answer["source"], answer["ns"]
        rank, rank_ns = answer["rank_first"], answer["rank_ns"]
        if (source not in ("analyzer", "selector", "unavailable") or (source == "unavailable") != (ns is None)
                or (rank_ns is None) != (rank is None)
                or (rank is not None and (not isinstance(rank, str) or not rank))):
            raise ValueError(f"{case}: inconsistent price or rank: {answer}")
        for value in (ns, rank_ns):
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{case}: invalid price: {answer}")
        if details:
            rows.append(dict(case=case, selected=route, measured_ns=measured[case], source=source,
                             ns=ns, rank_first=rank, rank_ns=rank_ns))
        if residency:
            estimate = residency_price(answer, route)
            if details:
                rows[-1]["residency_ns"] = estimate
            if estimate is not None:
                covered.append(100 * abs(estimate / measured[case] - 1))
                if ns is not None:
                    original.append(100 * abs(ns / measured[case] - 1))
                    replaced.append(covered[-1])
            if ns is not None:
                trial.append(100 * abs((estimate if estimate is not None else ns) / measured[case] - 1))
        if ns is None:
            unavailable.append(case)
            continue
        error = 100 * abs(ns / measured[case] - 1)
        groups[source].append(error)
        if rank_ns is not None:
            paired.append(error)
            proxy.append(100 * abs(rank_ns / measured[case] - 1))
            if rank != route:
                different.append(error)
                different_proxy.append(proxy[-1])
    result = {"cases": len(selected), "priced": errors(groups["analyzer"] + groups["selector"]),
              "by_source": {s: errors(values) for s, values in groups.items()},
              "unavailable": len(unavailable), "unavailable_cases": unavailable,
              "paired": {"execution": errors(paired), "rank_proxy": errors(proxy)},
              "disagreements": {"execution": errors(different), "rank_proxy": errors(different_proxy)}}
    if details:
        result["details"] = rows
    if residency:
        result["residency"] = {"all_estimates": errors(covered),
                               "paired_execution": errors(original), "paired_residency": errors(replaced),
                               "trial_on_priced": errors(trial)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analyzer", required=True, help="ninferno_route_analyzer_host or ninferno-serve")
    parser.add_argument("--launch", choices=("graph", "stream", "recorded"), default="graph")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lab-timing", help="use one imported --execution lab profile")
    mode.add_argument("--residency", action="store_true", help="also check selected-route wave estimates")
    for name in ("--selected", "--routes"):
        parser.add_argument(name, required=True, action="extend", nargs="+", metavar="CSV")
    parser.add_argument("--shapes")
    parser.add_argument("--points")
    parser.add_argument("--details", action="store_true", help="include per-case predictions and measurements")
    args = parser.parse_args()
    try:
        pci, device, selected, measured, protocols = measurements(args)

        def report(cases, mode):
            answers = predict(args.analyzer, mode, pci, cases, device,
                              lab_timing=args.lab_timing, residency=args.residency)
            return score(cases, measured, answers, args.details, residency=args.residency)

        if args.launch == "recorded":
            groups = {}
            for case, route in selected.items():
                groups.setdefault(protocols[case], {})[case] = route
            result = {"cases": len(selected), "by_protocol": {
                kind: report(cases, "graph" if kind == "graph" else "stream")
                for kind, cases in groups.items()}}
        else:
            result = report(selected, args.launch)
        if args.lab_timing:
            result["timing_source"] = "lab"
        result.update(pci_id=f"0x{pci:04x}", launch=args.launch, passes=len(args.selected))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, csv.Error) as e:
        sys.exit(f"check_execution_prices: {e}")


if __name__ == "__main__":
    main()
