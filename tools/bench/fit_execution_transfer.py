#!/usr/bin/env python3
"""Refit the execution forecast from lab timings and a matching host analyzer."""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data/execution/transfer.csv"
HEADER = "pci_id format epilogue n k policy launch tokens selected measured_ns".split()
FAMILIES = ("rmma", "r8", "w4a8", "ggml_mmq", "ggml_vec")
DIM = 42


def measurements(src):
    reader = csv.DictReader(src, strict=True)
    if reader.fieldnames != HEADER:
        raise ValueError(f"expected CSV header {','.join(HEADER)}")
    batches = {"graph": [], "stream": []}
    seen = set()
    for r in reader:
        try:
            if None in r or any(not v or v != v.strip() for v in r.values()):
                raise ValueError("malformed or incomplete row")
            pci, n, k = int(r["pci_id"], 0), int(r["n"]), int(r["k"])
            fmt, ep, policy, launch = (r[f] for f in ("format", "epilogue", "policy", "launch"))
            if not 0 < pci <= 0xffff or min(n, k) <= 0:
                raise ValueError("invalid PCI id or dimensions")
            if (launch not in batches or policy not in ("a8", "a16")
                    or ep not in ("store", "add", "swiglu")):
                raise ValueError("invalid launch, policy or epilogue")
            key = (pci, fmt, ep, n, k, policy, launch)
            if key in seen:
                raise ValueError(f"duplicate matrix {key}")
            seen.add(key)
            widths = set()
            columns = [r[f].split("|") for f in ("tokens", "selected", "measured_ns")]
            for tokens, route, ns in zip(*columns, strict=True):
                t, measured = int(tokens), float(ns)
                if t in widths or t <= 0 or not route or route != route.strip():
                    raise ValueError("duplicate or invalid token count or route")
                if not math.isfinite(measured) or measured <= 0:
                    raise ValueError("invalid measured_ns")
                widths.add(t)
                query = dict(pci_id=pci, format=fmt, epilogue=ep, n=n, k=k, policy=policy,
                             tokens=t, finite_launch=True)
                batches[launch].append((query, route, measured))
        except ValueError as exc:
            raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
    if not seen:
        raise ValueError("empty training set")
    return batches


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def analyzers(overrides):
    """Some schedules (e.g. CTA clusters) exist only in the matching build."""
    registry = Path(__file__).resolve().parents[2] / "src/core/data/gpu_facts.json"
    boards = json.loads(registry.read_text(encoding="utf-8"))["gpus"]
    result = {}
    for spec in overrides:
        cc, sep, binary = spec.partition("=")
        ids = {int(b["id"], 16) for b in boards if str(b["cc"]) == cc}
        if not sep or not binary or not ids or ids.intersection(result):
            raise ValueError(f"invalid or duplicate analyzer override {spec!r}")
        result.update(dict.fromkeys(ids, binary))
    return result


def observations(analyzer, batches, overrides=None):
    groups = {f: [] for f in FAMILIES}
    boards = {f: set() for f in FAMILIES}
    skipped = 0
    jobs = {}
    for launch, batch in batches.items():
        for case in batch:
            binary = (overrides or {}).get(case[0]["pci_id"], analyzer)
            jobs.setdefault((launch, binary), []).append(case)
    for (launch, binary), cases in jobs.items():
        cmd = [binary, "route-analyzer", "--execution", "--launch", launch]
        body = "".join(json.dumps(q) + "\n" for q, _, _ in cases)
        run = subprocess.run(cmd, input=body, stdout=subprocess.PIPE, text=True, check=True)
        answers = run.stdout.splitlines()
        if len(answers) != len(cases):
            raise ValueError(f"{launch}: expected {len(cases)} answers, got {len(answers)}")
        for (q, selected, measured), line in zip(cases, answers):
            a = json.loads(line)
            if (not isinstance(a, dict) or a.get("launch") != launch
                    or a.get("route_policy") != "evidence" or a.get("executed") != selected):
                raise ValueError(f"{q}: expected {launch}, evidence and executed route {selected}")
            price, base = a.get("ns"), a.get("finite_launch_ns")
            if not finite(price) or price <= 0 or type(base) is not int or base <= 0:
                raise ValueError(f"{q}: missing or invalid execution or finite launch price")
            if "transfer" not in a:
                skipped += 1
                continue
            transfer = a["transfer"]
            if not isinstance(transfer, dict) or transfer.get("family") not in FAMILIES:
                raise ValueError(f"{q}: invalid transfer family")
            family, x = transfer["family"], transfer.get("inputs")
            if not isinstance(x, list) or len(x) != DIM or not all(map(finite, x)):
                raise ValueError(f"{q}: expected {DIM} finite transfer inputs")
            boards[family].add(q["pci_id"])
            groups[family].append((x, math.log(measured / base)))
    print(f"Skipped {skipped} observations without transfer inputs.", file=sys.stderr)
    for family, ids in boards.items():
        if len(ids) < 2:
            raise ValueError(f"{family}: need at least two distinct PCI ids")
    return groups


def solve(a, b):
    """Solve the positive definite ridge system in place using Cholesky factorization."""
    for i, row in enumerate(a):
        for j in range(i + 1):
            v = row[j] - math.fsum(row[k] * a[j][k] for k in range(j))
            row[j] = math.sqrt(v) if i == j else v / a[j][j]
        b[i] = (b[i] - math.fsum(row[j] * b[j] for j in range(i))) / row[i]
    for i in reversed(range(DIM)):
        b[i] = (b[i] - math.fsum(a[j][i] * b[j] for j in range(i + 1, DIM))) / a[i][i]
    if not all(map(math.isfinite, b)):
        raise ValueError("nonfinite ridge coefficients")
    return b


def fit(samples):
    """Eight reweighted least-squares steps, penalizing all terms including the intercept."""
    rows = [([(i, v) for i, v in enumerate(x) if v], y) for x, y in samples]
    beta = [0.] * DIM
    for _ in range(8):
        a = [[0.] * DIM for _ in range(DIM)]
        b = [0.] * DIM
        for i in range(DIM):
            a[i][i] = 3.0
        for x, y in rows:
            residual = y - math.fsum(v * beta[i] for i, v in x)
            weight = min(1., .1 / (1e-7 + abs(residual)))
            for i, u in x:
                wu = weight * u
                b[i] += wu * y
                for j, v in x:
                    if j > i:
                        break
                    a[i][j] += wu * v
        beta = solve(a, b)
    return beta


def header(groups):
    namespace = "ninferno::ops::route_analyzer::transfer"
    lines = ["// Generated from lab measurements. Regenerate by redirecting stdout to this header.",
             "// tools/bench/fit_execution_transfer.py --analyzer HOST89 --for-cc 86=HOST86 --for-cc 120=HOST120A",
             "#pragma once", "", "#include <array>", "", f"namespace {namespace} {{",
             "// clang-format off"]
    for family in FAMILIES:
        samples = groups[family]
        values = [f"{round(v, 8) or 0.:.8f}," for v in fit(samples)]
        lines += [f"// {len(samples)} samples",
                  f"inline constexpr std::array<double, {DIM}> {family} = {{"]
        for i in range(0, DIM, 6):
            lines.append("    " + " ".join(values[i:i + 6]))
        lines += ["};", ""]
    lines += ["// clang-format on", f"}} // namespace {namespace}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyzer", required=True, help="host route analyzer or ninferno-serve")
    parser.add_argument("--for-cc", action="append", default=[], metavar="CC=PATH",
                        help="use a matching analyzer build for this compute capability")
    parser.add_argument("--data", type=Path, default=DATA,
                        help="training CSV (default: %(default)s)")
    args = parser.parse_args()
    try:
        with args.data.open(encoding="utf-8-sig", newline="") as src:
            batches = measurements(src)
        print(header(observations(args.analyzer, batches, analyzers(args.for_cc))))
    except (OSError, ValueError, ArithmeticError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
