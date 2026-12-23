"""Replay the last server_start's generic selector keys as route-analyzer --execution JSONL.

These are distinct warm-up problems and selector answers, without call counts or timings.
The audit verifies only the requested schedule recorded in decision.routes. A host analyzer
can lack the shipped dense tuner used in production. The executed route and timing are
predictions for aligned inputs, default weight layout and ample workspace. The log does
not verify that a kernel launched.
"""
import argparse
import json
import math
import re
import subprocess
import sys

if __package__:
    from .check_execution_prices import forecast_fields
    from .release_policy import release_route_policy
else:
    from check_execution_prices import forecast_fields
    from release_policy import release_route_policy


POLICIES = {"a16only": "a16", "allowa8": "a8", "allowa4": "a4"}
# --execution cannot express arbitrary layouts or view offsets. Keep only the converter's
# default (core/weight_view.cpp) and use canonical names outside the ranker's vocabulary.
LAYOUTS = {
    "ggml_blocks_v1": "q4k q5k",
    "ggml_planes_v1": ("q2k q3k q6k q40 q41 q50 q51 iq1s iq1m iq2s iq2xs iq2xxs "
                       "iq3s iq3xxs iq4nl iq4xs tq10 tq20 q10 q20"),
    "row_split_k128_v1": "q4 q5 q6 q8 q3g64 q3g128",
    "contiguous_le_v1": "bf16",
    "row_scale_v1": "fp8 fp8r32",
    "block_scale_128x128_f32_v1": "fp8b128",
    "block_scale_k16_m128x4_v1": "nvfp4",
    "block_scale_k32_e8m0_v1": "mxfp4",
    "row_group_zp_v1": "u4zp u4zp32 u4zp64",
}
CANONICAL = {
    "tq10": "ggml_tq1_0", "tq20": "ggml_tq2_0", "q10": "ggml_q1_0", "q20": "ggml_q2_0",
    "u4zp": "u4_g128_zp_fp16", "u4zp32": "u4_g32_zp_fp16", "u4zp64": "u4_g64_zp_fp16",
    "q3g64": "q3_g64_fp16", "q3g128": "q3_g128_fp16", "fp8b128": "fp8_e4m3fn_b128_f32",
}


def last_start(path, pci):
    start = None
    with open(path, encoding="utf-8") as log:
        for i, line in enumerate(log, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{i}: expected a request log object")
            if record.get("event") == "server_start":
                start = record
    decision = start.get("decision") if start else None
    if not isinstance(decision, dict) or not isinstance(decision.get("routes"), str):
        raise ValueError("no decision.routes in last server_start")
    canonical = decision.get("canonical")
    if not isinstance(canonical, str):
        raise ValueError("missing decision.canonical")
    facts = {}
    for line in canonical.splitlines():
        key, sep, value = line.partition("\t")
        if not sep or key in facts:
            raise ValueError(f"malformed or duplicate canonical field: {key}")
        facts[key] = value
    if not 0 < pci <= 0xffff or facts.get("facts.pci_device_id") != str(pci):
        raise ValueError("PCI id missing or different from the recorded board")
    if (facts.get("options.maintainer.route_policy") != release_route_policy()
            or "taint.maintainer" in facts or "taint.user_tune_cache" in facts):
        raise ValueError("expected the release's route policy without routing overrides")
    if "facts.global_bytes" in facts and not 0 <= int(facts["facts.global_bytes"]) < 2**64:
        raise ValueError("invalid recorded device memory")
    return decision["routes"], facts


def projection(key):
    match = re.fullmatch(r"routes\.(\w+) (\w+) (store|add|swiglu) (\d+)x(\d+) of (\d+) (\w+) speed", key)
    if not match:
        raise ValueError(f"unsupported route key, profile or plane offsets: {key}")
    fmt, policy, ep, n, k, parent, layout = match.groups()
    if policy not in POLICIES or fmt not in LAYOUTS.get(layout, "").split():
        raise ValueError(f"unsupported policy, format or non-default layout: {key}")
    n, k, parent = int(n), int(k), int(parent)
    stored = n * (2 if ep == "swiglu" else 1)
    if min(n, k) < 1 or max(n, k) > 2**24 or not stored <= parent <= 2**25:
        raise ValueError(f"invalid dimensions or parent rows: {key}")
    return dict(format=CANONICAL.get(fmt, fmt), policy=POLICIES[policy], epilogue=ep,
                n=n, k=k, parent_rows=parent)


def runs(text):
    routes = {}
    for band in text.split(", "):
        match = re.fullmatch(r"(\d+)-(\d+) ([\w.-]+)", band)
        if not match:
            raise ValueError(f"malformed width range: {band}")
        lo, hi, name = match.groups()
        lo, hi = int(lo), int(hi)
        if not 1 <= lo <= hi <= 16 or lo <= max(routes, default=0):
            raise ValueError(f"invalid or overlapping width range: {band}")
        routes.update(dict.fromkeys(range(lo, hi + 1), name))
    return routes


def recorded(text, lanes, widths):
    parts = text.split("; ")
    chunk = re.fullmatch(r"prefill (\d+) ([\w.-]+)", parts[-1])
    if len(parts) < 2 or not chunk or not 1 <= int(chunk[1]) <= 2**24:
        raise ValueError("missing or malformed recorded prefill chunk")
    default = runs(parts[0])
    overrides = {}
    for part in parts[1:-1]:
        match = re.fullmatch(r"(one lane|several lanes) (.+)", part)
        if not match or match[1] in overrides:
            raise ValueError(f"invalid lane clause: {part}")
        overrides[match[1]] = runs(match[2])
    if not widths:
        return [(int(chunk[1]), chunk[2])]
    scope = "one lane" if lanes == 1 else "several lanes" if lanes > 1 else ""
    selected = overrides.get(scope, default)
    if any(t not in selected for t in widths):
        raise ValueError(f"requested width outside recorded ranges for {lanes} lanes")
    return [(t, selected[t]) for t in widths]


def cases_for(args):
    widths = [] if args.prefill else [int(t) for t in args.tokens.split(",")]
    lanes = (0 if args.prefill else 1) if args.lanes is None else args.lanes
    if (len(set(widths)) != len(widths) or not 0 <= lanes <= 8
            or (args.prefill and lanes) or any(t < max(1, lanes) for t in widths)):
        raise ValueError("expected distinct positive widths and compatible lanes (0 for prefill)")
    text, facts = last_start(args.log, args.pci_id)
    cases, keys = [], set()
    count = None
    for line in text.splitlines():
        key, sep, value = line.partition("\t")
        if not sep or key in keys:
            raise ValueError(f"malformed or duplicate route key: {key}")
        keys.add(key)
        if key == "routes.problems":
            if not value.isdecimal() or int(value) == 0:
                raise ValueError("missing warm-up problems or invalid count")
            count = int(value)
            continue
        base = projection(key)
        for tokens, expected in recorded(value, lanes, widths):
            if expected == "none":
                raise ValueError(f"no recorded selector answer for {key} at T={tokens}")
            query = dict(base, pci_id=args.pci_id, tokens=tokens, lanes=lanes, prefill=args.prefill)
            # The host tool answers a row under evidence unless it asks for the ranking.
            if facts["options.maintainer.route_policy"] == "relative":
                query["relative"] = True
            if "facts.global_bytes" in facts:
                query["global_bytes"] = int(facts["facts.global_bytes"])
            if args.finite_launch:
                query["finite_launch"] = True
            cases.append((query, expected))
    if not cases or count != len(keys) - 1:
        raise ValueError("missing or inconsistent routes.problems")
    return cases, facts


def audit(cases, facts, answers, launch):
    if len(answers) != len(cases):
        raise ValueError(f"expected {len(cases)} analyzer answers, got {len(answers)}")
    rows = []
    for (query, expected), a in zip(cases, answers):
        if not isinstance(a, dict) or "error" in a:
            raise ValueError(f"invalid analyzer answer: {a}")
        if (a.get("launch") != launch or not a.get("chip") or a["chip"] != facts.get("facts.chip")
                or str(a.get("sms")) != facts.get("facts.sms") or a.get("chip_from_pci") is not True):
            raise ValueError("analyzer launch or board differs from the requested replay")
        asked, executed = a.get("asked"), a.get("executed")
        ns, source = a.get("ns"), a.get("source")
        if (source not in ("analyzer", "selector", "unavailable") or "ns" not in a
                or (source == "unavailable") != (ns is None)
                or any(r is not None and (not isinstance(r, str) or not r) for r in (asked, executed))
                or (ns is not None and (type(ns) not in (int, float) or not math.isfinite(ns)
                                        or ns <= 0 or not asked or not executed))
                or (asked and a.get("route_policy")
                    != facts["options.maintainer.route_policy"])):
            raise ValueError(f"inconsistent analyzer answer for {query}")
        row = dict(query=query, recorded=expected, asked=asked, executed=executed, ns=ns,
                   source=source, mismatch=expected != asked, reason=a.get("reason"),
                   demotion=a.get("demotion"))
        row.update(forecast_fields(a, query.get("finite_launch", False)))
        rows.append(row)
    return dict(launch=launch, cases=len(rows), route_mismatches=sum(r["mismatch"] for r in rows),
                missing_prices=sum(r["ns"] is None for r in rows),
                demotions=sum(r["asked"] != r["executed"] or r["demotion"] not in (None, "none")
                              for r in rows), rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="server --request-log-jsonl file")
    parser.add_argument("--pci-id", type=lambda s: int(s, 0), required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--tokens", help="comma-separated recorded decode or verify widths")
    phase.add_argument("--prefill", action="store_true", help="use the recorded prefill chunk")
    parser.add_argument("--lanes", type=int, help="round batch, default 1 for decode, 0 for prefill")
    parser.add_argument("--finite-launch", action="store_true",
                        help="include the finite-grid price and the forecast with its method")
    parser.add_argument("--analyzer", help="audit with the host analyzer or ninferno-serve")
    parser.add_argument("--launch", choices=("graph", "stream"), default="graph",
                        help="analyzer timing model for the audit (default graph)")
    args = parser.parse_args(argv)
    try:
        cases, facts = cases_for(args)
        data = "".join(json.dumps(q) + "\n" for q, _ in cases)
        if not args.analyzer:
            sys.stdout.write(data)
            return 0
        cmd = [args.analyzer, "route-analyzer", "--execution", "--launch", args.launch]
        run = subprocess.run(cmd, input=data, text=True, stdout=subprocess.PIPE)
        if run.returncode:
            raise ValueError(f"analyzer exited {run.returncode}: {run.stdout[:300]}")
        result = audit(cases, facts, [json.loads(s) for s in run.stdout.splitlines()], args.launch)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(any(result[k] for k in ("route_mismatches", "missing_prices", "demotions")))
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
