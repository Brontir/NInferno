#!/usr/bin/env python3
"""Rank missed projections by lost time in one model's measured mix of round widths.

--calls writes JSONL for route_race.py --fit-races --round. Otherwise replay the
given host's current Relative policy against one board's round archives. The
analyzer gets only the original calls. Times enter only the offline comparison.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys

import relative_board
import relative_census
import route_race


def profile(path, model):
    """Project only observed widths. A shape with no profile has no known frequency."""
    census = relative_census.read(path)
    shares = relative_census.read_widths(path)
    weights, unknown = {}, []
    for shape, models in census.items():
        if model not in models:
            continue
        layers = models[model]
        if type(layers) is not int or layers <= 0:
            raise ValueError(f"{shape}: invalid layer count")
        widths = shares.get(shape, {}).get(model)
        if not widths:
            unknown.append(dict(zip(relative_census.SHAPE, shape), layers=layers))
            continue
        for width, share in widths.items():
            tokens = int(width)
            if (tokens < 1 or str(tokens) != width or type(share) not in (int, float)
                    or not 0 <= share <= 1):
                raise ValueError(f"{shape}: invalid width or share")
            if share:
                weights[(*shape, tokens)] = layers * share
        # The census writer rounds each share to four places.
        if abs(math.fsum(widths.values()) - 1) > .00005 * len(widths) + 1e-9:
            raise ValueError(f"{shape}: width shares do not sum to one")
    if not weights and not unknown:
        raise ValueError(f"no shapes for model {model!r}")
    return weights, unknown


def query(key):
    return dict(zip(route_race.KEYS, key))


def archives(paths, pci):
    measured = {}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                q = row["query"]
                key = tuple(q[k] for k in route_race.KEYS)
                if q != dict(query(key), pci_id=pci) or row["protocol"] != "round":
                    raise ValueError(f"{key}: expected this PCI device and a round race")
                if key in measured:
                    raise ValueError(f"{key}: duplicate race")
                measured[key] = row
    if not measured:
        raise ValueError("empty race archive")
    relative_board.one_board(list(measured.values()))
    return measured


def native(host, pci, keys, identity):
    """Replay the same calls with the build that supplies the candidate menu."""
    answers = {}
    for i in range(0, len(keys), 128):
        batch = keys[i:i + 128]
        body = "".join(json.dumps(dict(query(k), pci_id=pci, relative=True,
                                       features_for=[], fit_candidates=True)) + "\n" for k in batch)
        reply = subprocess.run([host, "route-analyzer", "--execution", "--launch", "graph"],
                               input=body, text=True, stdout=subprocess.PIPE, check=True)
        for key, line in zip(batch, reply.stdout.splitlines(), strict=True):
            result = json.loads(line)
            if (result.get("launch") != "graph" or result.get("relative_fit") != "active"
                    or not result.get("executed")):
                raise ValueError(f"{key}: expected a graph decision with an active relative fit")
            if route_race.fit_identity(result["fit_arch"], result["fit_kernel_sha256"]) != identity:
                raise ValueError(f"{key}: host and timing archive use different kernel builds")
            answers[key] = result
    return answers


def gap(key, race, answer):
    if key[-1] > route_race.MAX_TOKENS:
        return "out_of_range"
    if answer is not None:
        menu = answer["fit_candidates"]
        if menu == [] and answer.get("relative_abstain") == "profile":
            return "no_menu"
        if not 2 <= len(menu) <= 256 or len(set(menu)) != len(menu):
            raise ValueError(f"{key}: expected 2 to 256 distinct native fit candidates")
    if race is None:
        return "unmeasured"
    times = race["times_us"]
    if (not times or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0
                         for t in times.values()) or not set(race["unstable"]) <= times.keys()):
        raise ValueError(f"{key}: invalid measured times or unstable routes")
    if answer["executed"] not in times:
        return "untimed_choice"
    if not set(answer.get("duel", [])) <= times.keys():
        return "untimed_duel"
    if set(answer["fit_candidates"]) != times.keys():
        return "incomplete_menu"
    return None


def totals(rows):
    if not rows:
        return dict(pairs=0, weight=0, regret_pct=None, within_3pct=None, menu_regret_pct=None)
    weight = sum(r["weight"] for r in rows)
    best = sum(r["weight"] * r["best_us"] for r in rows)
    close = sum(r["weight"] for r in rows if r["chosen_us"] <= 1.03 * r["best_us"])
    return dict(pairs=len(rows), weight=weight, within_3pct=100 * close / weight,
                regret_pct=100 * sum(r["loss_us"] for r in rows) / best,
                menu_regret_pct=100 * sum(r["outside_us"] for r in rows) / best)


def summarize(weights, measured, answers):
    ranked, missing = [], []
    for key, weight in weights.items():
        race, answer = measured.get(key), answers.get(key)
        reason = gap(key, race, answer)
        if reason:
            missing.append(dict(query(key), weight=weight, reason=reason))
            continue
        times = race["times_us"]
        chosen = answer["executed"]
        winner = min(times, key=times.get)
        static = min(times[name] for name in [chosen, *answer.get("duel", [])])
        ranked.append(dict(query(key), weight=weight, chosen=chosen, best=winner,
                           chosen_us=times[chosen], best_us=times[winner],
                           unstable=race["unstable"],
                           loss_us=weight * (times[chosen] - times[winner]),
                           inside_us=weight * (times[chosen] - static),
                           outside_us=weight * (static - times[winner])))
    ranked.sort(key=lambda r: r["loss_us"], reverse=True)
    total = sum(weights.values())
    scored = totals(ranked)
    return dict(observed_pairs=len(weights), observed_weight=total,
                coverage_pct=100 * scored["weight"] / total if total else None,
                scored=scored, stable=totals([r for r in ranked if not r["unstable"]]),
                missing=missing, ranked=ranked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--census", type=Path, default=relative_census.CENSUS)
    parser.add_argument("--pci-id", type=lambda s: int(s, 0), required=True)
    parser.add_argument("--analyzer", type=Path)
    parser.add_argument("--missing-input", type=Path,
                        help="also export in-range calls absent from the archives to a new file")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calls", action="store_true")
    mode.add_argument("--races", type=Path, action="append")
    args = parser.parse_args()
    pci = args.pci_id
    if (not 1 <= pci <= 65535 or bool(args.races) != bool(args.analyzer)
            or args.calls and args.missing_input):
        parser.error("supply a PCI device id and either --calls or --races with --analyzer")
    weights, unknown = profile(args.census, args.model)
    if args.calls:
        keys = [k for k in weights if k[-1] <= route_race.MAX_TOKENS]
        print(f"{len(keys)} calls, {len(weights) - len(keys)} calls out of range, "
              f"{len(unknown)} shapes without shares", file=sys.stderr)
        if not keys:
            parser.error("no observed calls in range")
        for key in keys:
            print(json.dumps(dict(query(key), pci_id=pci)))
        return
    measured = archives(args.races, pci)
    first = next(iter(measured.values()))
    identity = route_race.fit_identity(first["arch"], first["fit_kernel_sha256"])
    keys = [k for k in weights if k[-1] <= route_race.MAX_TOKENS]
    answers = native(args.analyzer.resolve(), pci, keys, identity)
    report = summarize(weights, measured, answers)
    if args.missing_input:
        with args.missing_input.open("x", encoding="utf-8", newline="\n") as file:
            for row in report["missing"]:
                if row["reason"] == "unmeasured":
                    call = {name: row[name] for name in route_race.KEYS}
                    print(json.dumps(dict(call, pci_id=pci)), file=file)
    print(json.dumps(dict(report, model=args.model, pci_id=pci, arch=identity[0],
                          fit_kernel_sha256=identity[1], unknown_shapes=unknown),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
