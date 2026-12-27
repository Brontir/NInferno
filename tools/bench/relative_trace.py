#!/usr/bin/env python3
"""Rank missed projections by lost time in one model's measured mix of round widths.

--calls writes JSONL for route_race.py --fit-races --round. Otherwise replay the
given host's current Relative policy against one board's round archives. The
analyzer gets only the original calls. Times enter only the offline comparison.
--control-races prices the same host decisions in a second round context.
--capture adds the routes of replayed graphs, priced by the same isolated races.
--compare adds a second set of loads and compares only their common scored mass.
"""
import argparse
from collections import Counter, defaultdict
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
    contexts = set()
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                q = row["query"]
                key = tuple(q[k] for k in route_race.KEYS)
                if (q != dict(query(key), pci_id=pci) or type(q["pci_id"]) is not int
                        or row["protocol"] != "round"):
                    raise ValueError(f"{key}: expected this PCI device and a round race")
                if not isinstance(row.get("device"), str) or not row["device"].strip():
                    raise ValueError(f"{key}: missing GPU identity")
                route_race.fit_identity(row["arch"], row["fit_kernel_sha256"])
                before = row.get("round_before_bytes")
                if "round_before_bytes" in row and (
                        type(before) is not int or not 0 <= before < 2**64):
                    raise ValueError(f"{key}: expected uint64 round_before_bytes")
                contexts.add(before)
                if len(contexts) > 1:
                    raise ValueError("mixed round_before_bytes in one set of races")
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


def gap(key, race, answer, *, captured=False):
    if key[-1] > route_race.MAX_TOKENS:
        return "out_of_range"
    if answer is not None:
        menu = answer["fit_candidates"]
        if menu == [] and answer.get("relative_abstain") == "profile":
            return "no_menu"
        if (not isinstance(menu, list) or not 2 <= len(menu) <= 256
                or not all(map(route_race.token, menu)) or len(set(menu)) != len(menu)):
            raise ValueError(f"{key}: expected 2 to 256 distinct native fit candidates")
    if race is None:
        return "unmeasured"
    times, unstable = race.get("times_us"), race.get("unstable")
    if (not isinstance(times, dict) or not times
            or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0
                   for t in times.values())
            or not isinstance(unstable, (list, tuple))
            or any(not isinstance(name, str) or name not in times for name in unstable)):
        raise ValueError(f"{key}: invalid measured times or unstable routes")
    if not captured and answer["executed"] not in times:
        return "untimed_choice"
    if not captured and not set(answer.get("duel", [])) <= times.keys():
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


def replayed(projections, graphs):
    """One load. Graph IDs only mean something within this pair of files."""
    replays = Counter()
    for line in graphs.read_text(encoding="utf-8").splitlines():
        stamp, graph = map(int, line.split())
        if stamp <= 0 or graph <= 0:
            raise ValueError(f"{graphs}: invalid replay")
        replays[graph] += 1
    if not replays:
        raise ValueError(f"{graphs}: no replays")

    # The writer records distinct launches, not their multiplicity within the graph.
    # A fused pair's two records name its halves, neither timed as a pair by the races.
    launches = defaultdict(set)
    for line in projections.read_text(encoding="utf-8").splitlines():
        if not line.startswith("capture."):
            continue
        op, route, t, n, k = line.split()
        if ".generic." not in op or ".decode." not in op:
            continue
        tag = op.removesuffix(".table")
        match = relative_census.RECORD.fullmatch(tag.removesuffix(".pair"))
        if not match:
            raise ValueError(f"{projections}: invalid generic decode record {line}")
        capture, fmt, policy, epilogue = match.groups()
        graph = int(capture)
        key = fmt, policy, epilogue, int(n), int(k), int(t)
        lanes = int(tag.removesuffix(".pair").rsplit(".l", 1)[1])
        if min(graph, *key[-3:]) < 1:
            raise ValueError(f"{projections}: invalid capture or shape {line}")
        if graph in replays:
            launches[graph, key].add((lanes, route, tag.endswith(".pair")))

    used = {graph for graph, _ in launches}
    info = dict(replays=replays.total(),
                without_generic=sum(n for g, n in replays.items() if g not in used))
    counts = Counter()
    for (graph, key), choices in launches.items():
        lanes, route, paired = next(iter(choices))
        reason = None
        if len(choices) > 1:
            reason = "ambiguous_capture"
            if len({l for l, _, _ in choices}) > 1:
                lanes = None
        elif paired:
            reason = "paired_launch"
        elif not 1 <= lanes <= key[-1]:
            reason = "unknown_lanes"
        counts[key, lanes, route if not reason else None, reason] += replays[graph]
    return counts, info


def timing_totals(rows):
    weight = math.fsum(r["weight"] for r in rows)
    best = math.fsum(r["weight"] * r["best_us"] for r in rows)
    chosen = math.fsum(r["weight"] * r["chosen_us"] for r in rows)
    close = math.fsum(r["weight"] for r in rows if r["chosen_us"] <= 1.03 * r["best_us"])
    return dict(weight=weight, best_us=best, chosen_us=chosen,
                regret_pct=100 * (chosen - best) / best if best else None,
                within_3pct=100 * close / weight if weight else None)


def context_totals(rows, total):
    def side(name):
        points = [dict(r[name], weight=r["weight"]) for r in rows]

        def excess(time):
            if not points:
                return None
            return math.fsum(p["weight"] * (p[time] - p["best_us"]) for p in points)

        return dict(timing_totals(points), excess_us=excess("chosen_us"),
                    other_winner_excess_us=excess("other_winner_us"))

    weight = math.fsum(r["weight"] for r in rows)
    return dict(pairs=len(rows), weight=weight,
                coverage_pct=100 * weight / total if total else None,
                different_winners=sum(r["primary"]["best"] != r["control"]["best"] for r in rows),
                reversals_over_3pct=sum(r["reversal_over_3pct"] for r in rows),
                primary=side("primary"), control=side("control"))


def compare_contexts(weights, primary, control, answers):
    """Price a single host replay on complete menus common to two round contexts."""
    pairs, missing = [], []
    for key, weight in weights.items():
        a, b = primary.get(key), control.get(key)
        answer = answers.get(key)
        left, right = gap(key, a, answer), gap(key, b, answer)
        if left or right:
            missing.append(dict(query(key), weight=weight, primary=left, control=right))
            continue
        x, y = a["times_us"], b["times_us"]
        # Among exact ties take the cheapest transfer. A shared winner never looks like a flip.
        first = min(x, key=lambda route: (x[route], y[route], route))
        second = min(y, key=lambda route: (y[route], x[route], route))
        chosen = answer["executed"]
        pairs.append(dict(
            query(key), weight=weight, chosen=chosen,
            primary=dict(best=first, best_us=x[first], chosen_us=x[chosen],
                         other_winner_us=x[second], unstable=a["unstable"]),
            control=dict(best=second, best_us=y[second], chosen_us=y[chosen],
                         other_winner_us=y[first], unstable=b["unstable"]),
            reversal_over_3pct=x[second] > 1.03 * x[first] and y[first] > 1.03 * y[second]))
    stable = [r for r in pairs if not r["primary"]["unstable"] and not r["control"]["unstable"]]
    total = math.fsum(weights.values())
    return dict(primary_round_before_bytes=next(iter(primary.values())).get("round_before_bytes"),
                control_round_before_bytes=next(iter(control.values())).get("round_before_bytes"),
                observed_pairs=len(weights), observed_weight=total,
                scored=context_totals(pairs, total), stable=context_totals(stable, total),
                missing_weight=math.fsum(r["weight"] for r in missing),
                missing=missing, pairs=pairs)


def captured(loads, weights, measured, answers):
    """Split each *fixed* census weight across the observed loads, lanes and routes.

    As in relative_census.width_shares, a replay contributes 1 / replays in its load.
    Keep undecidable observations in that denominator. Never fill them from the host.
    """
    seen = defaultdict(list)
    metadata = []
    for load, paths in enumerate(loads, start=1):
        counts, info = replayed(*paths)
        metadata.append(dict(load=load, **info))
        for (key, lanes, route, reason), count in counts.items():
            seen[key].append((count / info["replays"], load, lanes, route, reason))
    ranked, missing = [], []
    for key, weight in weights.items():
        if key not in seen:
            missing.append(dict(query(key), weight=weight, reason="not_replayed"))
            continue
        race = measured.get(key)
        unavailable = gap(key, race, answers.get(key), captured=True)
        mass = math.fsum(item[0] for item in seen[key])
        for share, load, lanes, route, reason in seen[key]:
            row = dict(query(key), load=load, lanes=lanes, chosen=route,
                       weight=weight * share / mass)
            reason = reason or unavailable
            if not reason and route not in race["times_us"]:
                reason = "untimed_capture"
            if reason:
                missing.append(dict(row, reason=reason))
                continue
            times = race["times_us"]
            best = min(times, key=times.get)
            ranked.append(dict(row, best=best, chosen_us=times[route], best_us=times[best],
                               loss_us=row["weight"] * (times[route] - times[best]),
                               unstable=race["unstable"]))
    ranked.sort(key=lambda r: r["loss_us"], reverse=True)
    total = math.fsum(weights.values())
    scored = timing_totals(ranked)
    missing_by_reason = Counter()
    for row in missing:
        missing_by_reason[row["reason"]] += row["weight"]
    return dict(loads=metadata, observed_weight=total,
                coverage_pct=100 * scored["weight"] / total if total else None,
                scored=scored, stable=timing_totals([r for r in ranked if not r["unstable"]]),
                missing_weight=math.fsum(r["weight"] for r in missing),
                missing_by_reason=missing_by_reason, missing=missing,
                outside_profile=[query(key) for key in sorted(seen.keys() - weights.keys())],
                ranked=ranked)


def compare_captures(before, after):
    """Intersect scored mass by (load, shape, actual width, lanes), never by graph ID."""
    def cells(arm):
        out = defaultdict(list)
        for row in arm["ranked"]:
            out[tuple(row[k] for k in route_race.KEYS), row["load"], row["lanes"]].append(row)
        return out

    a, b = cells(before), cells(after)
    left, right, changes = [], [], []
    for cell in sorted(a.keys() & b.keys()):
        key, load, lanes = cell
        wa, wb = (math.fsum(row["weight"] for row in arm[cell]) for arm in (a, b))
        common = min(wa, wb)
        costs = []
        routes = []
        for rows, dest, mass in ((a[cell], left, wa), (b[cell], right, wb)):
            # Route frequencies within the cell are observations. Preserve that mix.
            dest.extend(dict(r, weight=common * r["weight"] / mass) for r in rows)
            costs.append(math.fsum(r["weight"] * r["chosen_us"] for r in rows) / mass)
            routes.append({r["chosen"]: r["weight"] / mass for r in rows})
        if routes[0].keys() != routes[1].keys() or any(
                not math.isclose(share, routes[1][name]) for name, share in routes[0].items()):
            changes.append(dict(query(key), load=load, lanes=lanes, weight=common,
                                before=routes[0], after=routes[1],
                                saved_us=common * (costs[0] - costs[1])))

    def totals_on_overlap(left, right):
        old, new = timing_totals(left), timing_totals(right)
        saved = old["chosen_us"] - new["chosen_us"]
        return dict(before=old, after=new, saved_us=saved if old["weight"] else None,
                    saved_pct=100 * saved / old["chosen_us"] if old["chosen_us"] else None)

    total = before["observed_weight"]
    scored = totals_on_overlap(left, right)
    common = scored["before"]["weight"]
    stable = totals_on_overlap([r for r in left if not r["unstable"]],
                               [r for r in right if not r["unstable"]])
    changes.sort(key=lambda r: abs(r["saved_us"]), reverse=True)
    return dict(weight=common, coverage_pct=100 * common / total if total else None,
                before_only_weight=max(0, before["scored"]["weight"] - common),
                after_only_weight=max(0, after["scored"]["weight"] - common),
                scored=scored, stable=stable, changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--census", type=Path, default=relative_census.CENSUS)
    parser.add_argument("--pci-id", type=lambda s: int(s, 0), required=True)
    parser.add_argument("--analyzer", type=Path)
    parser.add_argument("--control-races", type=Path, action="append", metavar="PATH",
                        help="second round context for the same host replay, repeat per archive")
    parser.add_argument("--capture", nargs=2, type=Path, action="append",
                        metavar=("PROJECTIONS", "GRAPHS"),
                        help="records of one run, repeat once per load in the reference arm")
    parser.add_argument("--compare", nargs=2, type=Path, action="append",
                        metavar=("PROJECTIONS", "GRAPHS"),
                        help="second arm, one pair for each --capture in matching load order")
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
    if (args.capture or args.compare) and not args.races:
        parser.error("--capture and --compare need --races and --analyzer")
    if args.control_races and not args.races:
        parser.error("--control-races needs --races and --analyzer")
    if args.compare and len(args.compare) != len(args.capture or []):
        parser.error("supply one --compare for each --capture in matching load order")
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
    if args.control_races:
        control = archives(args.control_races, pci)
        relative_board.one_board([first, next(iter(control.values()))])
    identity = route_race.fit_identity(first["arch"], first["fit_kernel_sha256"])
    keys = [k for k in weights if k[-1] <= route_race.MAX_TOKENS]
    answers = native(args.analyzer.resolve(), pci, keys, identity)
    report = summarize(weights, measured, answers)
    if args.control_races:
        report["contexts"] = compare_contexts(weights, measured, control, answers)
    if args.missing_input:
        with args.missing_input.open("x", encoding="utf-8", newline="\n") as file:
            for row in report["missing"]:
                if row["reason"] == "unmeasured":
                    call = {name: row[name] for name in route_race.KEYS}
                    print(json.dumps(dict(call, pci_id=pci)), file=file)
    if args.capture:
        before = captured(args.capture, weights, measured, answers)
        captures = dict(before=before)
        if args.compare:
            after = captured(args.compare, weights, measured, answers)
            captures.update(after=after, common=compare_captures(before, after))
        report = dict(host=report, captured=captures, timing="isolated_round_races")
    print(json.dumps(dict(report, model=args.model, pci_id=pci, arch=identity[0],
                          round_before_bytes=first.get("round_before_bytes"),
                          fit_kernel_sha256=identity[1], unknown_shapes=unknown),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
