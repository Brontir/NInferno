"""Offline screen and paired confirmation on the target GPU. No donor archive."""
from __future__ import annotations

import math
import random
from statistics import median
import tempfile
from pathlib import Path

import shapecheck as sc


def pair(lab, menus, seed):
    """Shuffle width-specific cases and group them by native tuner problem.

    Reverse both the problem order and each inner order on the second run.
    Each route must be observed exactly once per run.
    """
    rng = random.Random(seed)
    keys = sorted(menus)
    rng.shuffle(keys)
    lines = []
    for key in keys:
        choices = list(menus[key])
        sc.check(choices and len(choices) == len(set(choices)), 'bad candidate list')
        rng.shuffle(choices)
        lines.extend((*key, name) for name in choices)
    lines = sc.grouped_measurements(lines)
    values = []
    for i, plan in enumerate((lines, lines[::-1])):
        result = lab.run(f'pair-{seed}-{i}', plan, menus)
        sc.check(result.keys() == menus.keys() and
                 all(set(result[k]) == set(names) for k, names in menus.items()),
                 'incomplete timing pass')
        values.append(result)
    return {k: {name: [p[k][name] for p in values] for name in names}
            for k, names in menus.items()}


def scores(times):
    """Location of typical relative log latency, insensitive to common speed shifts."""
    sc.check(bool(times), 'empty timing set')
    passes = list(zip(*times.values(), strict=True))
    sc.check(len(passes) in (2, 4) and all(math.isfinite(x) and x > 0
             for p in passes for x in p), 'expected two or four valid passes')
    centers = [median(map(math.log, p)) for p in passes]
    return {name: median(math.log(x) - c for x, c in zip(values, centers, strict=True))
            for name, values in times.items()}


def confirmation_radius(first):
    """Return the paired log-time noise radius for a two-pass comparison."""
    jitter = [math.log(a/b) for a, b in first.values()]
    center = median(jitter)
    return max(math.log(1.02), 3 * median(abs(x-center) for x in jitter))


def advance(first):
    """Retain the two leaders plus all routes close to the observed noise floor."""
    score = scores(first)
    ordered = sorted(first, key=lambda n: (score[n], n))
    radius = confirmation_radius(first)
    return [n for i, n in enumerate(ordered)
            if i < 2 or score[n] - score[ordered[0]] <= radius]


def decide(first, second):
    finalists = advance(first)
    sc.check(set(second) == set(finalists), 'finalists changed')
    merged = {n: [*first[n], *second[n]] for n in finalists}
    score = scores(merged)
    return min(finalists, key=lambda n: (score[n], n))


def calibrate(exe, board, rows):
    """Mutate already admitted rows. All decisions precede any validation."""
    menus = {k: row['legal'] for k, row in rows.items()}
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work).resolve()
        lab = sc.Lab(exe, folder, folder, board)
        first = pair(lab, menus, 918173)
        finalists = {k: advance(t) for k, t in first.items()}
        second = pair(lab, finalists, 252317)
        for k, row in rows.items():
            row.update(times=first[k], confirmation=second[k], protocol=lab.protocols[k],
                       winner=decide(first[k], second[k]))


def probe_list(row):
    """Cover both the existing prior and every schedule missing from the prior."""
    legal, count = row['legal'], row['scored_count']
    sc.check(0 <= count <= len(legal) and row['evidence'] in legal, 'invalid menu')
    ranked = legal[:count]
    anchors = ranked[:1] + [row['evidence']]
    return list(dict.fromkeys(list(dict.fromkeys(anchors + ranked))[:5] + legal[count:]))


def stable_choice(row, prices):
    """End early only for an unambiguous head decision in both directions."""
    sc.check(set(prices) == set(probe_list(row)), 'incomplete probes')
    scores(prices)  # validate all durations, including slower probes
    if row['scored_count'] == 0 or len(prices) < 2:
        return None
    head = row['legal'][:min(2, row['scored_count'])]
    winners = []
    for i in [0, 1]:
        a, b = sorted(prices, key=lambda n: prices[n][i])[:2]
        if a not in head or prices[b][i] < 1.01 * prices[a][i]:
            return None
        winners.append(a)
    if winners[0] != winners[1]:
        return None
    shifts = [math.log(a/b) for a, b in prices.values()]
    center = median(shifts)
    return winners[0] if all(abs(x-center) <= math.log(1.03) for x in shifts) else None


def protected_finalists(first):
    # A single slow observation can exclude the true leader despite a small
    # across-route dispersion. Keep both individual pass winners for a recheck.
    leaders = [min(first, key=lambda n: (first[n][i], n)) for i in (0, 1)]
    return list(dict.fromkeys(advance(first) + leaders))


def confirm_choice(first, second):
    keep = protected_finalists(first)
    sc.check(set(second) == set(keep), 'finalists changed')
    score = scores({n: [*first[n], *second[n]] for n in keep})
    return min(keep, key=lambda n: (score[n], n))


def adaptive(exe, board, rows):
    """Escalate doubtful projections only. Never mix partial and full sweep prices."""
    planned = {k: probe_list(row) for k, row in rows.items()}
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work).resolve()
        lab = sc.Lab(exe, folder, folder, board)
        initial = pair(lab, planned, 710447)
        pending = {}
        complete = {}
        for k, row in rows.items():
            winner = stable_choice(row, initial[k])
            row.update(probes=initial[k], protocol=lab.protocols[k])
            if winner is not None:
                row.update(stage='stable', winner=winner)
            elif set(planned[k]) == set(row['legal']):
                complete[k] = initial[k]
            else:
                pending[k] = row['legal']
        if pending:
            complete.update(pair(lab, pending, 918173))
        if complete:
            finalists = {k: protected_finalists(t) for k, t in complete.items()}
            final = pair(lab, finalists, 252317)
            for k, first in complete.items():
                rows[k].update(stage='expanded' if k in pending else 'confirmed',
                               times=first, confirmation=final[k],
                               winner=confirm_choice(first, final[k]))
