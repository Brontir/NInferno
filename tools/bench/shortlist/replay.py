"""Replay the released projection and service measurements on a CPU.

Only trusted, completed profiles belong here. The lab records each GPU under a
local pseudonym. The archive omits prompt text and stores the lab's QA grades.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, mean, median

import prepare
import qualify
import race
from qualify import require


def timings(samples, menu, count):
    require(set(samples) == set(menu) and samples, 'incomplete timing menu')
    require(all(len(values) == count and all(type(x) in (float, int) and
                0 < x and math.isfinite(x) for x in values) for values in samples.values()),
            'invalid measurement or pass count')


def frozen_winner(row):
    menu = row['legal']
    require(menu and len(set(menu)) == len(menu) and menu == row['options'], 'invalid menu')
    require(row['relative'] == (menu[0] if row['scored_count'] else None), 'wrong ranked head')
    probes = race.probe_list(row)
    timings(row['probes'], probes, 2)
    first = {name: row['probes'][name] for name in probes}
    winner = race.stable_choice(row, first)
    if winner is not None:
        require(row['stage'] == 'stable' and 'times' not in row and 'confirmation' not in row,
                'unexpected continuation')
        return winner
    if len(menu) == len(probes):
        require(row['stage'] == 'confirmed' and first == row['times'], 'screen replaced')
    else:
        require(row['stage'] == 'expanded', 'missing full sweep')
    timings(row['times'], menu, 2)
    timings(row['confirmation'], race.protected_finalists(row['times']), 2)
    return race.confirm_choice(row['times'], row['confirmation'])


def margin_route(row, winner):
    """Gate the frozen winner using only its two calibration comparisons."""
    evidence = row['evidence']
    if winner == evidence:
        return evidence
    prices = row.get('times', row['probes'])
    radius = race.confirmation_radius(prices)
    gains = (math.log(base / pick) for base, pick in
             zip(prices[evidence], prices[winner], strict=True))
    return winner if all(gain > radius for gain in gains) else evidence


def field_panel(arm, qa_budget):
    # The generic validator permits other studies to use different request budgets.
    require(len(arm['answers']) == 16
            and all(t['max_tokens'] == 80 for t in arm['workload']['timed'])
            and all(t['max_tokens'] == qa_budget for t in arm['workload']['qa']),
            'wrong field panel size or request budget')


def projections(profile, decision, margin_audit=None, halves=None):
    cal = profile['cal']
    table = hashlib.sha256(prepare.table_bytes(cal)).hexdigest()
    width = decision['identity']['width']
    require(cal['schema'] in (prepare.SCHEMA, prepare.BOUND) and cal['search'] == 'adaptive'
            and cal['widths'] == [width] and cal['rows'], 'wrong calibration')
    require(table == cal['sha256'] == decision['table_sha256'], 'table digest mismatch')
    require(qualify.sha256_json([cal, decision['policy'], table]) == profile['seal'],
            'changed calibration or verdict')
    held = {tuple(r['key']): r['prices'] for r in profile['validation']}
    require(len(held) == len(profile['validation']) == len(cal['rows']), 'invalid validation count')
    samples = defaultdict(list)
    expected = {}
    for row in cal['rows']:
        key = tuple(row['key'])
        require(key[-1] == width and key in held, 'unknown or duplicate call')
        winner = frozen_winner(row)
        require(winner == row['winner'], 'recorded winner differs')
        if margin_audit is not None:
            margin = margin_route(row, winner)
        encoded = hashlib.sha256(prepare.encode(key)).hexdigest()
        expected[encoded] = dict(evidence=row['evidence'], shortlist=winner)
        values = held.pop(key)
        timings(values, row['legal'], 4)
        prices = {name: median(samples) for name, samples in values.items()}
        best = min(prices.values())
        if halves is not None:
            halves.append((row['evidence'], {name: (mean(passes[:2]), mean(passes[2:]))
                                             for name, passes in values.items()}))
        choices = expected[encoded].copy()
        choices['chosen'] = choices[decision['policy']]
        choices['ranked_or_evidence'] = row['evidence']
        if row['relative'] is not None:
            choices.update(ranked_head=row['relative'], ranked_evidence=row['evidence'],
                           ranked_or_evidence=row['relative'])
        for label, name in choices.items():
            samples[label].append((prices[name], best))
        if margin_audit is not None:
            evidence = row['evidence']
            margin_audit.append(((winner != evidence, prices[winner]),
                                 (margin != evidence, prices[margin]), prices[evidence], best))
    # Only a covered, correctly identified launch may count as a route change.
    for phase in qualify.ORDERS:
        for pair in profile['obs'][phase]:
            for arm in pair:
                field_panel(arm, 80)
                for key, route in arm['routes'].items():
                    require(key in expected and route == expected[key][arm['policy']],
                            'observed route outside calibration or wrong schedule')
    return samples


def regret(samples):
    observed, best = zip(*samples)
    losses = sorted(100 * (x / y - 1) for x, y in samples)
    return dict(calls=len(losses), within_3pct=sum(x <= 3.000000001 for x in losses),
                mean_pct=mean(losses), p95_pct=losses[math.ceil(.95 * len(losses)) - 1],
                worst_pct=max(losses), summed_time_pct=100 * (sum(observed) / sum(best) - 1))


def margin_summary(samples):
    original, margin, evidence, fastest = zip(*samples)
    evidence_time = sum(evidence)
    fastest_time = sum(fastest)

    def summary(choices):
        changes, times = zip(*choices)
        total = sum(times)
        return evidence_time - total, dict(
            changed_routes=sum(changes),
            slower_than_evidence=sum(t > base for t, base in zip(times, evidence, strict=True)),
            summed_gap_to_fastest_pct=100 * (total / fastest_time - 1))

    original_savings, original_stats = summary(original)
    margin_savings, margin_stats = summary(margin)
    return dict(calls=len(samples), original=original_stats, margin=margin_stats,
                fraction_of_original_savings_retained=(
                    margin_savings / original_savings if original_savings else None))


def spread(ratios):
    """Describe ratios that would all equal one without measurement noise."""
    ratios = list(ratios)
    gaps = sorted(100 * abs(math.log(ratio)) for ratio in ratios)
    return dict(geometric_mean=geometric_mean(ratios), median_abs_log_pct=median(gaps),
                p95_abs_log_pct=gaps[math.ceil(.95 * len(gaps)) - 1], worst_abs_log_pct=gaps[-1])


def projection_noise(halves):
    """Split the four held passes in two. No route differs between the halves.

    `evidence_repeat` compares the stock route with itself. `oracle` picks the fastest
    route of the first half and scores it against the fastest of the second, which is
    the regret a selector with perfect knowledge of one half would still be charged.
    """
    repeat, oracle = [], []
    for evidence, prices in halves:
        repeat.append(prices[evidence])
        pick = min(prices, key=lambda name: prices[name][0])
        oracle.append((prices[pick][1], min(second for _, second in prices.values())))
    first, second = zip(*repeat)
    return dict(calls=len(repeat),
                evidence_repeat=dict(spread(a / b for a, b in repeat),
                                     summed_time_pct=100 * (sum(first) / sum(second) - 1)),
                oracle=regret(oracle))


def service_placebo(profile):
    """Evidence against Evidence in the held blocks EA, AE, AE, EA.

    The outer and inner Evidence arms form two pairs in opposite time order, as the
    real comparison does. Any departure from one is drift or noise, never a route.
    """
    outer_a, inner_a, inner_b, outer_b = (block['E'] for block in profile['hold'])
    require(len({arm['tokens'] for arm in (outer_a, inner_a, inner_b, outer_b)}) == 1,
            'held token counts differ')
    return math.sqrt(inner_a['seconds'] / outer_a['seconds'] *
                     inner_b['seconds'] / outer_b['seconds'])


def service(profile, decision):
    table = decision['table_sha256']
    tasks = set().union(*(pair[0]['answers'] for phase in qualify.ORDERS
                          for pair in profile['obs'][phase]))
    ratios, workload, lost, gained = [], None, 0, 0
    for block, order in zip(profile['hold'], ('EA', 'AE', 'AE', 'EA'), strict=True):
        require(list(block) == list(order), 'held arm order changed')
        for label, policy in [('E', 'evidence'), ('A', 'shortlist')]:
            arm = block[label]
            qualify.validate_arm(arm, policy, table)
            if workload is None:
                workload = arm['workload']
            require(not arm['routes'] and arm['workload'] == workload
                    and arm['identity'] == decision['identity'], 'held workload or identity changed')
            field_panel(arm, 160)
            require(tasks.isdisjoint(arm['answers']), 'wrong held panel')
        result = qualify.compare(block['E'], block['A'])
        ratios.append(result['ratio'])
        lost += result['lost_answers']
        gained += qualify.compare(block['A'], block['E'])['lost_answers']
    return geometric_mean(ratios), lost, gained


def replay(profiles, *, exclude_gpus=(), audit_margin=False):
    samples, per_board = defaultdict(list), defaultdict(list)
    per_gpu = defaultdict(list)
    selected, measured, seen = [], [], set()
    margin_audit = [] if audit_margin else None
    halves, placebos, inside = [], [], 0
    accepted = lost = gained = 0
    for profile in profiles:
        decision = qualify.qualify(profile['obs'], minimum_correct=8)
        require(decision['policy'] == profile['policy'], 'service decision changed')
        identity = decision['identity']
        parts = [part['sha256'] for part in profile['files']]
        require(parts and all(qualify.digest(h) for h in parts), 'invalid model parts')
        model = parts[0] if len(parts) == 1 else qualify.sha256_json(parts)
        require(model == identity['model_sha256'], 'source weights differ from calibration')
        key = identity['device'], identity['model_sha256'], identity['width']
        require(key not in seen, 'repeated profile')
        seen.add(key)
        for label, values in projections(profile, decision, margin_audit, halves).items():
            samples[label].extend(values)
        ratio, misses, gains = service(profile, decision)
        use_table = decision['policy'] == 'shortlist'
        placebos.append(service_placebo(profile))
        inside += use_table and abs(math.log(ratio)) <= abs(math.log(placebos[-1]))
        accepted += use_table
        lost += misses if use_table else 0
        gained += gains if use_table else 0
        measured.append(ratio)
        selected.append(ratio if use_table else 1.0)
        per_board[key[0]].append(selected[-1])
        if exclude_gpus:
            per_gpu[profile['gpu']].append(selected[-1])
    require(seen, 'empty archive')
    stats = {k: regret(v) for k, v in samples.items()}
    result = dict(profiles=len(seen), boards=len(per_board), accepted=accepted,
                  projection_regret=stats, shortlist_over_evidence=geometric_mean(measured),
                  chosen_over_evidence=geometric_mean(selected), worst_chosen=min(selected),
                  equal_board_chosen=geometric_mean(geometric_mean(v) for v in per_board.values()),
                  chosen_answers_lost=lost, chosen_answers_gained=gained,
                  # Controls only. No decision or headline above reads them.
                  noise_floor=dict(
                      projection=projection_noise(halves),
                      service=dict(spread(placebos), profiles=len(placebos),
                                   accepted_within_own_placebo=int(inside))))
    if margin_audit is not None:
        result['exploratory_margin_audit'] = margin_summary(margin_audit)
    if exclude_gpus:
        excluded = set(exclude_gpus)
        require(excluded <= per_gpu.keys(), 'excluded GPU model not in archive')
        remaining = [ratio for gpu, ratios in per_gpu.items() if gpu not in excluded
                     for ratio in ratios]
        require(remaining, 'no profiles after GPU exclusions')
        result['chosen_service_subset'] = dict(
            excluded_gpus=sorted(excluded), profiles=len(remaining),
            chosen_over_evidence=geometric_mean(remaining))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--exclude-gpu', action='append', default=[], metavar='MODEL',
                        help='exclude this GPU model from the selected service cohort (repeatable)')
    parser.add_argument('--audit-margin', action='store_true',
                        help='report a retrospective calibration margin on projection choices')
    args = parser.parse_args()
    with gzip.open(args.archive, 'rt', encoding='utf-8') as stream:
        result = replay((json.loads(line, object_pairs_hook=qualify.unique_fields) for line in stream),
                        exclude_gpus=args.exclude_gpu, audit_margin=args.audit_margin)
    print(json.dumps(result, indent=2, allow_nan=False))
