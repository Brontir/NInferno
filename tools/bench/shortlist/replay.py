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


def field_panel(arm, qa_budget):
    # The generic validator permits other studies to use different request budgets.
    require(len(arm['answers']) == 16
            and all(t['max_tokens'] == 80 for t in arm['workload']['timed'])
            and all(t['max_tokens'] == qa_budget for t in arm['workload']['qa']),
            'wrong field panel size or request budget')


def projections(profile, decision):
    cal = profile['cal']
    table = hashlib.sha256(prepare.table_bytes(cal)).hexdigest()
    width = decision['identity']['width']
    require(cal['schema'] == prepare.SCHEMA and cal['search'] == 'adaptive'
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
        encoded = hashlib.sha256(prepare.encode(key)).hexdigest()
        expected[encoded] = dict(evidence=row['evidence'], shortlist=winner)
        values = held.pop(key)
        timings(values, row['legal'], 4)
        prices = {name: median(samples) for name, samples in values.items()}
        best = min(prices.values())
        choices = expected[encoded].copy()
        choices['chosen'] = choices[decision['policy']]
        if row['relative'] is not None:
            choices.update(ranked_head=row['relative'], ranked_evidence=row['evidence'])
        for label, name in choices.items():
            samples[label].append((prices[name], best))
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


def replay(profiles):
    samples, per_board = defaultdict(list), defaultdict(list)
    selected, measured, seen = [], [], set()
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
        for label, values in projections(profile, decision).items():
            samples[label].extend(values)
        ratio, misses, gains = service(profile, decision)
        use_table = decision['policy'] == 'shortlist'
        accepted += use_table
        lost += misses if use_table else 0
        gained += gains if use_table else 0
        measured.append(ratio)
        selected.append(ratio if use_table else 1.0)
        per_board[key[0]].append(selected[-1])
    require(seen, 'empty archive')
    stats = {k: regret(v) for k, v in samples.items()}
    return dict(profiles=len(seen), boards=len(per_board), accepted=accepted,
                projection_regret=stats, shortlist_over_evidence=geometric_mean(measured),
                chosen_over_evidence=geometric_mean(selected), worst_chosen=min(selected),
                equal_board_chosen=geometric_mean(geometric_mean(v) for v in per_board.values()),
                chosen_answers_lost=lost, chosen_answers_gained=gained)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    with gzip.open(parser.parse_args().archive, 'rt', encoding='utf-8') as stream:
        result = replay(json.loads(line, object_pairs_hook=qualify.unique_fields) for line in stream)
    print(json.dumps(result, indent=2, allow_nan=False))
