#!/usr/bin/env python3
"""Decide whether a measured shortlist qualifies for use over Evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import geometric_mean
import sys


SCHEMA = 'ninferno-shortlist-qualification/2'
ORDERS = {
    'screen': (('evidence', 'shortlist'), ('shortlist', 'evidence')),
    'confirm': (('shortlist', 'evidence'), ('evidence', 'shortlist')),
}
SHA256 = re.compile(r'[0-9a-f]{64}')
UUID = re.compile(r'GPU-[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}')
ROUTE = re.compile(r'[a-z0-9_][a-z0-9_.-]{0,127}')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fields(value, expected, label):
    require(isinstance(value, dict) and value.keys() == expected, f'invalid {label} fields')


def digest(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def sha256_json(value):
    encoded = json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False)
    return hashlib.sha256((encoded + '\n').encode()).hexdigest()


def validate_workload(workload, answers, tokens, width):
    fields(workload, {'timed', 'qa'}, 'workload')
    common = {'prompt_sha256', 'request_sha256', 'prompt_tokens', 'max_tokens'}
    for kind, details in (('timed', 'completion_tokens'), ('qa', 'accepted_sha256')):
        records = workload[kind]
        require(isinstance(records, list) and records, f'empty {kind} workload')
        for record in records:
            fields(record, common | {details}, f'{kind} request')
            require(digest(record['prompt_sha256']) and digest(record['request_sha256']),
                    f'invalid {kind} request identity')
            require(all(type(record[key]) is int and record[key] > 0
                        for key in ('prompt_tokens', 'max_tokens')), f'invalid {kind} token count')
    timed, qa = workload['timed'], workload['qa']
    require(len(timed) == len(qa) and len(timed) % width == 0,
            'timed and QA workloads require equal counts of complete batches')
    require(all(type(item['completion_tokens']) is int
                and item['completion_tokens'] == item['max_tokens'] for item in timed)
            and sum(item['completion_tokens'] for item in timed) == tokens,
            'timed workload did not use the fixed token budgets')
    require(all(digest(item['accepted_sha256']) for item in qa)
            and len(qa) == len(answers)
            and {item['prompt_sha256'] for item in qa} == answers.keys(),
            'QA workload and graded tasks differ')
    require(all(t['prompt_sha256'] == q['prompt_sha256'] and
                t['prompt_tokens'] == q['prompt_tokens'] for t, q in zip(timed, qa, strict=True)),
            'timed and QA prompt identities or prompt token counts differ')


def validate_arm(arm, policy, table):
    fields(arm, {'policy', 'identity', 'table_sha256', 'tokens', 'seconds', 'answers', 'routes',
                 'workload'}, 'arm')
    require(arm['policy'] == policy, 'wrong policy order')
    require(arm['table_sha256'] == (table if policy == 'shortlist' else None),
            'wrong table digest for the policy')

    identity = arm['identity']
    fields(identity, {'model_sha256', 'server_sha256', 'device', 'width'}, 'identity')
    require(digest(identity['model_sha256']) and digest(identity['server_sha256'])
            and isinstance(identity['device'], str) and UUID.fullmatch(identity['device'])
            and type(identity['width']) is int and identity['width'] in (1, 4),
            'invalid model, server, GPU or width identity')

    require(type(arm['tokens']) is int and arm['tokens'] > 0, 'invalid timed token count')
    seconds = arm['seconds']
    require(type(seconds) in (int, float) and 0 < seconds <= sys.float_info.max,
            'invalid timing duration')

    answers, routes = arm['answers'], arm['routes']
    require(isinstance(answers, dict) and bool(answers)
            and all(digest(key) and type(passed) is bool for key, passed in answers.items()),
            'invalid task checks')
    require(isinstance(routes, dict)
            and all(digest(key) and isinstance(route, str) and ROUTE.fullmatch(route)
                    and route != 'none' for key, route in routes.items()),
            'invalid observed decode routes')
    validate_workload(arm['workload'], answers, arm['tokens'], identity['width'])


def compare(stock, selected):
    require(stock['tokens'] == selected['tokens'], 'timed token counts differ within a pair')
    ratio = stock['seconds'] / selected['seconds']
    require(math.isfinite(ratio) and ratio > 0, 'invalid throughput ratio')
    baseline = stock['answers']
    outcomes = selected['answers']
    evidence_routes, shortlist_routes = stock['routes'], selected['routes']
    return dict(ratio=ratio, correct_baseline=sum(baseline.values()),
                lost_answers=sum(passed and not outcomes[key] for key, passed in baseline.items()),
                changed_routes=sum(evidence_routes[key] != shortlist_routes[key]
                                   for key in evidence_routes.keys() & shortlist_routes.keys()))


def qualify(observations, *, minimum_correct):
    """Validate the observation contract and apply the gate to both phases."""
    require(type(minimum_correct) is int and minimum_correct > 0,
            'minimum-correct must be a positive integer')
    fields(observations, {'schema', 'table_sha256', *ORDERS}, 'observation')
    table = observations['table_sha256']
    require(observations['schema'] == SCHEMA and digest(table), 'invalid schema or table digest')
    identity = None
    phase_tasks = set()
    phases = {}
    reasons = []
    for phase, orders in ORDERS.items():
        workload = None
        pairs = observations[phase]
        require(isinstance(pairs, list) and len(pairs) == 2, f'{phase} requires two pairs')
        results = []
        for i, (pair, order) in enumerate(zip(pairs, orders, strict=True), 1):
            require(isinstance(pair, list) and len(pair) == 2, f'{phase} pair requires two arms')
            arms = {}
            for arm, policy in zip(pair, order, strict=True):
                validate_arm(arm, policy, table)
                if identity is None:
                    identity = arm['identity']
                require(arm['identity'] == identity, 'model, server, GPU or width changed')
                if workload is None:
                    workload = arm['workload']
                require(arm['workload'] == workload, f'{phase} timed or QA workload changed')
                arms[policy] = arm
            result = compare(arms['evidence'], arms['shortlist'])
            results.append(result)
            label = f'{phase} pair {i}'
            if result['correct_baseline'] < minimum_correct:
                reasons.append(f'{label} had insufficient correct baseline answers')
            if result['lost_answers']:
                reasons.append(f'{label} lost a correct baseline answer')
            if result['changed_routes'] == 0:
                reasons.append(f'{label} had no matched decode route change')
            if result['ratio'] <= 1:
                reasons.append(f'{label} did not improve throughput')
        tasks = {item['prompt_sha256'] for item in workload['qa']}
        require(phase_tasks.isdisjoint(tasks), 'tasks reused across phases')
        phase_tasks.update(tasks)
        mean = geometric_mean(result['ratio'] for result in results)
        if mean < 1.005:
            reasons.append(f'{phase} geometric mean throughput ratio below 1.005')
        phases[phase] = dict(pairs=results, geometric_mean=mean,
                             workload_sha256=sha256_json(workload))
    return dict(policy='evidence' if reasons else 'shortlist', identity=identity, table_sha256=table,
                minimum_correct=minimum_correct, phases=phases, reasons=reasons)


def unique_fields(items):
    result = dict(items)
    require(len(result) == len(items), 'duplicate JSON field')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observations', type=Path)
    parser.add_argument('--minimum-correct', type=int, required=True,
                        help='minimum correct Evidence answers required in each pair')
    args = parser.parse_args(argv)
    try:
        observations = json.loads(args.observations.read_text(encoding='utf-8'),
                                  object_pairs_hook=unique_fields)
        decision = qualify(observations, minimum_correct=args.minimum_correct)
    except (ValueError, OSError, ArithmeticError, RecursionError) as error:
        parser.exit(2, f'invalid qualification observations: {error}\n')
    print(json.dumps(decision, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
