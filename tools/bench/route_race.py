#!/usr/bin/env python3
"""Opt-in lab race for generic decode projections on the tuner's current device.

Input is JSONL with pci_id, format, n, k, tokens and optional policy (a8/a16),
epilogue (store/add/swiglu) and shortlist (ordered route strings). Supply
--analyzer for rows without a frozen shortlist. For example, from a build:

    python3 tools/bench/route_race.py --input calls.jsonl --output run-1 \
        --analyzer build/ninferno_route_analyzer_host --tuner build/ninferno_route_tune

The first pass screens the list. A second rechecks close finalists. Choices are
saved before an independent verification of every shortlisted route. Results
describe the tested calls only. No route table or product setting is changed.
"""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

KEYS = ('format', 'policy', 'epilogue', 'n', 'k', 'tokens')
RMMA = re.compile(r'rmma\.m(\d+)\.n(\d+)\.w(\d+)x(\d+)(?:\.c(\d+))?')
R8 = re.compile(r'r8\.w(\d+)r(\d+)')
W4 = re.compile(r'w4a8(?:ws)?\.(\d+)x(\d+)(?:\.p(\d+))?')

# Soft ranking priorities, in log-cost units. The same constants apply to all
# cards and all shapes. These are exploratory heuristics, not measured latencies.
UNIT = 1 / 16
DIVERSITY = UNIT / 2


def describe(q, row):
    """Return a static cost, pressure score, family and narrower geometry group."""
    name = row['route']
    f = name.split('.')[0]
    t = q['tokens']
    cost = row.get('finite_launch_ns') or row.get('ns') or math.inf
    if not cost > 0:
        raise ValueError(f'invalid static cost for {name}')
    penalty = 0.
    block = name
    # Roll off pressure on long grids, where the model is dominated by sustained
    # bandwidth. Express width in units of a 16-row warp tile per SM.
    width = q['n'] / (16 * q['sms'])
    sustained = min(1., max(0., math.log2(width / 8) / 3))
    if m := RMMA.fullmatch(name):
        mt, nt, _, wk, cluster = map(int, m.groups('1'))
        # More output fragments increase live accumulators. Short reductions
        # expose the join of K warps, while deep grids can use them to keep
        # many independent sectors in flight. One K warp offers no such split.
        penalty = (1 - sustained) * math.log2(mt * nt)
        if wk >= 4 and nt == 1:
            penalty += (1 - sustained) * min(1., 128 * wk / q['k'])
        if wk == 1:
            penalty += .75
        if wk >= 4 and nt > 1 and t > 8:
            penalty -= sustained
        if nt == 1 and wk >= 8:
            penalty -= sustained * math.log2(wk / 4) / 2
        if t <= 8:
            # Even a long grid cannot fill a second token fragment here.
            penalty += sustained * math.log2(nt)
        block = (nt, wk, cluster)
    elif m := R8.fullmatch(name):
        # A second row per warp doubles the independent accumulators per token.
        _, rows = map(int, m.groups())
        penalty = rows - 1
        block = rows
    elif m := W4.fullmatch(name):
        tm, r, producers = map(int, m.groups('0'))
        # At decode widths at most 32 token lanes are useful. SwiGLU halves
        # output rows per tile, adding work for the paired gate and up sets.
        penalty = max(0., math.log2(tm / 32)) + (q['epilogue'] == 'swiglu')
        block = (r, producers)
    elif name == 'ggml_vec.mma':
        penalty = 1.  # extra tile work at vector widths
    elif name == 'ggml_mmq' and t > 16:
        penalty = -1.  # quantization amortizes over a filled matrix tile
    elif f in ('tiled', 'staged'):
        penalty = 2.  # prefill tiles at decode widths
    return cost, penalty, f, block


def order(q, limit=6, unit=UNIT, diversity=DIVERSITY):
    # The weights below were set on calls of up to 32 columns; wider lists take a larger limit.
    if limit < 1 or min(q['tokens'], q['n'], q['k'], q['sms']) < 1 or q['tokens'] > 128:
        raise ValueError('positive dimensions and list size, T <= 128 required')
    pending = {}
    for c in q['candidates']:
        name = c['route']
        if c.get('admissible') is not True or c.get('executed') != name:
            continue
        if name in pending:
            raise ValueError(f'duplicate route {name}')
        cost, delta, f, s = describe(q, c)
        pending[name] = (cost * math.exp(unit * delta), f, (f, s))
    picked = []
    families, blocks = set(), set()
    while pending and len(picked) < limit:
        def score(name):
            estimate, f, s = pending[name]
            # Among near-ties reserve room for different mechanisms of work.
            repeat = (f in families) + 2 * (s in blocks)
            return estimate * math.exp(diversity * repeat), name
        name = min(pending, key=score)
        _, f, s = pending.pop(name)
        picked.append(name)
        families.add(f)
        blocks.add(s)
    return picked


def shortlist(q, k=6):
    return order(q, k)


def token(value):
    return isinstance(value, str) and re.fullmatch(r'[a-zA-Z0-9._-]+', value)


# The widest speed-profile call: eight sequences of fifteen drafts and their verified token.
MAX_TOKENS = 128


def read_queries(path, *, fitting=False):
    queries = {}
    devices = set()
    with path.open(encoding='utf-8-sig') as file:
        for i, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) - {*KEYS, 'pci_id', 'shortlist'}:
                raise ValueError(f'line {i}: expected a standalone decode projection')
            row.setdefault('policy', 'a8')
            row.setdefault('epilogue', 'store')
            pci = row['pci_id']
            if isinstance(pci, str):
                pci = int(pci, 0)
            if (type(pci) is not int or not 1 <= pci <= 65535 or not token(row['format'])
                    or row['policy'] not in ('a16', 'a8')
                    or row['epilogue'] not in ('store', 'add', 'swiglu')
                    or any(type(row[k]) is not int or not 0 < row[k] <= 2**24
                           for k in ('n', 'k', 'tokens')) or row['tokens'] > MAX_TOKENS):
                raise ValueError(f'line {i}: invalid board, shape or policy')
            devices.add(pci)
            key = tuple(row[k] for k in KEYS)
            if key in queries:
                raise ValueError(f'line {i}: duplicate projection')
            queries[key] = row.get('shortlist')
            if 'shortlist' in row:
                validate_names(row['shortlist'], key, fitting=fitting)
    if len(devices) != 1:
        raise ValueError('expected nonempty input for one PCI device id')
    return devices.pop(), queries


def eligible(key, name, *, comparison=False):
    """Reject impossible bands early. The tuner checks the actual build and layout."""
    _, policy, _, _, _, t = key
    family = name.split('.')[0]
    if policy == 'a16' and family in ('r8', 'w4a8', 'w4a8ws', 'i8', 'ggml_vec', 'ggml_mmq'):
        return False
    if family in ('staged', 'tiled', 'nvfp4t', 'w4a8', 'w4a8ws', 'w4a4', 'i8'):
        return t >= 17
    if family == 'ring':
        # planned_width in route_tune_tool.cpp: one A8 pass, any width for A16.
        return name == 'ring.exact' or (name in ('ring', 'ring.rows') and policy == 'a8' and t <= 64)
    if family == 'r8':
        return t <= 8
    if family == 'ggml_vec':
        # A native or frozen list may include a second vector slice on a
        # device without fast tensor MMA. A raw comparison cannot tell us.
        return t <= (8 if comparison else 16)
    if family == 'ggml_mmq':
        return t >= 5
    return family == 'rmma'


def validate_names(names, key, *, fitting=False):
    if (not isinstance(names, list) or not names or not all(map(token, names))
            or len(names) != len(set(names))):
        raise ValueError(f'{key}: expected a nonempty list of distinct route names')
    # For fit races prepare_fit checks even frozen names against the native menu.
    # A Python list of known families would reject the first race of a new kernel.
    if not fitting and any(not eligible(key, name) for name in names):
        raise ValueError(f'{key}: unsupported route family, policy or token band')


def from_analysis(key, answer, relative):
    if not isinstance(answer, dict) or 'error' in answer:
        raise ValueError(f'{key}: invalid analyzer result {answer}')
    if relative:
        names = answer.get('shortlist')
        validate_names(names, key)
        return names
    # The comparison reports selector/ranker offers, which can include a
    # demotion or a candidate outside its usable token band. The GPU tuner
    # independently checks admission and launch resolution for every probe.
    q = dict(zip(KEYS, key), sms=answer['sms'], candidates=[])
    if type(q['sms']) is not int or q['sms'] < 1:
        raise ValueError('invalid analyzer SM count')
    for row in answer['comparison']['candidates']:
        name = row['route']
        if (row.get('executed') != name or row.get('reason') not in (None, 'unpriced_execution')
                or 'workspace_required' not in row):
            continue
        if eligible(key, name, comparison=True):
            q['candidates'].append(dict(row, admissible=True))
    names = shortlist(q, len(q['candidates'])) if q['candidates'] else []
    validate_names(names, key)
    return names


def explore(key, names, comparison, k):
    """Keep the first k, then cover other launch families and unscored schedules.

    Only the native list can authorize an activation kernel's narrower call band.
    The comparison supplies additional register, staged and tiled schedules.
    The GPU tuner independently checks each actual launch.
    """
    validate_names(names, key)
    chosen = names[:k]
    families = {name.split('.')[0] for name in chosen}
    for name in names[k:]:
        family = name.split('.')[0]
        if family not in families:
            chosen.append(name)
            families.add(family)
    for row in comparison['candidates']:
        name = row['route']
        if (name not in names and name not in chosen
                and name.split('.')[0] in ('rmma', 'staged', 'tiled', 'nvfp4t')
                and row.get('executed') == name and 'workspace_required' in row
                and row.get('reason') in (None, 'unpriced_execution') and eligible(key, name)):
            chosen.append(name)
    validate_names(chosen, key)
    return chosen


def prepare(args, pci, queries):
    missing = [k for k, names in queries.items() if names is None]
    if args.explore and (not args.relative or len(missing) != len(queries)):
        raise ValueError('--explore requires --relative and unfrozen queries')
    if missing:
        if not args.analyzer:
            raise ValueError('rows without shortlist require --analyzer')
        cmd = [args.analyzer, 'route-analyzer', '--execution', '--launch', args.launch]
        flags = {'relative': True} if args.relative else {'compare': True, 'finite_launch': True}
        if args.explore:
            flags['compare'] = True
        body = ''.join(json.dumps(dict(zip(KEYS, k), pci_id=pci, **flags)) + '\n' for k in missing)
        reply = subprocess.run(cmd, input=body, stdout=subprocess.PIPE, text=True, check=True)
        for key, line in zip(missing, reply.stdout.splitlines(), strict=True):
            answer = json.loads(line)
            if not isinstance(answer, dict) or answer.get('launch') != args.launch:
                raise ValueError(f'{key}: missing or mismatched analyzer launch mode')
            queries[key] = from_analysis(key, answer, args.relative)
            if args.explore:
                queries[key] = explore(key, queries[key], answer['comparison'], args.k)
    if args.explore:
        return queries
    return {k: names[:args.k] for k, names in queries.items()}


def fit_identity(arch, digest):
    if (type(arch) is not int or arch <= 0
            or not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None):
        raise ValueError('missing or malformed fit identity')
    return arch, digest


def prepare_fit(args, pci, queries):
    if not args.analyzer or args.launch != 'graph' or args.explore:
        raise ValueError('--fit-races requires --analyzer and graph launch, without --explore')
    cmd = [args.analyzer, 'route-analyzer', '--execution', '--launch', 'graph']
    body = ''.join(json.dumps(dict(zip(KEYS, key), pci_id=pci, relative=True,
                                   features_for=[], fit_candidates=True)) + '\n' for key in queries)
    reply = subprocess.run(cmd, input=body, stdout=subprocess.PIPE, text=True, check=True)
    plans = {}
    expected = None
    for (key, frozen), line in zip(queries.items(), reply.stdout.splitlines(), strict=True):
        answer = json.loads(line)
        if not isinstance(answer, dict) or 'error' in answer or answer.get('launch') != 'graph':
            raise ValueError(f'{key}: invalid fit analyzer result')
        identity = fit_identity(answer.get('fit_arch'), answer.get('fit_kernel_sha256'))
        if expected is not None and identity != expected:
            raise ValueError(f'{key}: mixed fit analyzer identities')
        expected = identity
        names = answer.get('fit_candidates')
        # A call another authority keeps by a summation contract (a wide NVFP4 A16 one) has no
        # menu to race. The fitter leaves a race of one out by the same reply.
        if names == [] and frozen is None and answer.get('relative_abstain') == 'profile':
            continue
        validate_names(names, key, fitting=True)
        if not 2 <= len(names) <= 256:
            raise ValueError(f'{key}: a fit race requires 2 to 256 launch-admitted candidates')
        if frozen is not None and args.round:
            # A race of the front of an earlier one, and of every family it did not hold.
            if not set(frozen) <= set(names):
                raise ValueError(f'{key}: frozen shortlist leaves the native fit menu')
            held = {name.split('.')[0] for name in frozen}
            frozen = frozen + [name for name in names if name.split('.')[0] not in held]
        elif frozen is not None and set(frozen) != set(names):
            raise ValueError(f'{key}: frozen shortlist differs from the native fit menu')
        plans[key] = names if frozen is None else frozen
    if not plans:
        raise ValueError('no call of the input has a fit menu')
    return plans, expected


def write_rows(path, rows):
    with path.open('x', encoding='utf-8') as file:
        for row in rows:
            print(json.dumps(row, allow_nan=False, sort_keys=True), file=file)


class Lab:
    """One process per pass, one fresh run id, one physical device throughout."""
    def __init__(self, args, pci, expected_fit=None):
        self.args = args
        self.pci = pci
        self.expected_fit = expected_fit
        self.measured_fit = None
        self.device = None
        self.runs = set()
        self.protocols = {}
        self.spreads = {}

    def measure(self, phase, plan):
        if not plan:
            return {}
        args = self.args
        request = args.output / f'{phase}.txt'
        result = args.output / f'{phase}.csv'
        with request.open('x', encoding='utf-8') as file:
            for key, routes in plan.items():
                for name in routes:
                    print(*key, name, file=file)
        cmd = [args.tuner]
        if args.serve:
            cmd.append('route-tune')
        cmd += ['--measure-only', request, '--routes-out', result, '--samples', str(args.samples),
                '--graph', '1' if args.launch == 'graph' else '0']
        if self.expected_fit is not None:
            cmd += ['--fit-races', '1']
        if args.round:
            cmd += ['--round', '1']
            if args.round_before_bytes is not None:
                cmd += ['--round-before-bytes', str(args.round_before_bytes)]
        subprocess.run(cmd, check=True)
        prices = {k: {} for k in plan}
        runs = set()
        with result.open(encoding='utf-8-sig', newline='') as file:
            for row in csv.DictReader(file, strict=True):
                key = (row['format'], row['compute'], row['epilogue'],
                       int(row['n']), int(row['k']), int(row['T']))
                route = row['route']
                if key not in plan or route not in plan[key] or route in prices[key]:
                    raise ValueError(f'{phase}: duplicate or unrequested result {key} {route}')
                ns = float(row['median_us'])*1000
                device, run = row['device'], row['run']
                protocol, calls = row['protocol'], int(row['calls'])
                if self.expected_fit is not None:
                    observed = fit_identity(int(row.get('fit_arch') or 0),
                                            row.get('fit_kernel_sha256'))
                    if observed != self.expected_fit:
                        raise ValueError(f'{phase}: measurement and fit analyzer differ for {key}')
                    if protocol not in (('round',) if args.round else ('graph', 'flushed')):
                        raise ValueError(f'{phase}: unexpected timing protocol for {key}')
                    # An older tuner may ignore an unfamiliar option. Check every
                    # measurement, including any repeated outliers.
                    if args.round_before_bytes is None:
                        if 'round_before_bytes' in row:
                            raise ValueError(f'{phase}: unexpected predecessor size for {key}')
                    elif row.get('round_before_bytes') != str(args.round_before_bytes):
                        raise ValueError(f'{phase}: missing or wrong predecessor size for {key}')
                    self.measured_fit = observed
                if args.round:
                    # Work beside the race can lengthen the rows without the call past those with.
                    self.spreads[key, route] = float(row['spread']) if ns > 0 else math.inf
                rotated = 'round' if args.round else 'graph' if args.launch == 'graph' else 'copies'
                if (not math.isfinite(ns) or (ns <= 0 and phase != 'round')
                        or int(row['samples']) != args.samples
                        or not run or not device or int(row['pci_device_id'], 0) != self.pci
                        or (self.device is not None and device != self.device)
                        or not ((protocol == rotated and calls > 1)
                                or (protocol in ('flushed', 'warm') and calls == 1))
                        or self.protocols.setdefault(key, (protocol, calls)) != (protocol, calls)):
                    raise ValueError(f'{phase}: invalid measurement, protocol or board for {key}')
                self.device = device
                runs.add(run)
                prices[key][route] = ns
        if len(runs) != 1 or runs & self.runs:
            raise ValueError(f'{phase}: expected an independent measurement run')
        self.runs.update(runs)
        if any(set(prices[key]) != set(routes) for key, routes in plan.items()):
            raise ValueError(f'{phase}: incomplete measurement pass')
        return prices


def finalists(names, prices):
    """Stop when the static first choice is clearly ahead of a diverse screen."""
    ordered = sorted(names, key=prices.get)
    if len(ordered) == 1:
        return []
    first = names[0]
    if len(names) >= 4 and ordered[0] == first and prices[ordered[1]] > prices[first]*1.15:
        return []
    pair = ordered[:2]
    if first not in pair and prices[first] <= prices[pair[0]]*1.03:
        pair[-1] = first
    return [name for name in names if name in pair]


def decide(names, screen, confirm):
    """Score paired medians in log time, penalizing noise and keeping close ties."""
    if not confirm:
        return names[0], []
    scores, unstable = {}, []
    for name in confirm:
        a, b = math.log(screen[name]), math.log(confirm[name])
        change = abs(a-b)
        if change > math.log(1.15):
            unstable.append(name)
            scores[name] = max(a, b)
        else:
            scores[name] = .5*(a+b) + .25*max(0., change-math.log(1.03))
    winner = min((name for name in names if name in scores), key=scores.get)
    if names[0] in scores and scores[names[0]] <= scores[winner] + math.log(1.01):
        winner = names[0]
    return winner, unstable


def repeated(lab, phase, plan, stable, passes=None):
    """Reverse order, then break disagreements with an independent third pass.

    `passes`, when given, receives the two raw passes before they are merged.
    """
    first = lab.measure(phase, plan)
    count = sum(map(len, plan.values()))
    unresolved = {key: [] for key in plan}
    if not stable or not plan:
        return first, unresolved, count
    reverse = {key: names[::-1] for key, names in reversed(list(plan.items()))}
    second = lab.measure(phase + '-reverse', reverse)
    if passes is not None:
        passes.append(({key: dict(times) for key, times in first.items()}, second))
    retry = {}
    for key, names in plan.items():
        again = []
        for name in names:
            a, b = first[key][name], second[key][name]
            if max(a, b) > 1.05 * min(a, b):
                again.append(name)
        if again:
            retry[key] = again
    third = lab.measure(phase + '-retry', retry)
    for key, names in plan.items():
        for name in names:
            values = [first[key][name], second[key][name]]
            if name in third.get(key, {}):
                values.append(third[key][name])
                lo, mid, hi = sorted(values)
                if mid > 1.05 * lo and hi > 1.05 * mid:
                    unresolved[key].append(name)
            first[key][name] = statistics.median(values)
    return first, unresolved, 2 * count + sum(map(len, retry.values()))


def noise_floor(forward, reverse):
    """What two passes over the same routes say when nothing was chosen between them.

    `repeat` compares each route with itself. `oracle` takes the fastest route of the
    forward pass and scores it in the reverse pass against that pass's own fastest: the
    regret a perfect selector is still charged. Both use single passes, so they bound
    the noise of the merged verification from above.
    """
    shifts = sorted(100 * abs(math.log(forward[key][name] / reverse[key][name]))
                    for key, names in forward.items() for name in names)
    picked = fastest = 0.
    losses = []
    for key, times in forward.items():
        again = reverse[key]
        ns, best = again[min(times, key=times.get)], min(again.values())
        picked += ns
        fastest += best
        losses.append(100 * (ns / best - 1))
    return dict(repeat_median_pct=statistics.median(shifts),
                repeat_p95_pct=shifts[math.ceil(.95 * len(shifts)) - 1],
                oracle_mean_regret_pct=statistics.mean(losses),
                oracle_summed_time_regret_pct=100 * (picked / fastest - 1))


def in_turns(lab, plans):
    """Times of a race whose routes took turns in one run (route-tune --round 1).

    The turns of a route that lie more than 5 % apart are taken again in a second run, and so are
    those whose median is no time at all. Where the two medians then differ by more than 5 % the
    route is named unstable.
    """
    first = lab.measure('round', plans)
    apart = {key: again for key, names in plans.items()
             if (again := [name for name in names if lab.spreads[key, name] > .05])}
    unresolved = {key: [] for key in plans}
    for key, times in lab.measure('round-again', apart).items():
        for name, ns in times.items():
            before = first[key][name]
            if max(ns, before) > 1.05 * min(ns, before):
                unresolved[key].append(name)
            first[key][name] = (before + ns) / 2 if before > 0 else ns
    return first, unresolved, sum(map(len, plans.values())) + sum(map(len, apart.values()))


def collect_fit(args, lab, plans, pci):
    """Time the whole fit menu. Nothing is chosen, so no screen or confirmation runs.

    Each race is timed in both orders, and a route whose two medians differ by more than
    5 % a third time. The row keeps the median, and names the routes whose three passes
    still disagree, so a fit can leave a noisy label out without losing the race.
    """
    passes = []
    if args.round:
        times, unresolved, probes = in_turns(lab, plans)
    else:
        times, unresolved, probes = repeated(lab, 'fit', plans, True, passes)
    arch, digest = lab.measured_fit
    with gzip.open(args.output / 'fit-races.jsonl.gz', 'xt', encoding='utf-8') as file:
        for key, held in times.items():
            protocol, calls = lab.protocols[key]
            row = dict(query=dict(zip(KEYS, key), pci_id=pci), arch=arch, fit_kernel_sha256=digest,
                       protocol=protocol, calls=calls, samples=args.samples, device=lab.device,
                       times_us={name: ns / 1000 for name, ns in held.items()},
                       unstable=sorted(unresolved[key]))
            if args.round_before_bytes is not None:
                row['round_before_bytes'] = args.round_before_bytes
            print(json.dumps(row, allow_nan=False, sort_keys=True), file=file)
    return dict(cases=len(plans), device=lab.device, fit_probes=probes,
                unstable_routes=sum(map(len, unresolved.values())),
                noise_floor=noise_floor(*passes[0]) if passes else None,
                scope='fit races, ' + ('as in a round' if args.round else 'full native menu'))


def run(args):
    fitting = getattr(args, 'fit_races', False)
    if args.round_before_bytes is not None:
        if not (args.round and fitting):
            raise ValueError('--round-before-bytes requires --fit-races --round')
        if type(args.round_before_bytes) is not int or not 0 <= args.round_before_bytes < 2**64:
            raise ValueError('--round-before-bytes must be an unsigned 64-bit integer')
    pci, queries = read_queries(args.input, fitting=fitting)
    if fitting:
        plans, expected_fit = prepare_fit(args, pci, queries)
    else:
        plans, expected_fit = prepare(args, pci, queries), None
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('use a new or empty output directory for each race')
    frozen = {k: dict(zip(KEYS, k), pci_id=pci, shortlist=names) for k, names in plans.items()}
    write_rows(args.output / 'shortlist.jsonl', frozen.values())
    # The calls of a fit input that have no menu to race.
    kept = {'without_menu': len(queries) - len(plans)} if fitting else {}
    if args.round_before_bytes is not None:
        kept['round_before_bytes'] = args.round_before_bytes
    if args.plan_only:
        return {'cases': len(plans), 'plan_only': True, **kept}
    lab = Lab(args, pci, expected_fit)
    if fitting:
        return {**collect_fit(args, lab, plans, pci), **kept}
    first, noisy, screens = repeated(lab, 'screen', plans, args.stable)
    pairs = {k: p for k, names in plans.items() if (p := finalists(names, first[k]))}
    if args.stable:
        for key, names in pairs.items():
            if plans[key][0] not in names:
                names.append(plans[key][0])
    # Reverse the order of the two finalists to reduce a fixed-order effect.
    second, uncertain, confirms = repeated(
        lab, 'confirm', {k: p[::-1] for k, p in pairs.items()}, args.stable)
    chosen = {}
    for key, names in plans.items():
        repeat = second.get(key, {})
        winner, unstable = decide(names, first[key], repeat)
        unresolved = sorted(set(noisy[key] + uncertain.get(key, []) + unstable))
        if args.stable and unresolved:
            winner = names[0]
        protocol, calls = lab.protocols[key]
        chosen[key] = dict(frozen[key], route=winner, unstable=unresolved,
                           static_fallback=bool(args.stable and unresolved),
                           screen_ns=first[key], confirm_ns=repeat, device=lab.device,
                           protocol=protocol, calls=calls, samples=args.samples)
    write_rows(args.output / 'choices.jsonl', chosen.values())
    # No result from this fresh pass can change or expand the frozen choices.
    passes = []
    held, verify_noise, checks = repeated(
        lab, 'verify', {k: names[::-1] for k, names in plans.items()}, args.stable, passes)
    verified = []
    for key, row in chosen.items():
        times = held[key]
        best = min(times, key=times.get)
        ns = times[row['route']]
        verified.append(dict(row, verify_ns=ns, fastest_verified=best, fastest_ns=times[best],
                             verification_unstable=verify_noise[key],
                             regret_pct=100*(ns/times[best]-1)))
    write_rows(args.output / 'verified.jsonl', verified)
    gaps = sorted(r['regret_pct'] for r in verified)
    return dict(cases=len(plans), device=lab.device, confirmed=len(pairs),
                selection_probes=screens + confirms, verification_probes=checks,
                stable_mode=args.stable, unstable_choices=sum(bool(r['unstable']) for r in verified),
                unstable_checks=sum(bool(r['verification_unstable']) for r in verified),
                exact=sum(g == 0 for g in gaps), within_3pct=sum(g <= 3+1e-8 for g in gaps),
                mean_regret_pct=statistics.mean(gaps), p95_regret_pct=gaps[math.ceil(.95*len(gaps))-1],
                # The mean weighs a microsecond call like a millisecond one. This does not.
                summed_time_regret_pct=100 * (sum(r['verify_ns'] for r in verified) /
                                              sum(r['fastest_ns'] for r in verified) - 1),
                # Only --stable repeats the verification. One pass cannot measure its noise.
                noise_floor=noise_floor(*passes[0]) if passes else None,
                scope='verified shortlist only')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='projection JSONL')
    parser.add_argument('--output', required=True, type=Path, help='empty run directory')
    parser.add_argument('--analyzer', help='host route-analyzer executable or ninferno-serve')
    parser.add_argument('--relative', action='store_true', help='request native relative shortlist')
    parser.add_argument('--explore', action='store_true',
                        help='extend the native top k with other families and unscored schedules')
    parser.add_argument('--fit-races', action='store_true',
                        help='measure the full fit menu and export fit-races.jsonl.gz')
    parser.add_argument('--round', action='store_true',
                        help='with --fit-races: time as a model\'s round runs the calls (route-tune '
                             '--round 1); a row with a shortlist races those routes and the families '
                             'it lacks')
    parser.add_argument('--tuner', help='ninferno_route_tune executable or ninferno-serve with --serve')
    parser.add_argument('--serve', action='store_true', help='invoke the tuner as a route-tune subcommand')
    parser.add_argument('--plan-only', action='store_true', help='freeze the list without running a tuner')
    parser.add_argument('--stable', action='store_true',
                        help='repeat every pass in reverse order, recheck disagreements and report instability')
    parser.add_argument('--launch', choices=('graph', 'stream'), default='graph')
    parser.add_argument('--round-before-bytes', type=int, metavar='N',
                        help='with --fit-races --round: request N bytes for the simulated '
                             'preceding projection instead of using the current weight size')
    parser.add_argument('--samples', type=int, default=7)
    parser.add_argument('-k', type=int, default=6, help='list size before optional exploration')
    args = parser.parse_args()
    if args.samples < 1 or args.k < 1 or (not args.plan_only and not args.tuner):
        parser.error('expected positive -k and --samples, plus --tuner unless --plan-only')
    if args.round and not args.fit_races:
        parser.error('--round requires --fit-races')
    try:
        result = run(args)
        with (args.output / 'summary.json').open('x', encoding='utf-8') as file:
            json.dump(result, file, allow_nan=False, indent=2)
            print(file=file)
        print(json.dumps(result, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError, csv.Error,
            subprocess.CalledProcessError) as e:
        parser.error(str(e))


if __name__ == '__main__':
    main()
