#!/usr/bin/env python3
"""Build a separate, read-only route directory from a stock server's startup log.

Only for a lab machine with one matching NVIDIA device. Stop the server before timing.
The server itself never calibrates. No network, weight downloads or edits to stock routes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import manifest
from qualify import UUID
import shapecheck as sc
import shiprank

DB = Path(__file__).with_name('shiprank.db')
SCHEMA = 'ninferno-shortlist/1'
# The bound table adds the dense kernel build that timed it and, when known, the model
# it was prepared for. The engine refuses either mismatch (src/ops/generic/shortlist.cpp).
BOUND = 'ninferno-shortlist/2'
SHA256 = re.compile(r'[0-9a-f]{64}')
BITS = {1: 16, 4: 35}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False) + '\n').encode()


def rows_from_start(inv, widths, *, native=False):
    require(inv['policy'] == 'evidence' and inv['status'] == 'ok', 'expected stock server_start')
    require(inv['board']['pci_id'] and inv['board']['cc'] == inv['board']['build_arch'],
            'expected a native build and a known PCI product ID')
    base, skipped = {}, []
    for name, line in sorted(inv['routes'].items()):
        _, names, _ = manifest._parse(line)
        for t in widths:
            key, reason = sc.projection(name, t)
            if reason or (not native and not sc.ROUTE.fullmatch(names[BITS[t]])):
                skipped.append([name, t, reason or 'unsupported stock kernel'])
                continue
            require(key not in base, 'ambiguous startup shape')
            base[key] = (name, names[BITS[t]])
    return base, skipped


def candidates(exe, board, keys, *, unscored=False, ranking=None, build=None):
    """Ask the compiled host selector, without making a preliminary timing pass.

    `build`, a dict, receives what the answers say of the binary: under `kernels` the set of
    dense kernel identities (None from a binary that predates the field) and under
    `relative_fit` the set of ranker states (`active`, `stale`, `unsupported`).
    """
    if not keys:
        return {}
    replay = {k: board[k] for k in ('driver', 'global_bytes') if k in board}
    queries = [dict(replay, pci_id=board['pci_id'], cc=board['cc'], sms=board['sms'], format=fmt,
                    policy=act, epilogue=ep, n=n, k=k, tokens=t, lanes=t, relative=True,
                    # The native menu's answer also names the build's dense kernels.
                    shortlist_candidates=True)
               for fmt, act, ep, n, k, t in keys]
    proc = subprocess.run([exe, 'route-analyzer', '--execution', '--launch', 'graph'],
                          input=b''.join(map(encode, queries)), capture_output=True, timeout=180)
    require(proc.returncode == 0, 'route-analyzer failed on the recorded board')
    answers = [json.loads(line) for line in proc.stdout.splitlines()]
    result = {}
    for key, a in zip(keys, answers, strict=True):
        require((a['chip'], a['sms']) == (board['chip'], board['sms']), 'device class mismatch')
        if build is not None:
            build.setdefault('kernels', set()).add(a.get('kernel_sha256') or None)
            build.setdefault('relative_fit', set()).add(a.get('relative_fit'))
        names = [x for x in a['shortlist'] if sc.ROUTE.fullmatch(x) and sc.eligible(key,x,board['cc'])]
        require(len(names) == len(set(names)), 'duplicate candidates')
        if unscored:
            # Native admission is the authority for measured routes, including schedules
            # never scored by the embedded ranker. Names must be single plan tokens.
            admitted = a.get('shortlist_candidates')
            require(isinstance(admitted, list) and all(isinstance(n, str) and
                    re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}', n) for n in admitted)
                    and len(admitted) == len(set(admitted)), 'invalid native measurement menu')
            names = [n for n in names if n in admitted]
        if ranking is not None:
            ranking[key] = names.copy()
        if unscored:
            names = list(dict.fromkeys(names + admitted))
        result[key] = names
    return result


def binding(kernels, model):
    """The kernel build and model a table may serve, or None for an unbound v1 table."""
    require(len(kernels) <= 1, 'analyzer answers disagree on the dense kernel identity')
    digest = next(iter(kernels), None)
    if digest is None:
        return None
    require(isinstance(digest, str) and SHA256.fullmatch(digest), 'malformed dense kernel identity')
    bound = dict(kernels=digest)
    if model is not None:
        require(isinstance(model, str) and SHA256.fullmatch(model), 'malformed model identity')
        bound['model'] = model
    return bound


def choose(row):
    # Ties start with the relative pick, matching the cross-device experiment.
    return min(row['options'], key=lambda name: sum(row['times'][name]))


def fit(exe, inv, widths, repo, observed=None, *, exhaustive=False, race=False, five=False, adaptive=False):
    start = time.monotonic()
    board = inv['board']
    native = exhaustive or race or five or adaptive
    base, skipped = rows_from_start(inv, widths, native=native)
    device = inv.get('gpu_uuid')
    require(isinstance(device, str) and UUID.fullmatch(device), 'missing or invalid startup GPU UUID')
    if observed is not None:
        require(observed['policy'] == 'relative' and board == observed['board']
                and device == observed.get('gpu_uuid')
                and inv['inputs_sha256'] == observed['inputs_sha256']
                and inv['routes'].keys() == observed['routes'].keys(),
                'unmatched startup inputs')
    require(sum((exhaustive, race, five, adaptive)) <= 1, 'choose a single search strategy')
    sources = None if native else shiprank.load(DB)
    if not native:
        shiprank._repo(repo)
    ranking, build = {}, {}
    legal = {} if inv['protected'] else candidates(
        exe, board, sorted(base), unscored=native, ranking=ranking, build=build)
    kernels, fits = build.get('kernels', set()), build.get('relative_fit', set()) - {None}
    require(len(fits) <= 1, 'analyzer answers disagree on the relative fit')
    # The donor search needs the ranked head. Without it every row would be skipped for
    # 'no shared admitted list', which names a symptom. Name the cause.
    require(native or fits <= {'active'},
            f"the relative fit is {''.join(fits)} in this build and ranks nothing: "
            'use --race, --adaptive, --five or --exhaustive')
    rows = {}
    for key, (name, stock) in sorted(base.items()):
        menu = legal.get(key, [])
        bit = BITS[key[-1]]
        ranked = ranking.get(key, menu)
        predicted = ranked[0] if ranked else None
        # Native searches consume a score order only as a prior. The observed
        # relative policy can be inactive even when physical timings are valid.
        if observed is not None and not native:
            mask = observed['relative_masks'][name]
            predicted = manifest._parse(observed['routes'][name])[1][bit] if mask & (1 << bit) else None
        if (not menu or stock not in menu or
                (not native and predicted not in menu)):
            skipped.append([name, key[-1], 'no shared admitted list'])
            continue
        if five:
            anchors = [predicted, stock] if predicted else [stock]
            extra, options = None, list(dict.fromkeys(anchors + menu))[:5]
        elif exhaustive or race or adaptive:
            # Search only admitted routes. No donor data or model identity is needed.
            extra, options = None, list(menu)
        else:
            extra = shiprank.recommend(board, key, menu, stock, predicted, sources, repo)
            options = list(dict.fromkeys([predicted, stock] + ([extra] if extra else [])))
        rows[key] = dict(key=list(key), problem=name, evidence=stock, relative=predicted,
                         extra=extra, options=options, legal=menu, scored_count=len(ranked))
    compile_s = time.monotonic()-start
    selected = {k:r['options'] for k,r in rows.items()}
    # Bind native timings to this GPU without adding a machine identifier to the table or audit.
    timing_board = dict(board, gpu_uuid=device)
    if selected and adaptive:
        import race as tournament
        tournament.adaptive(exe, timing_board, rows)
    elif selected and race:
        from race import calibrate
        calibrate(exe, timing_board, rows)
    elif selected:
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work).resolve()
            lab = sc.Lab(exe, folder, folder, timing_board)
            x, y = [lab.measure(selected, i) for i in (1, 2)]
            for key, row in rows.items():
                row['times'] = {name:[x[key][name], y[key][name]] for name in row['options']}
                row['protocol'] = lab.protocols[key]
                row['winner'] = choose(row)
    result = dict(schema=SCHEMA, board=board, widths=list(widths), rows=list(rows.values()),
                  skipped=skipped, enumeration_s=compile_s, total_s=time.monotonic()-start,
                  database_sha256=None if native else hashlib.sha256(DB.read_bytes()).hexdigest())
    # Timings belong to the binary that produced them, and qualification to one model.
    if identity := binding(kernels, inv.get('source_identity')):
        result.update(schema=BOUND, identity=identity)
    if fits:
        result['relative_fit'] = ''.join(fits)
    if adaptive:
        result['search'] = 'adaptive'
    if five:
        result['search'] = 'five'
    if race:
        result['search'] = 'race'
    if exhaustive:
        result['search'] = 'exhaustive'
    result['sha256'] = hashlib.sha256(table_bytes(result)).hexdigest()
    return result


def table_bytes(result):
    b = result['board']
    table = [SCHEMA, [b['cc'], b['sms'], b['pci_id'], b['chip']],
             [r['key']+[r['winner']] for r in result['rows']]]
    if identity := result.get('identity'):
        require(isinstance(identity, dict) and identity == binding(
            {identity.get('kernels')}, identity.get('model')), 'invalid table identity')
        table = [BOUND, *table[1:], identity]
    return encode(table)


def install(stock, target, result):
    """Copy the stock JSON route tree and atomically publish a new, distinct directory."""
    stock, target = stock.resolve(strict=True), target.absolute()
    require(stock.is_dir() and not target.exists() and not target.is_symlink()
            and not target.resolve().is_relative_to(stock), 'use a fresh directory outside stock')
    require((stock/'tuner/dense_tune.json').is_file(), 'missing stock tuner file')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp)/'routes'
        for src in stock.rglob('*.json'):
            require(src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(stock),
                    'expected regular route data')
            dst = output/src.relative_to(stock)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        payload = table_bytes(result)
        require(hashlib.sha256(payload).hexdigest()==result['sha256'], 'calibration checksum')
        (output/'tuner/shortlist.json').write_bytes(payload)
        require(not target.exists(), 'destination appeared during preparation')
        output.rename(target)


def verify_loaded(inv, result):
    require(inv['policy']=='shortlist' and inv['board']==result['board']
            and inv['shortlist_source']=='shortlist.json sha256:'+result['sha256'],
            'server did not use this shortlist')
    model = (result.get('identity') or {}).get('model')
    require(model is None or inv.get('source_identity') == model,
            'server loaded a model other than the one the table names')
    expected = {(r['problem'],BITS[r['key'][-1]]):r['winner'] for r in result['rows']}
    require(len(expected)==len(result['rows'])
            and hashlib.sha256(table_bytes(result)).hexdigest()==result['sha256']
            and isinstance(inv['relative_masks'], dict) and isinstance(inv['shortlist_masks'], dict)
            and inv['routes'].keys()==inv['shortlist_masks'].keys()==inv['relative_masks'].keys()
            and not any(inv['relative_masks'].values()), 'invalid table or mixed route authority')
    actual = {}
    for name, mask in inv['shortlist_masks'].items():
        routes = manifest._parse(inv['routes'][name])[1]
        measured = sum(1<<bit for bit in BITS.values() if (name,bit) in expected)
        # Some paths mirror a T1 single-lane selection in the generic T1 slot.
        allowed = {measured, measured|1} if (name, BITS[1]) in expected else {measured}
        require(type(mask) is int and mask in allowed and
                (not mask & 1 or routes[0]==expected[name,BITS[1]]),
                'unexpected startup shortlist authority')
        for bit in BITS.values():
            if mask & (1 << bit):
                actual[name,bit] = routes[bit]
    require(actual==expected, 'startup route or authority does not match the measured winners')


def startup(log):
    with log.open(encoding='utf-8') as f:
        events = (json.loads(line) for line in f if line.strip())
        event, = (x for x in events if x.get('event')=='server_start')
    return dict(manifest.compact(event), gpu_uuid=event.get('environment', {}).get('gpu_uuid'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('server','log','routes','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--repo', help='Original Hugging Face owner/repository for transfer hints')
    search = parser.add_mutually_exclusive_group()
    search.add_argument('--adaptive', action='store_true',
                        help='Probe the ranked head and all unscored routes, expand uncertain cases')
    search.add_argument('--five', action='store_true',
                        help='Time up to five candidates in native selector order, including stock')
    search.add_argument('--race', action='store_true',
                        help='Screen the admitted menu and confirm finalists in a new paired run')
    search.add_argument('--exhaustive', action='store_true',
                        help='Measure all admitted candidates, without transfer hints or a repository ID')
    parser.add_argument('--widths', type=int, nargs='+', choices=(1,4), default=[1,4])
    args = parser.parse_args()
    if not (args.exhaustive or args.race or args.five or args.adaptive or args.repo):
        parser.error('specify --repo or select a native search strategy')
    require(not args.out.exists(), 'output already exists')
    result = fit(args.server.resolve(strict=True), startup(args.log), sorted(set(args.widths)),
                 args.repo, exhaustive=args.exhaustive, race=args.race, five=args.five, adaptive=args.adaptive)
    require(result['rows'], 'no supported projections on this board or model')
    install(args.routes, args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
