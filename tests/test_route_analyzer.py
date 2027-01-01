"""The engine's route analyzer (src/ops/generic/route_analyzer.cpp, `ninferno-serve route-analyzer`) on the repo's facts.

For one board of every chip the analyzer prices (sm_70, sm_75, sm_86, sm_89, sm_120a), every A16 shape the route tables
list (store, add, SwiGLU) and a set of shapes no table lists (a new model's), at T 1-8:
- every price is a positive finite number of nanoseconds, cheapest first;
- off Volta every table shape's cell has a priced route, and on Volta every board prices each format its substitute
  kernels hold (Q4_K, Q6_K, BF16) on a table shape;
- no new shape is left unpriced but the ones listed in UNPRICED;
- no cluster route (`.cN`) below sm_90.
Then the product's refusals the prices must keep, cell by cell: an rmma route at a K off its codec's step, a K off the
format's superblock (no route at all), R8 at a K off its own step and past its shared-memory activation at T 1, and an
sm_80 board (no kernel facts) priced nowhere.
Last, the price of Volta's HMMA kernel against its calls raced on a Quadro GV100 (tools/fits/data/volta_hmma/calls.csv;
nothing is fitted to them): how far they stand off together, at every width and in every format (DECISIONS 337).

    python3 tests/test_route_analyzer.py <ninferno_route_analyzer_host or ninferno-serve>"""
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICED_CC = (70, 75, 86, 89, 120)
ROUTED_CC = (75, 86, 89, 120)  # every table cell priced
VOLTA_FORMATS = ('q4k', 'q6k', 'bf16')  # the Volta substitutes' kernel facts (vhmma / vgemv)
# Shapes no route table lists (Inkling-2-Mini's decode projections, #1221; a long-K and a tiny-n call).
NEW_SHAPES = [('q8', 'store', 3072, 2304), ('q8', 'store', 1024, 2304), ('q8', 'store', 2304, 3072),
              ('q8', 'store', 384, 2304), ('q8', 'swiglu', 3072, 2304), ('bf16', 'store', 24, 2304),
              ('bf16', 'store', 2304, 64), ('bf16', 'store', 64, 4608), ('q4k', 'store', 7168, 18432),
              ('q6k', 'add', 2880, 2880), ('iq4xs', 'swiglu', 8192, 3072), ('q40', 'store', 4096, 4096),
              ('nvfp4', 'store', 5120, 5120)]
# New shapes no route loads: Q6_K at K 2880 is not a whole number of its 256-value blocks.
UNPRICED = {('q6k', 'add', 2880, 2880)}
CLUSTER = re.compile(r'\.c\d+$')


def formats():
    """The formats the analyzer prices: route_analyzer.cpp kFormats' names."""
    with open(os.path.join(ROOT, 'src', 'ops', 'generic', 'route_analyzer.cpp'), encoding='utf-8') as f:
        src = f.read()
    body = re.search(r'kFormats\[\]\s*=\s*\{(.*?)\n\};', src, re.S)
    names = re.findall(r'\{QType::\w+,\s*"(\w+)"', body.group(1)) if body else []
    if not names or len(names) != body.group(1).count('{'):
        sys.exit('FAIL route_analyzer.cpp: kFormats not read row by row (%d names)' % len(names))
    return set(names)


def table_shapes(fmts):
    seen = set()
    routes = os.path.join(ROOT, 'routes')
    for fn in sorted(os.listdir(routes)):
        if not fn.endswith('.json'):
            continue
        with open(os.path.join(routes, fn), encoding='utf-8') as f:
            for e in json.load(f).get('entries', []):
                if e.get('compute') == 'a16' and e['format'] in fmts:
                    seen.add((e['format'], e.get('epilogue', 'store'), int(e['n']), int(e['k'])))
    return seen


def gpu_rows():
    with open(os.path.join(ROOT, 'src', 'core', 'data', 'gpu_facts.json'), encoding='utf-8') as f:
        return json.load(f)['gpus']


def boards(rows, ccs):
    """The first desktop row (else the first row) of each chip of `ccs` in gpu_facts.json."""
    out = {}
    for row in rows:
        if not row.get('cc') or int(row['cc']) not in ccs or row.get('mma_slow'):
            continue
        chip = row['chip']
        if chip not in out or (row.get('form') == 'desktop' and out[chip].get('form') != 'desktop'):
            out[chip] = row
    return [out[c] for c in sorted(out)]


def price(serve, cells):
    """{(id, fmt, ep, n, k, T): [(route, ns), ...]} for every cell asked, as the binary answers."""
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, newline='\n') as f:
        for c in cells:
            f.write('%s %s %s %d %d %d\n' % c)
        path = f.name
    try:
        run = subprocess.run([serve, 'route-analyzer', '--cells', path], capture_output=True, text=True)
    finally:
        os.unlink(path)
    if run.returncode != 0:
        sys.stderr.write(run.stderr)
        sys.exit('FAIL %s route-analyzer exited %d' % (serve, run.returncode))
    got = {}
    for ln in run.stdout.splitlines():
        q = ln.split()
        key = (q[0].lower(), q[1], q[2], int(q[3]), int(q[4]), int(q[5]))
        got.setdefault(key, [])
        if q[6] != '-':
            got[key].append((q[6], float(q[7])))
    return got


def refusals(serve, rows, bad):
    """The product's refusals, on the sm_89 board and an sm_80 one (no kernel facts)."""
    sm89 = boards(rows, (89,))[0]['id'].lower()
    sm80 = boards(rows, (80,))
    cells = {
        'odd_k': (sm89, 'q4k', 'store', 4096, 5200, 4),     # off Q4_K's rmma step (32): no rmma route
        'even_k': (sm89, 'q4k', 'store', 4096, 4096, 4),    # on it: rmma priced
        'off_block': (sm89, 'q4k', 'store', 4096, 5216, 4),  # whole steps, not whole superblocks: no route
        'r8_odd': (sm89, 'q4', 'store', 4096, 4112, 2),      # off R8's K step (32): no r8
        'r8_even': (sm89, 'q4', 'store', 4096, 4096, 2),     # on it: r8 priced
        'r8_big': (sm89, 'q4', 'store', 4096, 49152, 1),     # T 1 activation past 48 KB of shared memory: no r8
    }
    if not sm80:
        bad.append('refusal no_facts: gpu_facts.json holds no sm_80 board')
    else:
        cells['no_facts'] = (sm80[0]['id'].lower(), 'q4k', 'store', 4096, 4096, 1)
    got = price(serve, cells.values())
    routes = {name: [r for r, _ in got.get(c, [])] for name, c in cells.items()}
    checks = [
        ('odd_k', not any(r.startswith('rmma.') for r in routes['odd_k'])),
        ('even_k', 'rmma.m1.n1.w1x8' in routes['even_k']),
        ('off_block', routes['off_block'] == []),
        ('r8_odd', not any(r.startswith('r8.') for r in routes['r8_odd'])),
        ('r8_even', 'r8.w4r1' in routes['r8_even']),
        ('r8_big', not any(r.startswith('r8.') for r in routes['r8_big'])),
    ]
    if sm80:
        checks.append(('no_facts', routes['no_facts'] == []))
    for name, ok in checks:
        if not ok:
            bad.append('refusal %s %s: routes %s' % (name, cells[name][1:], routes[name][:8]))


def volta_calls(serve, rows, bad):
    """Volta's raced calls against their price: the mean of ln(price / time), all and by width and format."""
    board = next(r for r in rows if r['name'] == 'Quadro GV100')
    with open(os.path.join(ROOT, 'tools', 'fits', 'data', 'volta_hmma', 'calls.csv'), encoding='utf-8') as f:
        calls = [(r['format'], int(r['rows']), int(r['k']), int(r['tokens']), float(r['us'])) for r in csv.DictReader(f)]
    ident = str(board['id'])
    got = price(serve, [(ident, fmt, 'store', n, k, T) for fmt, n, k, T, _ in calls])
    off = {}
    for fmt, n, k, T, us in calls:
        prices = [p for r, p in got.get((ident.lower(), fmt, 'store', n, k, T), []) if r.startswith('rmma.')]
        if not prices:
            bad.append('gv100 %s %d x %d at %d: its raced call has no price' % (fmt, n, k, T))
            continue
        for group in ('all', '%d columns' % T, fmt):
            off.setdefault(group, []).append(math.log(min(prices) / 1000 / us))
    for group, at in off.items():
        level = sum(at) / len(at)
        scatter = math.sqrt(sum((x - level) ** 2 for x in at) / len(at))
        print('gv100 raced, %s: %d calls, level %+.0f %%, scatter %.0f %%' % (
            group, len(at), 100 * (math.exp(level) - 1), 100 * scatter))
        # A guard, set a little over what the price reaches: a law that loses its level again fails it.
        if abs(level) > (0.08 if group == 'all' else 0.15) or scatter > 0.18:
            bad.append('gv100 raced, %s: level %+.2f, scatter %.2f' % (group, level, scatter))


def main():
    serve = sys.argv[1]
    rows = gpu_rows()
    priced_boards = boards(rows, PRICED_CC)
    tabled = table_shapes(formats())
    shapes = sorted(tabled | set(NEW_SHAPES))
    cells = [(row, fmt, ep, n, k, T) for row in priced_boards for fmt, ep, n, k in shapes for T in range(1, 9)]
    got = price(serve, [(row['id'], fmt, ep, n, k, T) for row, fmt, ep, n, k, T in cells])
    bad, priced = [], 0
    volta_formats = {}
    for row, fmt, ep, n, k, T in cells:
        cc = int(row['cc'])
        key = (str(row['id']).lower(), fmt, ep, n, k, T)
        have = got.get(key)
        if not have:
            if (fmt, ep, n, k) in UNPRICED or (cc not in ROUTED_CC and (fmt, ep, n, k) in tabled):
                continue
            bad.append('%s %s: no priced route' % (row['name'], key[1:]))
            continue
        if cc == 70 and (fmt, ep, n, k) in tabled:
            volta_formats.setdefault(row['name'], set()).add(fmt)
        prices = [p for _, p in have]
        priced += len(prices)
        if not all(math.isfinite(p) and p > 0 for p in prices):
            bad.append('%s %s: a price not positive and finite: %s' % (row['name'], key[1:], have[:4]))
        elif prices != sorted(prices):
            bad.append('%s %s: not cheapest first: %s' % (row['name'], key[1:], have[:4]))
        if cc < 90 and any(CLUSTER.search(r) for r, _ in have):
            bad.append('%s %s: a cluster route below sm_90: %s' % (row['name'], key[1:], have[:4]))
    for row in priced_boards:
        if int(row['cc']) == 70:
            missing = set(VOLTA_FORMATS) - volta_formats.get(row['name'], set())
            if missing:
                bad.append('%s: no priced table cell of %s' % (row['name'], sorted(missing)))
    refusals(serve, rows, bad)
    volta_calls(serve, rows, bad)
    for b in bad[:40]:
        print('FAIL ' + b)
    print('%d boards x %d shapes x T 1-8: %d cells, %d prices, %d failures' % (len(priced_boards), len(shapes),
                                                                              len(cells), priced, len(bad)))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
