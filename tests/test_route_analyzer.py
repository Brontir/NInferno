"""The engine's route analyzer (src/ops/generic/route_analyzer.cpp, `ninferno-serve route-analyzer`) on the repo's facts:
for one board of every chip the analyzer prices (sm_70, sm_75, sm_86, sm_89, sm_120a), every A16 shape the route
tables list (store, add, SwiGLU) and a set of shapes no table lists (a new model's), at T 1-8: every price is a
positive finite number of nanoseconds, cheapest first, and off Volta (whose substitutes price only the formats their
kernel facts hold) every table shape's cell has at least one priced route (a new shape may have none: Q6_K at K 2880
is not a whole number of its 256-value blocks).

    python3 tests/test_route_analyzer.py <ninferno_route_analyzer_host or ninferno-serve>"""
import json
import math
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICED_CC = (70, 75, 86, 89, 120)
ROUTED_CC = (75, 86, 89, 120)  # every cell priced
# The formats the analyzer prices (route_analyzer.cpp kFormats, format_of_name).
FORMATS = ('q4k', 'q5k', 'q6k', 'q8', 'q3k', 'q2k', 'iq4xs', 'iq4nl', 'iq3s', 'iq3xxs', 'iq2s', 'iq2xs', 'iq2xxs',
           'iq1s', 'iq1m', 'q40', 'q41', 'q50', 'q51', 'bf16', 'fp8', 'fp8r32', 'nvfp4', 'q4', 'q5', 'q6')
# Shapes no route table lists (Inkling-2-Mini's decode projections, #1221; a long-K and a tiny-n call).
NEW_SHAPES = [('q8', 'store', 3072, 2304), ('q8', 'store', 1024, 2304), ('q8', 'store', 2304, 3072),
              ('q8', 'store', 384, 2304), ('q8', 'swiglu', 3072, 2304), ('bf16', 'store', 24, 2304),
              ('bf16', 'store', 2304, 64), ('bf16', 'store', 64, 4608), ('q4k', 'store', 7168, 18432),
              ('q6k', 'add', 2880, 2880), ('iq4xs', 'swiglu', 8192, 3072), ('q40', 'store', 4096, 4096),
              ('nvfp4', 'store', 5120, 5120)]


def table_shapes():
    seen = set()
    routes = os.path.join(ROOT, 'routes')
    for fn in sorted(os.listdir(routes)):
        if not fn.endswith('.json'):
            continue
        with open(os.path.join(routes, fn), encoding='utf-8') as f:
            for e in json.load(f).get('entries', []):
                if e.get('compute') == 'a16' and e['format'] in FORMATS:
                    seen.add((e['format'], e.get('epilogue', 'store'), int(e['n']), int(e['k'])))
    return seen


def boards():
    """The first desktop row (else the first row) of each chip of PRICED_CC in gpu_facts.json."""
    with open(os.path.join(ROOT, 'src', 'core', 'data', 'gpu_facts.json'), encoding='utf-8') as f:
        rows = json.load(f)['gpus']
    out = {}
    for row in rows:
        if not row.get('cc') or int(row['cc']) not in PRICED_CC or row.get('mma_slow'):
            continue
        chip = row['chip']
        if chip not in out or (row.get('form') == 'desktop' and out[chip].get('form') != 'desktop'):
            out[chip] = row
    return [out[c] for c in sorted(out)]


def main():
    serve = sys.argv[1]
    rows = boards()
    tabled = table_shapes()
    shapes = sorted(tabled | set(NEW_SHAPES))
    cells = [(row, fmt, ep, n, k, T) for row in rows for fmt, ep, n, k in shapes for T in range(1, 9)]
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, newline='\n') as f:
        for row, fmt, ep, n, k, T in cells:
            f.write('%s %s %s %d %d %d\n' % (row['id'], fmt, ep, n, k, T))
        path = f.name
    try:
        out = subprocess.run([serve, 'route-analyzer', '--cells', path], capture_output=True, text=True,
                             check=True).stdout
    finally:
        os.unlink(path)
    got = {}
    for ln in out.splitlines():
        q = ln.split()
        key = (q[0].lower(), q[1], q[2], int(q[3]), int(q[4]), int(q[5]))
        got.setdefault(key, [])
        if q[6] != '-':
            got[key].append((q[6], float(q[7])))
    bad, priced = [], 0
    for row, fmt, ep, n, k, T in cells:
        key = (str(row['id']).lower(), fmt, ep, n, k, T)
        have = got.get(key)
        if not have:
            if int(row['cc']) not in ROUTED_CC or (fmt, ep, n, k) not in tabled:
                continue
            bad.append('%s %s: no priced route' % (row['name'], key[1:]))
            continue
        prices = [p for _, p in have]
        priced += len(prices)
        if not all(math.isfinite(p) and p > 0 for p in prices):
            bad.append('%s %s: a price not positive and finite: %s' % (row['name'], key[1:], have[:4]))
        elif prices != sorted(prices):
            bad.append('%s %s: not cheapest first: %s' % (row['name'], key[1:], have[:4]))
    for b in bad[:40]:
        print('FAIL ' + b)
    print('%d boards x %d shapes x T 1-8: %d cells, %d prices, %d failures' % (len(rows), len(shapes), len(cells),
                                                                              priced, len(bad)))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
