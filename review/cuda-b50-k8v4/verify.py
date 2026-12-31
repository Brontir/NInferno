"""Reduce the four K8V4 isolated CUDA graph sweeps using Python 3.9+."""
from pathlib import Path
from statistics import median, geometric_mean as gm
from collections import defaultdict
import csv
import sys
import re
import math

PHASES = {
    # seed, paired trials, candidates incl the two controls, checks per geometry,
    # shapes incl untimed checks, highlighted arm
    'pilot': (72413, 7, 'ABCDEFGH', 161, 23, 'H'),
    'next': (80497, 7, 'ABCDEFGH', 203, 29, 'D'),
    'confirm': (60089, 9, 'ABC', 132, 84, 'C'),
    'live': (74729, 9, 'ABC', 72, 36, 'C'),
}
GEOMETRY = ((16, 2), (24, 4), (8, 2), (16, 4))
MODES = ('rows', 'cached', 'append')


def check(ok, why):
    if not ok:
        raise ValueError(why)


def shapes(phase):
    widths = (128, 257, 512, 1024, 2048, 4096)
    if phase != 'pilot':
        widths += (96, 193)
    histories = (0, 8192) if phase == 'live' else (0, 4096, 16384)
    pairs = [(w, w + h) for w in widths for h in histories]
    if phase == 'live':
        pairs.extend((w, w + 2037) for w in (385, 1536))
    if phase == 'confirm':
        pairs.extend((w, w + h) for w in (385, 768, 1536, 2816) for h in (0, 2037, 7911))
    return pairs


def partition(q, w, n, sms):
    blocks = q * ((w + 127) // 128)
    waves, target = (blocks + sms - 1) // sms, 1
    for p in range(2, 9):
        nxt = (blocks * p + sms - 1) // sms
        if nxt * target < waves * p:
            waves, target = nxt, p
    return min(target, (n + 511) // 512)


def reduce(path, phase):
    seed, trials, arms, comparisons, cases, chosen = PHASES[phase]
    geos = GEOMETRY[:2] if phase in ('pilot', 'next') else GEOMETRY
    modes = (1, 2) if phase == 'live' else (0,)
    log = (path / 'test.log').read_text('utf-8')
    match = re.findall(r'^device=.+ sms=(\d+) sm=(\d+) samples=(\d+) seed=(\d+)$', log, re.M)
    check(len(match) == 1, (path, 'device line'))
    sms, arch, samples, actual_seed = map(int, match[0])
    check(samples == trials and actual_seed == seed, (path, 'seed or trials'))
    for q, k in geos:
        message = f'PASS {q}/{k} heads, {cases} shapes, {comparisons} byte comparisons of all partials and guard words'
        check(log.count(message) == 1 and 'FAIL' not in log, (path, 'validation', q, k))
    raw = defaultdict(lambda: defaultdict(dict))
    expected = {(m, q, k, w, n) for m in modes for q, k in geos for w, n in shapes(phase)}
    with (path / 'run.csv').open(newline='', encoding='ascii') as fp:
        for x in csv.DictReader(fp):
            m = int(x.get('mode', '0'))
            q, k, w, n, p, nodes, sample = (int(x[f]) for f in ('hq', 'hkv', 'w', 'keys', 'splits', 'nodes', 'sample'))
            arm = x['arm']
            key = (m, q, k, w, n)
            check(key in expected and p == partition(q, w, n, sms), (path, key, p))
            check(int(x['seed']) == seed and nodes == (4 if n <= 4096 else 2), (path, key, 'metadata'))
            check(0 <= sample < trials and arm in arms and arm not in raw[key][sample], (path, key, sample, arm))
            pair = tuple(float(x[f]) for f in ('first', 'last'))
            check(all(math.isfinite(v) and v > 0 for v in pair), (path, key, pair))
            raw[key][sample][arm] = sum(pair) / 2
    check(set(raw) == expected, (path, 'missing shapes', expected - set(raw)))
    for key in sorted(raw):
        m, q, k, w, n = key
        p = partition(q, w, n, sms)
        samples = raw[key]
        check(len(samples) == trials and all(set(t) == set(arms) for t in samples.values()), (path, key, 'trials'))
        tile = 64 if q * ((w + 63) // 64) * p <= sms and phase in ('confirm', 'live') else 128
        for arm in arms:
            parts = []
            for t in samples.values():
                a, b, c = t['A'], min(t['A'], t['B']), t[arm]
                parts.append((a, t['B'], b, c, a / c, b / c, a - c, b - c))
            a, alt, b, c, x, y, da, db = map(median, zip(*parts))
            yield dict(phase=phase, device=path.name, sm=arch, sms=sms, mode=MODES[m],
                       hq=q, hkv=k, width=w, keys=n, splits=p, arm=arm,
                       tile=128 if arm == 'A' else 64 if arm == 'B' else tile,
                       current_us=a, forced64_us=alt, best_us=b, arm_us=c,
                       over_current=x, over_best=y, saved_us=da, saved_best_us=db,
                       wins_current=sum(t[4] > 1 for t in parts), wins_best=sum(t[5] > 1 for t in parts))


def summary(items):
    def col(k):
        return [v[k] for v in items]
    x, y = col('over_current'), col('over_best')
    return (len(x), *[gm(col(k)) for k in ('current_us', 'best_us', 'arm_us')], gm(x), gm(y),
            min(x), min(y), sum(v < 1 for v in x), sum(v < 1 for v in y),
            sum(v < 0.99 for v in x), sum(v < 0.99 for v in y), sum(col('saved_us')))


def main(root):
    out = None
    for phase in PHASES:
        items = []
        for path in sorted((root / phase).glob('RTX_*')):
            rows = list(reduce(path, phase))
            if out is None:
                out = csv.DictWriter(sys.stdout, rows[0], lineterminator='\n')
                out.writeheader()
            out.writerows(rows)
            picked = [r for r in rows if r['arm'] == PHASES[phase][-1]]
            items.extend(picked)
            print(phase, path.name, '%3d %.2f/%.2f -> %.2f us, %.4fx/%.4fx, min %.4f/%.4f, losses %d/%d, >1%% %d/%d, sum saved %.2f us' % summary(picked), file=sys.stderr)
        if items:
            print(phase, 'all', '%3d %.2f/%.2f -> %.2f us, %.4fx/%.4fx, min %.4f/%.4f, losses %d/%d, >1%% %d/%d, sum saved %.2f us' % summary(items), file=sys.stderr)
    check(out is not None, 'no input data')


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / 'samples')
