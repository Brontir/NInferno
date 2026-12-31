"""Offline audit for the grouped BF16 and FP8 prompt measurements."""
import csv
import hashlib
import math
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean

ROOT = Path(__file__).resolve().parent
RUNS = {'pilot': ['RTX_3090', 'RTX_4090', 'RTX_5080', 'RTX_5090'], 'share': ['RTX_3090', 'RTX_5080', 'RTX_5090'], 'fp8': ['RTX_3090', 'RTX_4090', 'RTX_5080'], 'proof': ['RTX_3090', 'RTX_4090', 'RTX_5080', 'RTX_5090'], 'proof8': ['RTX_3090', 'RTX_4090', 'RTX_5080', 'RTX_5090'], 'proofb': ['RTX_4090', 'RTX_5080', 'RTX_3090', 'RTX_5090']}
PHASES = {
    # seed, rounds, arms, comparisons per geometry, geometries
    'pilot': (51101, 7, 'ABCDEFG', 162, 2),
    'share': (51103, 7, 'ABCDEFG', 186, 3),
    'fp8': (51105, 7, 'ABCDEF', 135, 2),
    'proof': (62041, 9, 'ABCD', 125, 4),
    'proof8': (62043, 9, 'ABCDE', 255, 4),
    'proofb': (62047, 9, 'ABCD', 231, 4),
}
KITS = {'pilot': 'f09630f386abade81564467afbc47e119bb04e93a8811ed68daf55a09b0ebd7d', 'share': '3789f6382626e4da50cd7a84e218075a0d5f5c6cc681232f09957279dbddeb55', 'fp8': '663b71b85fac3fdc13bfb0c27065dd8a25a7b3a61448b6cbbb94a888d3e28403', 'proof': '4605ebbcdca23b950a82f835e66721a2cd9345b015b6fef1febeb236f36421a4', 'proof8': 'd6a195132d3121921e161e7b438fb05f4ef12b9cb7db9cdd9ff49fdc4cfe8b23', 'proofb': 'da77f02db6e9ba4a072bff81f7e88e16d91d94a6f710a37a5bac107a0bd3069e'}
SM = {'RTX_3090': '86', 'RTX_4090': '89', 'RTX_5080': '120', 'RTX_5090': '120'}


def check(test, *msg):
    if not test:
        raise ValueError(msg)


def verify_kit(name):
    path = ROOT / 'kits' / (name + '.tgz')
    check(hashlib.sha256(path.read_bytes()).hexdigest() == KITS[name], name, 'digest')
    with tarfile.open(path, 'r:gz') as archive:
        members = archive.getmembers()
        files = {f.name: archive.extractfile(f).read() for f in members if f.isfile()}
        check(len(members) == len(files), name, 'duplicate or non-file')
    sums = files.pop('files.sha256').decode().splitlines()
    for f in files:
        check('..' not in f and not f.startswith('/'), name, f)
    expected = [hashlib.sha256(buf).hexdigest() + '  ' + f for f, buf in files.items()]
    check(sorted(sums) == sorted(expected), name, 'file inventory')


def per_block(w, n, kv, swept, at_once):
    # The launch may use fewer blocks at once if storage limits it.
    def begin(i):
        return 16 * (i + max(0, i - 8)) - (4 * min(3, kv - 1) if i > 1 else 0)
    blocks = 1
    while begin(blocks) * 64 < n:
        blocks += 1
    check((w == swept and at_once == 0) or (w > swept and 0 < at_once <= blocks), 'chunks')
    return blocks


def cases(name):
    geometries = [(16, 4), (16, 2), (24, 4), (8, 2)][:PHASES[name][-1]]
    widths = [17, 33, 64, 96] if name not in ('pilot', 'fp8') else [17, 32, 64, 96]
    prefix = ([0, 527, 2048, 4089, 8192] if name.startswith('proof') else
              [0, 512, 2048, 8192] if name == 'share' else [512, 2048, 8192])
    return {(q, kv, mode, w, h) for q, kv in geometries for mode in [0, 1]
            for w in ([17, 64] if mode else widths)
            for h in ([2048, 8192] if mode else prefix)}


def read(name, gpu):
    seed, rounds, arms, checks, ngeom = PHASES[name]
    folder = ROOT / 'samples' / name / gpu
    log = (folder / 'test.log').read_text(encoding='utf-8')
    d = re.search(r'device=(.+) sms=(\d+) sm=(\d+) samples=(\d+) seed=(\d+)', log)
    check(d and gpu[-4:] in d[1] and d[3] == SM[gpu] and int(d[4]) == rounds
          and int(d[5]) == seed, gpu, name, 'log header')
    sms = int(d[2])
    shapes = cases(name)
    prefix = ('24 timed, 53 audits' if name.startswith('proof') else
              '31 shapes' if name == 'share' else '27 shapes')
    matches = re.findall(r'^PASS (\d+)/(\d+) heads, ' + prefix + r', (\d+) byte comparisons', log, re.M)
    check(len(matches) == ngeom and {(int(q), int(k), int(n)) for q, k, n in matches} ==
          {(q, k, checks) for q, k, *_ in shapes} and 'FAIL' not in log, gpu, name, 'audits')
    seen = defaultdict(lambda: defaultdict(dict))
    info = {}
    fp8 = name in ('fp8', 'proof8')
    with open(folder / 'run.csv', newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            q, kv, mode, w, n, swept, half_slots, at_once = (
                int(r[k]) for k in ('hq', 'hkv', 'mode', 'w', 'keys', 'swept', 'half_slots', 'at_once'))
            key = q, kv, mode, w, n - w
            check(key in shapes and int(r['seed']) == seed and int(r['nodes']) ==
                  (4 if n <= 4096 else 2), key, 'shape')
            check(0 <= swept <= w and 0 <= half_slots <= math.ceil(swept / 64), key, 'schedule')
            blocks = per_block(w, n, kv, swept, at_once)
            slots = (q // kv) * (w - swept)
            grid = math.ceil(slots / 32) * kv * at_once
            few = math.ceil(slots / 64) * kv * at_once <= sms * (2 if at_once == 1 else 1)
            eligible = int(at_once > 0 and grid <= sms and (fp8 or few))
            expected = (eligible if name == 'fp8' else 0 if name == 'proof8' else
                        int(few and (at_once > 0 or not name.startswith('proof'))))
            check(int(r['few']) == expected and int(r.get('grid', grid)) == grid
                  and int(r.get('paired', eligible)) == eligible, key, 'eligibility')
            schedule = swept, half_slots, blocks, at_once, grid, eligible
            check(info.setdefault(key, schedule) == schedule, key, 'different schedule')
            arm, i = r['arm'], int(r['sample'])
            check(arm in arms and 0 <= i < rounds and arm not in seen[key][i], key, arm, 'sample')
            a, b = float(r['first']), float(r['last'])
            check(all(math.isfinite(x) and x > 0 for x in (a, b)), 'invalid event')
            seen[key][i][arm] = (a + b) / 2
    check(set(seen) == shapes, gpu, name, 'missing case')
    for key, times in sorted(seen.items()):
        check(len(times) == rounds and all(set(t) == set(arms) for t in times.values()), key, 'incomplete')
        med = {arm: median(t[arm] for t in times.values()) for arm in arms}
        ratio = {arm: median(t['A'] / t[arm] for t in times.values()) for arm in arms}
        controls = {'pilot': 'AB', 'share': 'AB', 'fp8': 'ABC',
                    'proof': 'AC', 'proof8': 'ACE', 'proofb': 'AC'}[name]
        winner = max(controls, key=ratio.get)
        for arm in arms:
            base = 'C' if name == 'proof8' and arm == 'D' else 'A'
            directly = median(t[base] / t[arm] for t in times.values())
            best = median(t[winner] / t[arm] for t in times.values())
            yield (name, gpu, *key, sms, *info[key], arm, rounds, med['A'], med[arm],
                   ratio[arm], base, med[base], directly, winner, med[winner], best,
                   sum(t[winner] > t[arm] for t in times.values()))


def main():
    sys.stdout.reconfigure(newline='')
    out = csv.writer(sys.stdout, lineterminator='\n')
    fields = ('phase gpu hq hkv mode width prefix sms swept half_slots blocks at_once grid eligible '
              'arm samples a_us arm_us vs_a baseline before_us vs_baseline best best_us vs_best wins').split()
    out.writerow(fields)
    groups = defaultdict(list)
    for name in PHASES:
        verify_kit(name)
        for gpu in RUNS[name]:
            for row in read(name, gpu):
                out.writerow([f'{v:.8f}' if isinstance(v, float) else v for v in row])
                r = dict(zip(fields, row))
                if name in ('proof8', 'proofb') and r['arm'] in 'BD':
                    for label in ('ALL', gpu):
                        groups[name, label, r['eligible'], r['arm']].append(r)
    for group, records in sorted(groups.items()):
        best = [r['vs_best'] for r in records]
        direct = [r['vs_baseline'] for r in records]
        print(*group, 'n=%d vs_base=%.4f worst=%.4f vs_best=%.4f min=%.4f >=5%%=%d'
              % (len(records), geometric_mean(direct), min(direct), geometric_mean(best), min(best),
                 sum(t >= 1.05 for t in best)), file=sys.stderr)


if __name__ == '__main__':
    main()
