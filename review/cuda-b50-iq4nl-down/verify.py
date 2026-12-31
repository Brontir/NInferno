#!/usr/bin/env python3
"""From this directory run python3 verify.py > cells.csv. Summaries go to stderr.

A sample is an ABBA or BAAB quartet, in microseconds per graph node.
Before/after are medians of the two same-arm observations averaged within
each sample. Paired speedup is the median of those within-sample ratios.
Only proof/spread/B is primary. W measures the other same-split control
against A on the same job list. A/W is paired separately. The conservative
speedup discounts A/B by max(1, A/W) in each primary cell. Equal weight per
shape and T. This checks recorded samples, not the exchangeability of GPUs.
"""
import csv
import hashlib
import json
import math
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parent
BANKS = {
    704: ('gemma', 2816, 0, 'bf4b55b8f614c95c9a9ec261ad5409349734be80e4b4e550184c73ec27c89421'),
    1152: ('ink', 2304, 0, 'd43c06037439696bfdc8048356bb4db0702194ff83baac8831eee36a4a3d0ba6'),
    1856: ('nemo', 2688, 1, '995a34d9692ff94e424bca21a997117fc29c76085c9f711f196b8726158819b1'),
}
PILOT = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
HOLD = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48]
HEADER = 'fmt,h,f,t,hot,warm,arm,sample,a1_us,b1_us,b2_us,a2_us,base,skew,seed'
def require(ok, message):
    if not ok:
        raise ValueError(message)

def inspect_kit(phase):
    path = ROOT / 'kits' / (phase + '.tgz')
    with tarfile.open(path, 'r:gz') as f:
        names = f.getnames()
        require(len(names) == len(set(names)), 'duplicate archive member')
        def read(name):
            item = f.getmember(name)
            require(item.isfile(), 'non-file kit member')
            return f.extractfile(item).read()
        checked = {'files.sha256'}
        for line in read('files.sha256').decode().splitlines():
            sha, name = line.split('  ', 1)
            require(hashlib.sha256(read(name)).hexdigest() == sha, f'{phase} kit: {name}')
            checked.add(name)
        require(checked == set(names), 'unlisted kit member')
        if phase == 'proof':
            for k, (label, n, fmt, checksum) in BANKS.items():
                manifest = json.loads(read(label + '/manifest.json'))
                bank = manifest['files']['down.bin']
                require(bank['sha256'] == checksum and bank['dims'] == [k, n, 128] and
                        bank['type'] == 20 and bank['bytes'] == k*n*128//32*18 and
                        manifest['top_k'] == (6 if fmt else 8), 'wrong tensor pin')


def expected(phase):
    for k, (label, n, fmt, checksum) in BANKS.items():
        if phase == 'screen':
            specs = [('spread', PILOT, 'RBLW')]
        else:
            specs = [('spread', HOLD, 'BWU')]
            specs += [(x, HOLD, 'B') for x in ('uniform', 'warm', 'relocated')]
        for case, tokens, arms in specs:
            for t in tokens:
                for arm in arms:
                    yield case, fmt, k, n, t, arm
    if phase == 'proof':
        for k in (512, 576, 960, 1024, 1088, 1536, 1984, 2048):
            for t in (1, 4, 16):
                yield 'synthetic', 0, k, 1024, t, 'B'


def audit(phase, folder):
    name = folder.name
    label = phase + '/' + name
    log = (folder / 'test.log').read_text(encoding='utf-8', errors='replace')
    require('FAIL ' not in log and 'MISMATCH' not in log, label + ' errors')
    counts = [tuple(map(int, row)) for row in re.findall(
        r'cases=(\d+) checks=(\d+) mismatches=(\d+)', log)]
    expected_checks = ([(24, 192, 0), (10, 80, 0)] * 3 if phase == 'screen' else
                       ([(78, 468, 0)] * 2 + [(13, 78, 0)] + [(13, 26, 0)] * 3) * 3 +
                       [(3, 6, 0)] * 8)
    require(sorted(counts) == sorted(expected_checks), label + ' missing or failed byte checks')
    for k, (_, n, _, checksum) in BANKS.items():
        tensor_bytes = k * n * 128 // 32 * 18
        if phase == 'proof':
            require(log.count(f'verified down.bin {tensor_bytes} {checksum}') == 1,
                    label + ' absent tensor digest')
        require(log.count(f'Loaded {tensor_bytes} IQ4_NL tensor bytes') ==
                (0 if phase == 'screen' else 6), label + ' missing real input')
    nset = set(map(int, re.findall(r'arms=\w+ samples=(\d+)', log)))
    require(len(nset) == 1, label + ' mixed or absent sample count')
    ns, = nset
    require(ns >= 3 and ns % 2, label + ' expected odd sample count')
    groups = defaultdict(dict)
    seeds = set()
    with (folder / 'run.csv').open(newline='', encoding='utf-8') as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == (('' if phase == 'screen' else 'case,') + HEADER).split(','),
                label + ' wrong CSV columns')
        for r in rows:
            case = r.get('case', 'spread')
            cell = (case, int(r['fmt']), int(r['h']), int(r['f']), int(r['t']), r['arm'])
            idx = int(r['sample'])
            require(None not in r and idx not in groups[cell], label + ' malformed or duplicate sample')
            require(r['base'] == 'A' and int(r['hot']) == int(r['warm']) == (case == 'warm') and
                    int(r['skew']) == (case not in ('warm', 'uniform')), label + ' wrong plan')
            seeds.add(int(r['seed']))
            a1, a2, b1, b2 = (float(r[k+'_us']) for k in ('a1', 'a2', 'b1', 'b2'))
            require(all(math.isfinite(x) and x > 0 for x in (a1, a2, b1, b2)), label + ' invalid time')
            groups[cell][idx] = ((a1+a2)/2, (b1+b2)/2, (a1+a2)/(b1+b2))
    require(len(seeds) == 1 and set(groups) == set(expected(phase)), label + ' missing or extra cell')
    require(all(set(g) == set(range(ns)) for g in groups.values()), label + ' missing sample')
    expected_seed = 63189 if phase == 'screen' else 89154
    require(seeds == {expected_seed}, label + ' unexpected seed')
    print(label, f'{sum(c[1] for c in counts)} byte checks, {ns} samples per cell', file=sys.stderr)
    seed, = seeds
    summary = defaultdict(list)
    result = []
    for cell in sorted(groups):
        case, fmt, h, n, t, arm = cell
        layout = BANKS[h][0] if phase == 'proof' and h in BANKS else 'synthetic'
        av, bv, ratios = zip(*groups[cell].values())
        before, after, speed = median(av), median(bv), median(ratios)
        primary = phase == 'proof' and case == 'spread' and arm == 'B'
        control = 1.0
        if primary:
            control = max(1., median(v[2] for v in groups[cell[:-1]+('W',)].values()))
        adj = speed / control
        if arm != 'W':
            summary[(arm, case if not case.startswith('synthetic') else 'synthetic')].append(
                (adj, layout, h, t, before, after))
        result.append([phase, name, case, layout, h, n, t, arm, seed, ns, int(primary),
                       f'{before:.7f}', f'{after:.7f}', f'{speed:.7f}', sum(r > 1 for r in ratios),
                       f'{min(ratios):.7f}', f'{adj:.7f}' if primary else ''])
    for (arm, case), rows in sorted(summary.items()):
        r = [x[0] for x in rows]
        worst, layout, h, t, before, after = min(rows)
        print(f'{label} {arm}/{case} GM {geometric_mean(r):.5f}x, '
              f'>=1.05x {sum(v >= 1.05 for v in r)}/{len(r)}, losses {sum(v < 1 for v in r)}, '
              f'min {worst:.5f}x ({layout}, K={h}, T={t}, A {before:.3f} -> {after:.3f} us)',
              file=sys.stderr)
    if phase == 'proof':
        for h, (model, n, fmt, _) in BANKS.items():
            items = [x for x in result if x[10] and x[4] == h]
            speed = geometric_mean(float(x[-1]) for x in items)
            prev = median(float(x[11]) for x in items)
            next_ = median(float(x[12]) for x in items)
            print(f'{label} {model} spread: median cell {prev:.3f} -> {next_:.3f} us, '
                  f'{speed:.5f}x against best same-split', file=sys.stderr)
    return result

def main():
    all_rows = []
    for phase in ('screen', 'proof'):
        inspect_kit(phase)
        folders = sorted((ROOT / 'samples' / phase).glob('RTX_*'))
        require(folders, 'no '+phase+' samples')
        for d in folders:
            all_rows.extend(audit(phase, d))
    sys.stdout.reconfigure(newline='')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('phase,gpu,workload,bank,k,n,t,arm,seed,samples,primary,before_us,after_us,'
                 'paired_speedup,wins,worst_sample_speedup,primary_vs_best'.split(','))
    out.writerows(all_rows)

if __name__ == '__main__':
    main()
