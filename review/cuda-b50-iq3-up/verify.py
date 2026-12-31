#!/usr/bin/env python3
"""From this directory run python3 verify.py > cells.csv. Summaries go to stderr.

A sample is an ABBA or BAAB quartet, in microseconds per graph node.
Before/after are medians of the two same-arm observations averaged within
each sample. Paired speedup is the median of those within-sample ratios.
Only proof/spread/B is primary. W measures the other legal split-8 control
against A on the same job list. A/W is paired separately. The conservative
speedup discounts A/B by max(1, A/W) in each primary cell. Equal weight per
layout and T. This checks recorded samples, not the exchangeability of GPUs.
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
RAW = 'b7c1ff72d0cb793fcdc1ea971fd87a8fbcfd6c8fc334f2aaac09feb6cf98b467'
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
        bank = json.loads(read('manifest.json'))['files']['up.bin']
        require(bank['sha256'] == RAW and bank['dims'] == [2816, 2048, 128] and
                bank['type'] == 18 and bank['bytes'] == 282591232, 'wrong tensor pin')

def expected(phase):
    for fmt in [0, 1]:
        if phase == 'screen':
            specs = [('spread', 2816, 2048, PILOT, 'SPT')]
        else:
            specs = [('spread', 2816, 2048, HOLD, 'BW')]
            specs += [(x, 2816, 2048, HOLD, 'B') for x in ('uniform', 'warm', 'relocated')]
            specs += [('synthetic'+str(k), k, 512, [1, 4, 16], 'B')
                      for k in (1024, 2048, 3072, 4096)]
        for label, h, n, tokens, arms in specs:
            for t in tokens:
                for arm in arms:
                    yield label, fmt, h, n, t, arm

def audit(phase, folder):
    name = folder.name
    label = phase + '/' + name
    log = (folder / 'test.log').read_text(encoding='utf-8', errors='replace')
    require('FAIL ' not in log and 'MISMATCH' not in log, label + ' errors')
    counts = [tuple(map(int, row)) for row in re.findall(
        r'cases=(\d+) checks=(\d+) mismatches=(\d+)', log)]
    expected_checks = ([(40, 240, 0), (10, 60, 0)] * 2 if phase == 'screen' else
                       ([(52, 208, 0)] * 2 + [(13, 52, 0)] + [(13, 26, 0)] * 3 +
                        [(3, 6, 0)] * 4) * 2)
    require(sorted(counts) == sorted(expected_checks), label + ' missing or failed byte checks')
    require(log.count('Loaded 282591232 IQ3 tensor bytes') == (4 if phase == 'screen' else 12),
            label + ' missing real input')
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
    print(label, f'{sum(c[1] for c in counts)} byte checks, {ns} samples per cell', file=sys.stderr)
    seed, = seeds
    summary = defaultdict(list)
    result = []
    for cell in sorted(groups):
        case, fmt, h, n, t, arm = cell
        layout = ['frag', 'published'][fmt]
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
    out.writerow('phase,gpu,workload,layout,k,n,t,arm,seed,samples,primary,before_us,after_us,'
                 'paired_speedup,wins,worst_sample_speedup,primary_vs_best'.split(','))
    out.writerows(all_rows)

if __name__ == '__main__':
    main()
