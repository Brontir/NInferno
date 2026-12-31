#!/usr/bin/env python3
"""Check all archived quartets and write cell medians as LF CSV to stdout."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median, geometric_mean
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
BANKS = {'q3616': (2048, 512, 256, 0), 'gemma': (2816, 704, 128, 1),
         'ink': (2304, 1152, 128, 4)}
SEEDS = {'screen': (24801, 5), 'followup': (24807, 5), 'proof': (28463, 7)}
HEADER = 'fmt,h,f,t,act,layout,jobs,arm,sample,a1_us,b1_us,b2_us,a2_us,skew,seed,real'
PINS = {
    "q3616": [
        "a483e9e6cbd595906af30beda3187c2663a1118c",
        "eb0a96097d400cef38b09e23eecaaa64da01a478dc2b984bea72e07d1abec53a",
        "2a327261f3bf2d4fba3703c3b559ffed621c6317db3437d0aa98a0a5308f3241"
    ],
    "gemma": [
        "c099eb48e663fd284577b04978a94ffccb261841",
        "82c4ed724d2aa1e4dcc8eec46ff4e3c2674065ed58d538f791e63aa819fec2c0",
        "14ca7f15694f09580510cae3a081db107a4303bed21e259b37e01700eb98b785"
    ],
    "ink": [
        "8078d149286eec7193795413b9e0643da6d11fa1",
        "c5a9c0e815374e79fc9a44a70ff7b2db51dcc033593d6ec5dfc8f4eda64df729",
        "e623bdc529531e41197bc4e92d67021c2a55cbf72514420bc3eb48ad5b37ed0c"
    ]
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def inspect(phase):
    with tarfile.open(ROOT / 'kits' / (phase + '.tgz'), 'r:gz') as archive:
        def read(name):
            item = archive.getmember(name)
            require(item.isfile(), 'non-file kit member')
            return archive.extractfile(item).read()
        checked = {'files.sha256'}
        for row in read('files.sha256').decode().splitlines():
            checksum, name = row.split('  ', 1)
            require(sha256(read(name)).hexdigest() == checksum, phase + ' checksum: ' + name)
            checked.add(name)
        require(len(checked) == len(archive.getnames()) and checked == set(archive.getnames()),
                phase + ': duplicate or extra files')
        for label in BANKS if phase == 'proof' else ['q3616']:
            k, f, e, _ = BANKS[label]
            prefix = label + '/' if phase == 'proof' else ''
            pin = json.loads(read(prefix + 'manifest.json'))
            require(pin['revision'] == PINS[label][0], 'unexpected revision')
            for i, tensor in enumerate(['gate.bin', 'up.bin']):
                spec = pin['files'][tensor]
                require(spec['sha256'] == PINS[label][1+i] and
                        spec['bytes'] == k*f*e//256*82 and spec['dims'] == [k, f, e]
                        and spec.get('type', pin.get('type')) == 22,
                        phase + ' unexpected bank ' + label)


def expected(phase):
    if phase == 'screen':
        plans = [('q3616', 'spread', 64, [1280, 2048, 4096], 'BCDEFGHWP')]
    elif phase == 'followup':
        plans = [('q3616', 'spread', 64, [1280, 2048, 4096, 8192], 'DEHIJRSUVXW'),
                 ('q3616', 'balanced', 64, [2048, 4096], 'DEHIJRSUVXW')]
    else:
        plans = []
        for bank, (_, _, e, _) in BANKS.items():
            plans += [(bank, 'spread', 32, [2*e, 3*e, 4*e], 'BWP'),
                      (bank, 'spread', 64, [5*e, 8*e, 16*e, 32*e], 'BWP'),
                      (bank, 'balanced', 64, [8*e, 16*e], 'B'),
                      (bank, 'uniform', 64, [5*e, 16*e], 'B')]
        plans += [('q3616', 'long', 64, [36864], 'BW')]
        plans += [('synthetic'+str(k), 'synthetic', 64, [640, 2048], 'BW')
                  for k in (512, 1024, 1536, 3072, 4096)]
    for bank, workload, width, tokens, arms in plans:
        for t in tokens:
            for arm in arms:
                yield (bank, workload, width, t, arm)


def audit(build, folder):
    phase = 'proof'
    label = build + '/' + folder.name
    seed, ns = SEEDS[phase]
    log = (folder/'test.log').read_text(encoding='utf-8', errors='replace')
    for version in ('13.4.59', '12.8.93'):
        require('V'+version in log, label + ' compiler version')
    with tarfile.open(ROOT/'kits/both.tgz') as archive:
        for url, size, digest in json.loads(archive.extractfile('pins.json').read()):
            require('verified ' + url.split('/')[-1] + ' ' + digest in log, label + ' wheel checksum')
    install, first = log.split('RUN cuda128')
    first, second = first.split('RUN cuda134')
    log = install + (first if build == 'cuda128' else second)
    require('FAIL ' not in log and 'MISMATCH' not in log, label + ' errors')
    counts = [tuple(map(int, row)) for row in re.findall(
        r'cases=(\d+) checks=(\d+) mismatches=(\d+)', log)]
    expected_counts = {'screen': [(8, 72, 0), (3, 27, 0)],
                       'followup': [(8, 88, 0), (4, 44, 0), (2, 22, 0)],
                       'proof': ([(8, 24, 0)]*2+[(3, 9, 0), (4, 12, 0)]+[(2, 2, 0)]*2)*3+
                                [(1, 2, 0)]+[(2, 4, 0)]*5}
    require(Counter(counts) == Counter(expected_counts[phase]), label + ' checks')
    require(set(re.findall(r'arms=\w+ samples=(\d+)', log)) == {str(ns)}, label + ' ns')
    for bank in BANKS if phase == 'proof' else ['q3616']:
        k, f, e, _ = BANKS[bank]
        n = k*f*e//256*82
        loads = (7 if bank == 'q3616' else 6) if phase == 'proof' else len(counts)
        for i, tensor in enumerate(['gate', 'up']):
            line = f'verified {tensor}.bin {n} {PINS[bank][1+i]}'
            require(log.count(line) == 1, label + ' unverified ' + bank)
            require(log.count(f'Loaded {n} raw IQ2_S bytes for {tensor}') == loads,
                    label + ' load count ' + bank)
    groups = defaultdict(dict)
    jobs = {}
    with (folder/(build+'.csv')).open(newline='', encoding='utf-8') as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == (('bank,case,width,' if phase == 'proof' else '') +
                                    HEADER).split(','), label + ' columns')
        for r in rows:
            skew = int(r['skew'])
            bank = r.get('bank', 'q3616')
            workload = r.get('case', 'balanced' if skew == 2 else 'spread')
            width = int(r.get('width', 64))
            t, arm, ix = int(r['t']), r['arm'], int(r['sample'])
            cell = (bank, workload, width, t, arm)
            require(None not in r and ix not in groups[cell], label + ' malformed sample')
            geom = BANKS[bank] if bank in BANKS else (int(bank[9:]), 256, 128, 0)
            k, n, e, activation = geom
            require((int(r['h']), int(r['f']), int(r['act'])) == (k, n, activation)
                    and int(r['real']) == (bank in BANKS)
                    and int(r['seed']) == seed and int(r['fmt']) == int(r['layout']) == 0
                    and skew == {'uniform': 0, 'balanced': 2}.get(workload, 1),
                    label + ' metadata ' + str(cell))
            job = int(r['jobs'])
            require(job == jobs.setdefault(cell[:-1], job)
                    and (t*8 + width - 1)//width <= job <= (t*8 + width - 1)//width + e,
                    label + ' job count')
            a1, a2, b1, b2 = (float(r[key+'_us']) for key in ('a1', 'a2', 'b1', 'b2'))
            require(all(math.isfinite(x) and x > 0 for x in (a1, a2, b1, b2)), label + ' time')
            groups[cell][ix] = ((a1+a2)/2, (b1+b2)/2, (a1+a2)/(b1+b2))
    require(set(groups) == set(expected(phase)), label + ' missing or extra cell')
    require(all(set(v) == set(range(ns)) for v in groups.values()), label + ' sample count')
    print(label, f'{sum(c[1] for c in counts)} exact checks, {ns} samples', file=sys.stderr)
    result = []
    summary = defaultdict(list)
    for cell in sorted(groups):
        bank, workload, width, t, arm = cell
        av, bv, ratios = zip(*groups[cell].values())
        before, after, speed = median(av), median(bv), median(ratios)
        controls = [1.]
        for other in 'WP':
            key = cell[:-1]+(other,)
            if key in groups:
                controls.append(median(x[2] for x in groups[key].values()))
        control = max(controls)
        adjusted = speed / control
        primary = phase == 'proof' and arm == 'B' and workload == 'spread'
        if arm not in 'WP':
            summary[(workload, arm)].append((adjusted, bank, width, t, before, after))
        result.append([build, folder.name, bank, workload, width, t, jobs[cell[:-1]], arm,
                       seed, ns, int(primary), f'{before:.7f}', f'{after:.7f}', f'{speed:.7f}',
                       sum(x > 1 for x in ratios), f'{min(ratios):.7f}', f'{control:.7f}',
                       f'{adjusted:.7f}' if arm not in 'WP' else ''])
    for (workload, arm), items in sorted(summary.items()):
        ratios = [r[0] for r in items]
        worst, bank, width, t, before, after = min(items)
        print(f'{label} {arm}/{workload} GM {geometric_mean(ratios):.5f}x, '
              f'>=1.05x {sum(v >= 1.05 for v in ratios)}/{len(ratios)}, '
              f'losses {sum(v < 1 for v in ratios)}, min {worst:.5f}x '
              f'({bank}, job={width}, T={t}, A {before:.3f} -> {after:.3f} us)',
              file=sys.stderr)
    return result


def main():
    records = []
    inspect('proof')
    with tarfile.open(ROOT/'kits/both.tgz') as bundle, tarfile.open(ROOT/'kits/proof.tgz') as old:
        for n in old.getnames():
            require(old.extractfile(n).read() == bundle.extractfile(n).read(), 'different kit ' + n)
    folders = sorted((ROOT/'samples').glob('RTX_*'))
    require(folders, 'no samples')
    for folder in folders:
        for build in ('cuda128', 'cuda134'):
            records.extend(audit(build, folder))
    sys.stdout.reconfigure(newline='')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('compiler,gpu,bank,workload,width,t,jobs,arm,seed,samples,primary,before_us,'
                 'after_us,paired_speedup,wins,worst_sample_speedup,best_control_speedup,'
                 'vs_best'.split(','))
    out.writerows(records)


if __name__ == '__main__':
    main()
