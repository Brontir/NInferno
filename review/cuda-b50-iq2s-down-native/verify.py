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
IQ2 = True
BANKS = {'xs12': (512, 2048, 256, 0), 'xxs28': (512, 2048, 256, 0)}
HEADER = 'fmt,h,f,t,width,layout,jobs,arm,sample,a1_us,b1_us,b2_us,a2_us,skew,seed,real'
CONTROLS = 'WPST'
SEEDS = {
  "screen": [
    18859,
    5,
    "BCDEFGHSTWP",
    "xs12",
    [
      [
        "xs12",
        ""
      ]
    ]
  ],
  "proof": [
    28471,
    7,
    "BSTWP",
    "xs12",
    [
      [
        "xs12",
        ""
      ],
      [
        "xxs28",
        "holdout/"
      ]
    ]
  ]
}
PLANS = {
  "screen": [
    [
      "xs12",
      32,
      "spread",
      [
        416,
        768,
        1024
      ],
      "BCDEFGHSTWP"
    ],
    [
      "xs12",
      64,
      "spread",
      [
        1280,
        2048,
        4096,
        8192
      ],
      "BCDEFGHSTWP"
    ],
    [
      "xs12",
      64,
      "balanced",
      [
        2048,
        4096
      ],
      "BCDEFGHSTWP"
    ]
  ],
  "proof": [
    [
      "xs12",
      32,
      "spread32",
      [
        416,
        512,
        768,
        1024
      ],
      "BSTWP"
    ],
    [
      "xs12",
      64,
      "spread64",
      [
        1025,
        1280,
        2048,
        4096,
        8192
      ],
      "BSTWP"
    ],
    [
      "xs12",
      64,
      "uniform",
      [
        1280,
        2048,
        4096
      ],
      "BSTWP"
    ],
    [
      "xs12",
      64,
      "balanced",
      [
        1280,
        2048,
        4096
      ],
      "BSTWP"
    ],
    [
      "xxs28",
      32,
      "spread32",
      [
        416,
        512,
        768,
        1024
      ],
      "BSTWP"
    ],
    [
      "xxs28",
      64,
      "spread64",
      [
        1025,
        1280,
        2048,
        4096,
        8192
      ],
      "BSTWP"
    ],
    [
      "xxs28",
      64,
      "uniform",
      [
        1280,
        2048,
        4096
      ],
      "BSTWP"
    ],
    [
      "xxs28",
      64,
      "balanced",
      [
        1280,
        2048,
        4096
      ],
      "BSTWP"
    ],
    [
      "xs12",
      64,
      "long",
      [
        36864
      ],
      "BWT"
    ],
    [
      "synthetic256",
      32,
      "spread32",
      [
        256,
        512
      ],
      "BSTWP"
    ],
    [
      "synthetic256",
      64,
      "spread64",
      [
        640,
        2048
      ],
      "BSTWP"
    ],
    [
      "synthetic768",
      32,
      "spread32",
      [
        256,
        512
      ],
      "BSTWP"
    ],
    [
      "synthetic768",
      64,
      "spread64",
      [
        640,
        2048
      ],
      "BSTWP"
    ]
  ]
}
PINS = {
  "xs12": [
    "eb8b5593d341ff75b633115420aad4c1404bb2b364766cf33eb01e9cd2c69f41",
    "ff4dccc0fdd269742dc43029ff47d5c1922b6a67ef6cacb696b71aaa07146f2c"
  ],
  "xxs28": [
    "9d2ffe485a7a57daccbc349e162568659f8e2597a3c3e89148711e079f738489",
    "ea7fff19e401dc2e34a6905cc0e5c73e18283b7b76399a86eca0bd88235c4e20"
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
        for label, prefix in SEEDS[phase][4]:
            k, f, e, _ = BANKS[label]
            raw = read(prefix + 'manifest.json')
            require(sha256(raw).hexdigest() == PINS[label][0], phase + ' manifest')
            pin = json.loads(raw)
            for i, spec in enumerate(pin['files'].values()):
                require(spec['sha256'] == PINS[label][1+i] and
                        spec['bytes'] == k*f*e//256*(82 if IQ2 else 110) and
                        spec['dims'] == [k, f, e] and
                        spec.get('type', pin.get('type')) == (22 if IQ2 else 21),
                        phase + ' unexpected bank ' + label)


def expected(phase):
    for bank, width, workload, tokens, arms in PLANS[phase]:
        for t in tokens:
            for arm in arms:
                yield (bank, workload, width, t, arm)


def audit(phase, folder):
    label = phase + '/' + folder.name
    seed, ns, opts, default, weights = SEEDS[phase]
    log = (folder/'test.log').read_text(encoding='utf-8', errors='replace')
    require('FAIL ' not in log and 'MISMATCH' not in log, label + ' errors')
    counts = [tuple(map(int, row)) for row in re.findall(
        r'cases=(\d+) checks=(\d+) mismatches=(\d+)', log)]
    expected_counts = [(len(ts), len(ts)*len(arms), 0)
                       for _, _, _, ts, arms in PLANS[phase]]
    ncheck = 10 if not IQ2 and phase == 'proof' else 8
    for _ in weights:
        expected_counts.extend([(ncheck, ncheck*len(opts), 0)] * (2 if IQ2 else 1))
    require(Counter(counts) == Counter(expected_counts), label + ' checks')
    require(set(re.findall(r'arms=\w+ samples=(\d+)', log)) == {str(ns)}, label + ' ns')
    loads = Counter()
    for bank, _ in weights:
        k, f, e, _ = BANKS[bank]
        n = k*f*e//256*(82 if IQ2 else 110)
        times = sum(b == bank for b, *_ in PLANS[phase]) + (2 if IQ2 else 1)
        for i, tensor in enumerate(['down'] if IQ2 or bank == 'down' else ['gate', 'up']):
            line = f'verified {tensor}.bin {n} {PINS[bank][1+i]}'
            require(log.count(line) == 1, label + ' unverified ' + bank)
            loads[f'Loaded {n} raw IQ{2 if IQ2 else 3}_S bytes for {tensor}'] += times
    for text, count in loads.items():
        require(log.count(text) == count, label + ' load count ' + text)
    groups = defaultdict(dict)
    jobs = {}
    with (folder/'run.csv').open(newline='', encoding='utf-8') as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == (('bank,case,' if phase == 'proof' else '') +
                                    HEADER).split(','), label + ' columns')
        for r in rows:
            skew = int(r['skew'])
            bank = r.get('bank', default)
            workload = r.get('case', 'balanced' if skew == 2 else 'spread')
            width = int(r.get('width', 64))
            t, arm, ix = int(r['t']), r['arm'], int(r['sample'])
            cell = (bank, workload, width, t, arm)
            require(None not in r and ix not in groups[cell], label + ' malformed sample')
            geom = BANKS[bank] if bank in BANKS else (int(bank[9:]), 1536 if IQ2 else 256, 128, 0)
            k, n, e, activation = geom
            require((int(r['h']), int(r['f']), int(r.get('act', 0))) == (k, n, activation)
                    and int(r['real']) == (bank in BANKS)
                    and int(r['seed']) == seed and int(r['fmt']) == 0
                    and int(r['layout']) == (IQ2 and bank not in BANKS)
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
        for other in CONTROLS:
            key = cell[:-1]+(other,)
            if key in groups:
                controls.append(median(x[2] for x in groups[key].values()))
        control = max(controls)
        adjusted = speed / control
        primary = phase == 'proof' and arm == 'B' and bank in BANKS and workload.startswith('spread') and not folder.name.endswith('_repeat')
        if arm not in CONTROLS:
            summary[(workload, arm)].append((adjusted, bank, width, t, before, after))
        result.append([phase, folder.name, bank, workload, width, t, jobs[cell[:-1]], arm,
                       seed, ns, int(primary), f'{before:.7f}', f'{after:.7f}', f'{speed:.7f}',
                       sum(x > 1 for x in ratios), f'{min(ratios):.7f}', f'{control:.7f}',
                       f'{adjusted:.7f}' if arm not in CONTROLS else ''])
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
    for phase in ['proof']:
        inspect(phase)
        folders = sorted((ROOT/'samples'/phase).glob('RTX_*'))
        require(folders, 'no '+phase+' samples')
        for folder in folders:
            records.extend(audit(phase, folder))
    sys.stdout.reconfigure(newline='')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('phase,gpu,bank,workload,width,t,jobs,arm,seed,samples,primary,before_us,'
                 'after_us,paired_speedup,wins,worst_sample_speedup,best_control_speedup,'
                 'vs_best'.split(','))
    out.writerows(records)


if __name__ == '__main__':
    main()
