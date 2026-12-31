"""Recompute all wide-Down cells from the saved graph samples. Python 3.10+."""
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tarfile

here = Path(__file__).resolve().parent
models = ('IQ3_S', 'Q4_K frag', 'Q4_K', 'IQ4_XS')
formats = {'wide': (0, 1, 2), 'iq4xs': (3,), 'q4proof': (1, 2)}
sizes = {0: (1280, 2048, 4096), 1: (1025, 1280, 1536, 2048, 3072, 4096, 8192),
         2: (1280, 2048, 4096)}
columns = ('fmt,h,f,t,act,layout,jobs,arm,sample,a1_us,b1_us,b2_us,a2_us,skew,seed,real').split(',')
names = {'RTX_3090':'3090', 'RTX_4080S':'4080 SUPER', 'RTX_4090':'4090',
         'RTX_5070_Ti':'5070 Ti', 'RTX_5080':'5080', 'RTX_5090':'5090'}
def require(condition, label):
    if not condition:
        raise ValueError(label)
def validate_kit(path):
    down = []
    with tarfile.open(path, 'r:gz') as archive:
        manifest = archive.extractfile('files.sha256').read().decode('utf-8')
        inventory = set()
        for line in manifest.splitlines():
            digest, name = line.split('  ')
            require(name not in inventory, 'duplicate source')
            inventory.add(name)
            content = archive.extractfile(name).read()
            require(hashlib.sha256(content).hexdigest() == digest, 'source digest ' + name)
            if name.endswith('manifest.json'):
                item = json.loads(content)['files']['down.bin']
                down.append('verified down.bin %d %s' % (item['bytes'], item['sha256']))
        require(set(archive.getnames()) == inventory | {'files.sha256'}, 'unexpected content')
    return down
def read(folder, group, card, down):
    logs = (folder/'test.log').read_text(encoding='utf-8')
    version = (folder/'version.log').read_text(encoding='utf-8')
    require('GeForce RTX '+names[card]+',' in version and 'V12.8.93' in version, 'compiler')
    require(int((folder/'test.rc').read_text()) == 0, 'exit code')
    require(all(stamp in logs for stamp in down), 'missing digest')
    require('FAIL' not in logs and 'MISMATCH' not in logs, 'failed run')
    results = [tuple(map(int, row)) for row in re.findall(
        r'cases=(\d+) checks=(\d+) mismatches=(\d+)', logs)]
    arms = 'FEBWVPQR' if group == 'q4proof' else 'EBWVPQR'
    n = len(arms)
    counts = [(t, t*n, 0) for t in (9, 9, 7, 3, 3)] * len(formats[group])
    if group == 'q4proof':
        counts += [(2, 6, 0)] * 8
    require(results == counts, 'incorrect correctness inventory ' + card + group)
    sessions = re.findall(r'device=NVIDIA GeForce RTX (.+?) sm=(\d+) arms=(\w+) samples=(\d+)', logs)
    require(len(sessions) == len(counts), 'session count')
    ns = int(sessions[0][3])
    require(ns >= 5 and ns % 2, 'invalid sample count')
    for i, (device, sm, code, num) in enumerate(sessions):
        require(device == names[card] and num == str(ns) and
                code == (arms if i < 5*len(formats[group]) else 'EBF'), 'device or controls')
    entries = collections.defaultdict(dict)
    jobs = {}
    seeds = set()
    with (folder/'run.csv').open(encoding='utf-8', newline='') as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == columns, 'invalid header')
        for row in rows:
            require(row['act'] == row['layout'] == '0', 'timed bias or activation')
            key = tuple(int(row[x]) for x in ('fmt','h','f','t','skew','real'))
            jobs.setdefault(key, int(row['jobs']))
            require(jobs[key] == int(row['jobs']) and jobs[key] > 0, 'inconsistent job counts')
            seeds.add(int(row['seed']))
            arm, sample = row['arm'], int(row['sample'])
            cell = entries[key,arm]
            require(sample not in cell, 'duplicate sample')
            values = [float(row[x + '_us']) for x in ('a1','b1','b2','a2')]
            require(all(math.isfinite(x) and x > 0 for x in values), 'invalid time')
            a, b, c, d = values
            cell[sample] = ((a+d)/2, (b+c)/2, (a+d)/(b+c), max(a,d)/min(a,d))
    require(len(seeds) == 1, 'seed mismatch')
    expected = {(fmt,512,2048,t,skew,1):arms for fmt in formats[group]
                for skew,ts in sizes.items() for t in ts}
    if group == 'q4proof':
        expected.update({(fmt,k,1024,t,1,0):'EBF' for k in (256,768,1024,1536)
                         for fmt in (1,2) for t in (1280,4096)})
    require(set(entries) == {(key,arm) for key,controls in expected.items() for arm in controls},
            'incomplete timing matrix ' + card + group)
    med = statistics.median
    for key in sorted(expected):
        fmt, k, f, t, skew, real = key
        measurements = {}
        for arm in expected[key]:
            cell = entries[key,arm]
            require(set(cell) == set(range(ns)), 'incomplete sample series')
            at, bt, ratios, drift = zip(*cell.values())
            measurements[arm] = (med(at), med(bt), med(ratios), sum(x > 1 for x in ratios),
                                 min(ratios), max(ratios), max(drift))
        anchors = [line[0] for line in measurements.values()]
        anchor_range = max(anchors) / min(anchors)
        # Compare normalized paired ratios to avoid comparing absolute times across clock changes.
        controls = {'A':1.0, **{c:v[2] for c,v in measurements.items() if c not in 'EF'}}
        strongest = max(controls, key=controls.get)
        for arm, (a,b,ratio,wins,low,high,drift) in measurements.items():
            yield [group,card,models[fmt],k,f,t,skew,jobs[key],real,min(seeds),arm,ns,wins,
                   f'{a:.6f}',f'{b:.6f}',f'{ratio:.8f}',f'{low:.8f}',f'{high:.8f}',
                   f'{drift:.8f}',f'{anchor_range:.8f}',strongest,
                   f'{ratio/controls[strongest]:.8f}']
def main():
    out = io.StringIO()
    write = csv.writer(out, lineterminator='\n').writerow
    write(('kit,gpu,codec,k,rows,t,skew,jobs64,real,seed,arm,samples,wins,median_a_us,'
           'median_arm_us,a_over_arm,min_ratio,max_ratio,max_within_a,range_of_median_a,'
           'best_control,control_over_arm').split(','))
    matrix = json.loads((here/'matrix.json').read_text(encoding='utf-8'))
    for group, cards in matrix.items():
        down = validate_kit(here/'kits'/(group+'.tgz'))
        found = {p.name for p in (here/'samples'/group).iterdir() if p.is_dir()}
        require(set(cards) == found and cards, 'sample folders ' + group)
        for card in sorted(cards):
            for row in read(here/'samples'/group/card,group,card,down):
                write(row)
    data = out.getvalue().encode()
    if sys.argv[1:] == ['--check']:
        require(data == (here/'cells.csv').read_bytes(), 'cells.csv differs')
    elif len(sys.argv) == 1:
        sys.stdout.buffer.write(data)
    else:
        raise SystemExit('usage: python verify.py [--check]')
if __name__ == '__main__':
    main()
