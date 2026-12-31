"""Verify every scoped IQ2 run offline and regenerate the full CSV on stdout."""
import csv
import hashlib
import json
import math
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, geometric_mean as gm

ROOT = Path(__file__).resolve().parent
SEEDS = dict(screen=18879, down=18881, packed=18883, narrow=18889, proof=28489)
SEEDS['packed-down'] = 18885
RUNS = {'screen': ['RTX_3090', 'RTX_4080S', 'RTX_4090', 'RTX_5070_Ti'], 'down': ['RTX_4080S', 'RTX_5080'], 'packed': ['RTX_3090', 'RTX_4080S', 'RTX_5080'], 'packed-down': ['RTX_3090', 'RTX_4080S', 'RTX_4090', 'RTX_5060_Ti', 'RTX_5080'], 'narrow': ['RTX_3090', 'RTX_4080S', 'RTX_5070_Ti'], 'proof': ['RTX_3090', 'RTX_4080S', 'RTX_4090', 'RTX_5070_Ti', 'RTX_5080']}
KITS = {'screen': '0bb84412c4e0c2a089d018065731e88d1cf0351689ac657c087c2e076ccb968d', 'down': '0fc2b6d66490714378ec8c913cbbc92cb082b454b7ecada890c9058b9e5e1317', 'packed': '980bfb4f856e529cfbef55cee9d7bf817cc70d41a2f1cd1405d20af1a0126fe3', 'packed-down': 'd861eefcc8ebad5d3f36adaab9b63803b5e43c30ea8ccf3fc207c821b12eb418', 'narrow': '95b3647dfee88abd6a116afd6eeee2a89ae12376f50044e38a5e85d14589eb57', 'proof': '1a38734b7867304c9a25066593a1b71a6aba22aedeb9d2b58ecdacd50da526a5'}
PIN = 'e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda'
GPU = {'RTX_3090': '86', 'RTX_4080S': '89', 'RTX_4090': '89', 'RTX_4070_Ti': '89',
       'RTX_5070_Ti': '120', 'RTX_5060_Ti': '120', 'RTX_5080': '120', 'RTX_5090': '120'}


def check(condition, *message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_kit(phase):
    path = ROOT / 'kits' / (phase + '.tgz')
    check(digest(path.read_bytes()) == KITS[phase], phase, 'kit digest')
    with tarfile.open(path, 'r:gz') as archive:
        members = archive.getmembers()
        files = {f.name: archive.extractfile(f).read() for f in members if f.isfile()}
        check(len(members) == len(files), 'unsafe or duplicate entry')
    expected = files.pop('files.sha256').decode().splitlines()
    check(Counter(expected) == Counter(digest(v) + '  ' + k for k, v in files.items()), phase, 'kit inventory')
    pins = []
    for name, blob in files.items():
        check('..' not in name and not name.startswith('/') and not name.endswith('.bin'), name)
        if not name.endswith('manifest.json'):
            continue
        meta = json.loads(blob)
        check(meta['model'] == 'unsloth/Qwen4-35B-A3B-GGUF' and meta['revision'] == PIN, name)
        for filename, spec in meta['files'].items():
            model_layer = 0 if phase != 'proof' else 24 if name.startswith('xs/') else 23
            check(spec['tensor'] == 'blk.%d.ffn_%s_exps.weight' % (model_layer, filename[:-4]), name)
            is_xxs = name.startswith('mixed/gate/')
            check(spec['type'] == (16 if is_xxs else 17), name)
            dims = [512, 2048, 256] if filename == 'down.bin' else [2048, 512, 256]
            check(spec['dims'] == dims and spec['bytes'] == (66 if is_xxs else 74) * 1048576, name)
            pins.append('verified %s %d %s' % (filename, spec['bytes'], spec['sha256']))
    return Counter(pins)


def plan(phase):
    # Expected timed cases. Separately enforce every untimed tail and dispatch audit.
    early = {'screen': 'BCDEFGHWP', 'down': 'BCDEFGHLMNOWP',
             'packed': 'DFHIJKRSTUWP', 'packed-down': 'DFHIJKRSTULNXYWP'}
    expected, audits, loads = {}, Counter(), Counter()
    banks = ('xs', 'mixed', 'down')
    if phase in ('screen', 'packed'):
        banks = banks[:2]
    if phase in ('down', 'packed-down'):
        banks = banks[2:]

    def batch(bank, width, arms, tokens, skew, real=True):
        n = len(tokens) if skew is not None else tokens
        typ = bank.split('_')[-1]
        checks = n * len(arms) * (2 if typ == 'mixed' else 1)
        audits[(n, checks, ''.join(sorted(arms)))] += 1
        if real:
            if typ == 'down':
                loads[(77594624, 'down')] += 1
            else:
                loads[(69206016 if typ == 'mixed' else 77594624, 'gate')] += 1
                loads[(77594624, 'up')] += 1
        if skew is None:
            return
        for t in tokens:
            expected[bank, width, skew, t] = set(arms)

    for b in banks:
        if phase in early:
            arms = early[phase]
        elif phase == 'narrow':
            arms = 'BCDEFGHIJWPQ' if b != 'down' else 'BCDEFGHIJLMNORWPQ'
        else:
            arms = 'BWPQ' if b != 'down' else 'BWPQL'
        if phase == 'narrow':
            batch(b, 32, arms, 8, None)
            batch(b, 32, arms, [416, 768, 1024], 1)
            batch(b, 32, arms, [1024], 2)
        elif phase == 'proof' and b == 'mixed':
            batch(b, 32, arms, 10, None)
            batch(b, 32, arms, [385, 416, 512, 768, 1024], 1)
            for s in (0, 2):
                batch(b, 32, arms, [512, 1024], s)
        batch(b, 64, arms, 8 if phase == 'narrow' else 10, None)
        if phase == 'proof':
            batch(b, 64, arms, [1025, 1280, 1536, 2040, 2041, 2048, 2560, 4096], 1)
            for s in (0, 2):
                batch(b, 64, arms, [1280, 2048, 4096], s)
            for h in ([256, 768] if b == 'down' else [1024, 3072]):
                syn = f'syn{h}_{b}'
                batch(syn, 64, arms, [640, 2048], 1, False)
                if b == 'mixed':
                    batch(syn, 32, arms, [256, 512], 1, False)
        else:
            batch(b, 64, arms, [1025, 1280, 2048, 4096], 1)
            batch(b, 64, arms, [2048, 4096], 2)
    return expected, audits, loads


def process(phase, gpu, pins):
    expected, audits, loads = plan(phase)
    ns = 7 if phase == 'proof' else 5
    folder = ROOT / 'samples' / phase / gpu
    log = (folder / 'test.log').read_text(encoding='utf-8')
    check(Counter(line for line in log.splitlines() if line.startswith('verified ')) == pins, phase, gpu, 'pins')
    observed = Counter((int(n), name) for n, name in re.findall(r'Loaded (\d+) raw IQ2 bytes for (\w+)', log))
    check(observed == loads, phase, gpu, 'load count', observed, loads)
    starts = re.findall(r'device=(.+?) sm=(\d+) arms=(\w+) samples=(\d+)', log)
    results = re.findall(r'cases=(\d+) checks=(\d+) mismatches=(\d+)', log)
    check(len(starts) == len(results), phase, gpu, 'test count')
    seen = Counter()
    for (device, sm, arms, count), (n, tests, errors) in zip(starts, results):
        check(sm == GPU[gpu] and gpu.split('_')[1][:4] in device and int(count) == ns, gpu, device)
        check(int(errors) == 0, 'GPU mismatch')
        seen[(int(n), int(tests), ''.join(sorted(arms)))] += 1
    check(seen == audits, phase, gpu, 'audit', seen - audits, audits - seen)
    if phase == 'proof':
        check(sorted(re.findall(r'negative dispatch checks passed fmt=(\d) width=(\d+)', log)) ==
              [('0', '64'), ('1', '32'), ('1', '64'), ('2', '64')], 'dispatch checks')
    measurements = defaultdict(lambda: defaultdict(dict))
    jobs = {}
    with open(folder / 'run.csv', newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            fmt = int(row['fmt'])
            down_only = phase in ('down', 'packed-down')
            name = 'down' if down_only else ('xs', 'mixed', 'down')[fmt]
            bank = row.get('bank', name)
            width, skew, t = int(row.get('width', 64)), int(row['skew']), int(row['t'])
            key = bank, width, skew, t
            arm, index = row['arm'], int(row['sample'])
            check(arm in expected[key] and int(row['seed']) == SEEDS[phase], phase, gpu, key, arm)
            check(0 <= index < ns and index not in measurements[key][arm], 'duplicate sample')
            real = not bank.startswith('syn')
            route = ('uniform', 'spread', 'balanced')[skew] if real else 'synthetic'
            check(row.get('case', route) == route and int(row['real']) == int(real), 'route or source')
            check(bank.split('_')[-1] == name and (not down_only or fmt == 0), 'stage')
            h = (512 if name == 'down' else 2048) if real else int(bank.split('_')[0][3:])
            n = (2048 if name == 'down' else 512) if real else (1536 if name == 'down' else h // 4)
            check(tuple(map(int, (row['h'], row['f'], row['act'], row['layout']))) ==
                  (h, n, int(not real), int(not real and name != 'mixed')), 'shape')
            e, j = 256 if real else 128, int(row['jobs'])
            check(jobs.setdefault(key, j) == j and math.ceil(8*t/width) <= j <= e + math.ceil(8*t/width), 'jobs')
            values = [float(row[col + '_us']) for col in ('a1', 'a2', 'b1', 'b2')]
            check(all(math.isfinite(v) and v > 0 for v in values), 'invalid time')
            a, b = sum(values[:2]) / 2, sum(values[2:]) / 2
            measurements[key][arm][index] = (a, b, a / b)
    check(measurements.keys() == expected.keys(), 'missing case')
    for key, by_arm in sorted(measurements.items()):
        check(by_arm.keys() == expected[key] and all(len(v) == ns for v in by_arm.values()), 'missing arm or sample')
        med = {arm: tuple(map(median, zip(*v.values()))) for arm, v in by_arm.items()}
        controls = {'A': 1.0, **{arm: m[2] for arm, m in med.items() if arm in 'WPQL'}}
        winner = max(controls, key=controls.get)
        for arm, (a, b, ratio) in sorted(med.items()):
            wins = sum(r > 1 for _, _, r in by_arm[arm].values())
            yield (phase, gpu, *key, jobs[key], arm, ns, wins, a, b, ratio, winner, ratio / controls[winner])


RUNS = {'proof': ['RTX_5070_Ti','RTX_5090']}
KITS = {'proof': '00d77ab4f0ce7cb87879cb3886e3ef3e2f733be4f1d3740f6f7d02c271cfcbb4'}

def main():
    sys.stdout.reconfigure(newline='')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('phase gpu bank width skew t jobs arm samples wins a_us b_us vs_a control vs_best'.split())
    summary = defaultdict(list)
    for phase in RUNS:
        pins = read_kit(phase)
        for gpu in RUNS[phase]:
            for row in process(phase, gpu, pins):
                out.writerow([f'{v:.8f}' if isinstance(v, float) else v for v in row])
                if phase == 'proof' and row[7] == 'B':
                    for group in (gpu, 'ALL'):
                        summary[group, row[2], row[3]].append((row[-3], row[-1]))
    for key, values in sorted(summary.items()):
        raw, ratios = zip(*values)
        print(*key, 'n=%d vs_A=%.4f vs_best=%.4f min=%.4f >=5%%=%d'
              % (len(values), gm(raw), gm(ratios), min(ratios), sum(v >= 1.05 for v in ratios)), file=sys.stderr)


if __name__ == '__main__':
    main()
