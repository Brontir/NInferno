"""Reduce original per-launch times in microseconds. Python 3.9+, no dependencies."""
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean

PHASE = {
    # rotating groups expanded with warm and wide in the last two phases
    'pilot': (37771, 7, 'BCDEFGHI', 64),
    'next': (40653, 9, 'ABCDEFGHIJKL', 64),
    'diag': (40653, 9, 'ABCDEFGHI', 192),
    'synced': (40653, 9, 'ABCDEFGHI', 192),
    'freeze': (14431, 11, 'ABCDEF', 362),
    'strict': (17837, 11, 'ABCDEF', 362),
    'repeat': (17837, 11, 'ABCDEF', 362),
    'valid': (22783, 21, 'ABCDEF', 26),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def group(cell):
    w, b, n, off, warm, nodes = cell
    return 'warm' if warm else 'wide' if w > 8 else '1-2' if w <= 2 else '3-8'


def shape_set(phase):
    def grids(widths, batches, keys, warm=0):
        for w in widths:
            for b in batches:
                for n in keys:
                    inc = ((n + 63) // 64) * b * 16 * 128
                    nodes = min(64, (96 << 20) // inc)
                    yield w, b, n, 0, warm, nodes
    if phase == 'valid':
        return {(w,b,n,0,0,10) for w in (3,4) for b in (1,4)
                for n in (4096,8192,16384,32768,65536,131072,262144) if b == 1 or n<=131072}
    if phase in ('pilot', 'next'):
        return set(grids((1,2,4,8), (1,4), (2052,4096,8192,16384,32768,65536,131072,262144)))
    if phase in ('diag', 'synced'):
        return set(grids(range(1,9), (1,4), (2052,3072,4096,6173,8192,12288,16384,24719,32768,65536,131072,262144)))
    a = grids(range(1,9), (1,3,4), (2052,2817,4096,7157,8192,13711,16384,26917,32768,65536,109127,131072,262144))
    b = grids((1,2,4,8), (1,4), (3073,8193,31615,99311), 1)
    c = grids((9,11,16), (1,4), (2052,8192,65536))
    return set(a) | set(b) | set(c)


def read(path, phase):
    seed, samples, arms, count = PHASE[phase]
    log = (path/'test.log').read_text('utf-8')
    require(f'samples={samples} seed={seed}' in log, str(path))
    if phase == 'next' and path.name=='RTX_5060_Ti' and 'FAIL alternate score mismatch' in log:
        require(len((path/'run.csv').read_text().splitlines()) == 1, str(path))
        print(f'{phase} {path.name}: alternate comparison failed before timing', file=sys.stderr)
        return
    require('FAIL' not in log and 'PASS' in log, str(path))
    if phase in ('diag','synced'):
        require('CHECK bad_masks=0 same_tile_changes=0' in log and 'PASS 264 API bitmaps' in log, str(path))
    elif phase == 'valid':
        require('PASS 8188995 visible FP32 scores vs stock dispatch and full workspace' in log and 'PASS 162 API bitmaps 6544 scalar scores' in log and 'full workspace' in log and 'CHECK 810 arm comparisons' in log,str(path))
    elif phase in ('strict','repeat','freeze'):
        maps = 498 if phase in ('strict','repeat') else 434
        require(f'PASS {maps} API bitmaps' in log and 'visible FP32 scores vs stock dispatch' in log, str(path))
        if phase in ('strict','repeat'):
            require('PASS 60446939 visible FP32 scores vs stock dispatch and full workspace' in log, str(path))
            require('PASS 498 API bitmaps 22456 scalar scores' in log and 'CHECK 2490 arm comparisons' in log, str(path))
    else:
        require('score byte checks' in log, str(path))
    raw = defaultdict(lambda: defaultdict(dict))
    with (path/'run.csv').open(encoding='utf-8-sig',newline='') as stream:
        for x in csv.DictReader(stream):
            cell = tuple(int(x[k]) for k in ('w','b','keys','offset','warm','nodes'))
            trial = raw[cell][int(x['sample'])]
            arm = x['arm']
            cols = ('a1','a2','b1','b2') if phase=='pilot' else ('first','last')
            values = [float(x[k]) for k in cols]
            require(all(math.isfinite(z) and z>0 for z in values), f'{path} {cell} invalid timing')
            require(int(x['seed']) == seed and arm not in trial, f'{path} {cell} bad row')
            trial[arm] = tuple((a+b)*0.5 for a,b in zip(values[::2],values[1::2]))
    require(len(raw)==count and set(raw)==shape_set(phase), f'{path} wrong shape set')
    for cell,trials in sorted(raw.items()):
        require(set(trials)==set(range(samples)), f'{path} {cell} missing trials')
        require(all(set(v)==set(arms) for v in trials.values()), f'{path} {cell} missing arms')
        base = 'A' if cell[0]<=2 else 'B' if cell[0]<=8 else 'C'
        for arm in arms:
            values = []
            for v in trials.values():
                if phase=='pilot':
                    old,candidate = v[arm]
                    best = extended = old
                else:
                    old = v[base][0]
                    candidate = v[arm][0]
                    best = min(v[z][0] for z in 'ABC')
                    extended = best if phase=='next' else min(v[z][0] for z in 'ABCDE')
                values.append((old,best,extended,candidate,old/candidate,best/candidate,extended/candidate))
            yield cell,arm,tuple(map(median,zip(*values)))


def summarize(rows):
    by_column = list(zip(*rows))
    return ([geometric_mean(x) for x in by_column], [min(x) for x in by_column[4:]],
            [sum(y < 1 for y in x) for x in by_column[4:]],
            [sum(y >= 1.05 for y in x) for x in by_column[4:]])


def report(root):
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('phase gpu group w b keys offset warm nodes arm dispatch_us best_ABC_us best_extended_us arm_us dispatch_x ABC_x extended_x'.split())
    print('phase GPU rows | dispatched/best-ABC/best-extended -> candidate us | speedups | minima | losses | >=1.05 count', file=sys.stderr)
    for phase in ('strict','valid'):
        for file in sorted((root/phase).glob('*/run.csv')):
            entries = defaultdict(list)
            for cell,arm,vals in read(file.parent,phase):
                writer.writerow([phase,file.parent.name,group(cell),*cell,arm,*[f'{x:.8f}' for x in vals]])
                if arm == dict(pilot='C',next='D',diag='I',synced='I',freeze='F',strict='F',repeat='F',valid='F')[phase]:
                    if phase in ('diag','synced') and group(cell)=='1-2':
                        continue
                    entries[group(cell)].append(vals)
                elif phase in ('diag','synced') and arm=='F' and group(cell)=='1-2':
                    entries[group(cell)].append(vals)
            for grp,rows in entries.items():
                avg,worst,loss,good=summarize(rows)
                fmt=lambda xs:'/'.join(f'{x:.4f}' for x in xs)
                print(phase,file.parent.name,grp,len(rows),fmt(avg[:3]),'→',f'{avg[3]:.4f}',fmt(avg[4:]),fmt(worst),loss,good,file=sys.stderr)


if __name__ == '__main__':
    report(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples')
