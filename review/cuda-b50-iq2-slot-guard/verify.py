"""Verify original source bundles and printed CUDA graph samples, then summarize."""
from pathlib import Path, PurePosixPath
from collections import defaultdict
import csv
import hashlib
import io
import itertools
import json
import math
import re
import statistics
import sys
import tarfile

root = Path(__file__).resolve().parent
def check(value, msg):
    if not value:
        raise ValueError(msg)

def bundle(name):
    archive = root / 'kits' / (name + '.tgz')
    files = {}
    with tarfile.open(archive, 'r:gz') as f:
        for entry in f:
            p = PurePosixPath(entry.name)
            check(entry.isfile() and not p.is_absolute() and '..' not in p.parts, p)
            check(entry.size < 10_000_000 and entry.name not in files, p)
            files[entry.name] = f.extractfile(entry).read()
    manifest = files.pop('files.sha256').decode()
    expected = {p: d for d, p in (line.split('  ', 1) for line in manifest.splitlines())}
    check({n: hashlib.sha256(data).hexdigest() for n,data in files.items()} == expected, archive)
    check({'LICENSE','NOTICE','main.cu','run.sh'} <= files.keys(), archive)
    return {f: json.loads(data) for f,data in files.items() if f.endswith('manifest.json')}

def specs(kit):
    short = [2,3,4]
    med = [5,6,8,12,16,24,32]
    if kit == 'iq2':
        return 'BKGNP', 7, 51814, [(f, 0, 2048, 512, hot, 0, short) for f,hot in itertools.product((1,2,3), (0,1))]
    if kit == 'iq2c':
        return 'BP', 11, 75173, [
            (f, 0, h, m, 0, 0, short)
            for f,(h,m) in itertools.product((1,2,3), ((1792,257),(2304,512),(4096,256)))
        ] + [(f,1,2048,512,hot,skew,short)
             for f,(hot,skew) in itertools.product((1,2,3), ((0,0),(0,48),(1,0)))]
    if kit == 'real':
        return 'DP', 11, 36197, [
            (2,0,h,m,hot,0,med)
            for (h,m),hot in itertools.product(((1792,256),(2048,511)),(0,1))
        ] + [(2,1,2048,512,hot,skew,[5,6,7,8,12,16,24,32,48,64,80])
             for hot,skew in ((0,0),(0,48),(1,0))]
    arms,seed,ts = {
        'odd': ('XPWGS', 51361, [1,2,3,4,5,6,7,8,12,16]),
        'coal': ('BLCZHQPF', 29127, [1,2,3,4,5,6,7,8,12,16]),
        'both': ('BCDEPQ', 68273, [3,4,5,6,7,8,12,16,24,32]),
    }[kit]
    return arms, 7, seed, [(2,0,2048,512,hot,0,ts) for hot in (0,1)]

def build():
    txt=io.StringIO()
    out=csv.writer(txt,lineterminator='\n')
    out.writerow('kit,gpu,fmt,real,h,f,hot,skew,arm,t,n,old_us,trial_us,speedup,wins'.split(','))
    for package in sorted((root / 'samples').iterdir()):
        kit=package.name
        manifests=bundle(kit)
        arms,n,seed,shapes=specs(kit)
        expected = {(*spec[:-1],arm,t) for spec in shapes for arm,t in itertools.product(arms,spec[-1])}
        for gpu in sorted(package.glob('RTX_*')):
            log=(gpu/'test.log').read_text(encoding='utf-8')
            check('PASS ' in log and 'FAIL' not in log and 'MISMATCH' not in log,gpu)
            results = re.findall(r'cases=(\d+) checks=(\d+) mismatches=(\d+)',log)
            check(results and all(int(c)>0 and int(y)>0 and int(z)==0 for c,y,z in results),gpu)
            check(gpu.name.replace('_',' ') in log,gpu)
            for m in manifests.values():
                for spec in m['files'].values():
                    check(spec['sha256'] in log,gpu)
            data=defaultdict(dict)
            with (gpu/'run.csv').open(encoding='utf-8',newline='') as sample:
                for row in csv.DictReader(sample):
                    key=(*(int(row.get(k,0)) for k in ('fmt','real','h','f','hot','skew')),row['arm'],int(row['t']))
                    index=int(row['sample'])
                    check(index not in data[key] and int(row['seed'])==seed and row['base']=='A',(gpu,key,index))
                    events=tuple(float(row[k]) for k in ('a1_us','b1_us','b2_us','a2_us'))
                    check(all(math.isfinite(x) and x>0 for x in events),key)
                    if 'jobs' in row:
                        check(int(row['nodes'])>0 and 1<=int(row['jobs'])<=8*int(row['t']),key)
                    data[key][index]=events
            check(data.keys()==expected,(gpu,data.keys() ^ expected))
            for key,rows in sorted(data.items()):
                check(rows.keys()==set(range(n)),key)
                old=[(a1+a2)/2 for a1,b1,b2,a2 in rows.values()]
                trial=[(b1+b2)/2 for a1,b1,b2,a2 in rows.values()]
                ratios=[a/b for a,b in zip(old,trial)]
                out.writerow((kit,gpu.name,*key,n,f'{statistics.median(old):.5f}',
                              f'{statistics.median(trial):.5f}',f'{statistics.median(ratios):.6f}',
                              sum(r>1 for r in ratios)))
    return txt.getvalue()

summary=build()
if '--check' in sys.argv:
    check(summary==(root/'cells.csv').read_text(encoding='utf-8'),'cells.csv differs')
    print('PASS source manifests, event coverage, correctness logs, summary')
else:
    sys.stdout.write(summary)
