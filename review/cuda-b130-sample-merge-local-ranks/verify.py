"""Recompute paired medians from the archived CUDA event measurements."""
import csv, hashlib, json, math, sys
from pathlib import Path
from statistics import median
root = Path(__file__).resolve().parent
if (root/'SHA256SUMS').exists():
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name
out = csv.writer(sys.stdout,lineterminator='\n')
out.writerow(('run','gpu','domain','top','rows','stage','arm','rounds','before_us','after_us','speedup'))
for entry in json.loads((root/'manifest.json').read_text()):
    stem = root/'samples'/entry['run']/entry['gpu']
    assert entry['pass'] in stem.with_suffix('.txt').read_text().splitlines()
    data = {}
    with stem.with_suffix('.csv').open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[t] for t in entry['keys'])
            x,y,z,w = (float(r[k]) for k in ('a1','a2','b1','b2'))
            assert all(math.isfinite(v) and v>0 for v in (x,y,z,w))
            a,b = (x+y)/2,(z+w)/2
            i = int(r['round'])
            block = data.setdefault(key,{})
            assert i not in block
            block[i] = (a,b,a/b)
    assert len(data) == entry['cells'], entry
    assert {k[-1] for k in data} == set(entry['arms'])
    for k in sorted(data):
        d = data[k]
        assert sorted(d)==list(range(entry['rounds']))
        out.writerow([entry['run'],entry['gpu'],*k,len(d),*('%.8f'%median(z) for z in zip(*d.values()))])
