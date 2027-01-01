"""Recheck the archived complete production and mixed timing instruction streams."""
from pathlib import Path
import csv,sys
from audit import read
if len(sys.argv)!=4:raise SystemExit('Arguments: 86 or 120, full patched IQ2_XXS object, xxs probe object')
sm,full,probe=sys.argv[1:]
assert sm in ('86','120')
root=Path(__file__).resolve().parent
archived={r['kernel']:r for r in csv.DictReader((root/f'words{sm}.csv').open())}
prod,kit=map(read,[full,probe])
assert len(prod)==88
names=[n for n in prod if '17mixed_step_kernel'in n]
assert len(names)==6
for k in names:
    assert prod[k]==kit[k],k
print('PASS all six standalone probe kernels match this build')
print('Exact archive matches using this compiler and architecture:',sum(k in archived and v[1]==archived[k]['patched_hash']for k,v in prod.items()),'of',len(prod))
