from pathlib import Path
import csv, sys
from collections import Counter
p=Path(__file__).parent
records=list(csv.DictReader((p/'symbols.csv').open()))
entries=list(csv.DictReader((p/'summary.csv').open()))
assert len(records)==969 and len(entries)==10
sys.stdout.reconfigure(newline='')
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['sm','unit','classic','producer','other','code_bytes'])
for e in entries:
    sm=e['sm']
    unit=e['unit']
    sub=[r for r in records if r['unit']==unit and r['sm']==sm]
    assert len(sub)==sum(int(e[k]) for k in ('classic','producer','other'))
    assert sum(int(x['bytes']) for x in sub)==int(e['text_bytes'])
    assert all(r['base_sha256']==r['head_sha256'] for r in sub)
    for k in ('text_sha256','sass_sha256'):
        assert e['base_'+k]==e['head_'+k]
    w.writerow([sm,unit,e['classic'],e['producer'],e['other'],e['text_bytes']])
for sm in ('89','120a'):
    assert sum(int(e['classic'])+int(e['producer']) for e in entries if e['sm']==sm and e['unit']!='dense')==462
