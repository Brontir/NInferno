from pathlib import Path
from statistics import median
import csv, sys, math
from stats import parse

root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(('screen','board','hq','hkv','width','history','mode','arm','old_us','arm_us','paired_ratio'))
failed=[]
for group in ('pilot','slots','order'):
    files=sorted((root/'samples'/group).glob('RTX_*/pf/run.csv'))
    assert len(files)==3
    for p in files:
        card=p.parent.parent.name
        log=p.with_name('test.log').read_text(encoding='utf-8')
        rc=int(p.with_name('test.rc').read_text())
        if group=='pilot' and card in ['RTX_3090','RTX_5070_Ti']:
            assert 'FAIL heads=16 W=513 n=7302 arm=C index=2089088 0 -0' in log and rc!=0
            failed.append(card)
            continue
        assert rc==0 and 'FAIL' not in log and 'PASS' in log
        rows=list(parse(p))
        assert rows
        for row in rows:
            for a,x in sorted(row['time'].items()):
                assert math.isfinite(x) and x>0
                writer.writerow((group,card,*row['key'],a,row['time']['A'],x,row['speed'][a]))
assert len(failed)==2
