import csv, sys, re
from pathlib import Path
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['sm','route','matches','compared','candidate','sha256'])
counts={'turing':12,'fp8':12,'qsa':3,'k8v4':24}
todo={(a,b) for a in ('86','89','120a') for b in ('fp8','qsa','k8v4')} | {('75','turing')}
for row in Path('sass-local.log').read_text().splitlines():
    a,b,n,sep,m,s,c,k,d=row.split()
    todo.remove((a,b))
    if (sep,s,c)!=('of','identical','current') or not (int(n)==int(m)==int(k)==counts[b] and re.fullmatch('[a-f0-9]{64}',d)):
        raise ValueError(row)
    w.writerow([a,b,n,m,k,d])
if todo:
    raise ValueError(todo)
