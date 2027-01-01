#!/usr/bin/env python3
from pathlib import Path
import csv,sys
from statistics import median,geometric_mean as gm
from collections import defaultdict
root=Path(__file__).parent
records=defaultdict(dict)
for r in csv.DictReader((root/'cells.csv').open()):
    key=r['kit'],r['gpu'],*(int(r[z])for z in ('phase','k','n','t','wk','copies'))
    records[key][r['arm']]=tuple(float(r[z])for z in ('old_us','new_us','paired_ratio'))
import re
def sm(d):
    return int(re.search(r'sms=(\d+)',(root/'samples'/'qguard2'/d/'test.log').read_text()).group(1))
data=defaultdict(list)
for (k,d,r,h,n,t,w,c),s in sorted(records.items()):
    a,y,ab=s['P']
    same=min(a,*s['L'][:2])
    best=min(same,*[v[1] for z,v in s.items() if z in 'RU']) if k!='qeight' else same
    tag='edge' if h!=2304 else 'hot' if c==1 else 'rot'
    role={0:'edge',1:'rel',2:'key',3:'value',4:'chain'}[r] if k!='qeight' else {384:'rel',1024:'key',3072:'gate'}[n]
    tags=({role} if role in ('edge','gate','chain') else {tag,role,'real'})
    if k=='qguard2':
        active=r<4 and n//16<=sm(d)
        if r<4:tags|={'changed' if active else 'stock'}
        if active:tags|={'changed-'+tag}
        if r==4:tags|={'chain-'+tag}
    for name in {d,'pooled'}:
        for label in tags:
            data[(k,name,label)].append((a,y,ab,same/y,best/y,a-y,s['W'][1]/y if 'W'in s else 1.))
def stats(k,name,tag):
    a,y,ab,b,s,t,w=zip(*data[k,name,tag])
    return len(a),median(a),median(y),gm(ab),gm(b),min(b),gm(s),min(s),sum(q>=1.05 for q in s),median(t),gm(w)
if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('kit gpu tag cells A_us P_us paired_gm same_gm same_min any_gm any_min any_ge5 saved_us W_over_P'.split())
    for k,name,tag in sorted(data.keys()):
        out.writerow([k,name,tag,*[f'{x:.5f}' if type(x)==float else x for x in stats(k,name,tag)]])
