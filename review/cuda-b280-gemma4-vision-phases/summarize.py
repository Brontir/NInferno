"""Summarize elapsed CUDA event intervals in paired graph replays."""
import csv, sys
from pathlib import Path
from statistics import median, geometric_mean
from collections import defaultdict

def primary(tag,w,b,h,arg,k):
    if tag=='u41g':return bool(k&2)
    if tag=='u47g':return arg<=4
    if tag=='u47f':return arg<=8
    if tag=='u52f':return h>1
    if tag in ('u1f','u3','u1g','u1h'): return bool(k)
    if tag=='u10f':return bool(k&8)
    if tag=='u19g':return b<=32 and (h<=8 or arg!=0)
    if tag=='u36g':return w*b>=3*h
    if tag=='u36f':return w*b>=2*h
    if tag=='u31f':return w<=128
    if tag=='u23':return w<=8192
    if tag in ('u26f','u27f'):return bool(k&4)
    return True

def process(path):
    series = defaultdict(int)
    rows = defaultdict(list)
    result = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            key = (r['tag'],)+tuple(int(r[k]) for k in ('width','batch','heads','arg','kind'))
            a,b = ((float(r[x+'1_us'])+float(r[x+'2_us']))*.5 for x in ('a','b'))
            if int(r["sample"]) == 0:
                series[key] += 1
            rows[key+(series[key],)].append((a,b,a/b))
    for key,v in rows.items():
        a,b,r = map(median,zip(*v))
        result[key[0],primary(*key[:-1]) and not path.name.startswith("control-")].append((r,key[1:-1],a,b))
    return result

def summary(v):
    ratios = [x[0] for x in v]
    return (len(v),median(x[2] for x in v),median(x[3] for x in v),
            geometric_mean(ratios),sum(x>=1.05 for x in ratios),sum(x<1 for x in ratios),min(ratios))

if __name__=='__main__':
    for filename in sys.argv[1:]:
        for key,v in process(Path(filename)).items():
            print(filename,key,'cells %d before %.4f after %.4f geomean %.4f >=5%% %d losses %d min %.4f'%summary(v),'worst',min(v)[1])



