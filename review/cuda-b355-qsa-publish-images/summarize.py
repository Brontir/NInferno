"""Summarize elapsed CUDA event intervals in paired graph replays."""
import csv, sys
from pathlib import Path
from statistics import median, geometric_mean
from collections import defaultdict

def primary(tag,w,b,h,arg,k):
    if tag=="w42f":return k<4
    if tag=="w31f":return k<2
    if tag=="w35f":return (k&2)!=0
    if tag=="w27f":return k>=65536
    if tag=="w82f":return w>=16 and k<4
    if tag=="w24f":return k==0
    if tag=="w19g":return k>=4
    if tag=="w3f":return arg!=0
    if tag=="w14f":return arg!=0
    if tag=="w17f":return k!=0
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



