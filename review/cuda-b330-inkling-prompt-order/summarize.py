"""Summarize elapsed CUDA event intervals in paired graph replays."""
import csv, sys
from pathlib import Path
from statistics import median, geometric_mean
from collections import defaultdict

def primary(tag,w,b,h,arg,k):
    if tag in ('v75f','v76f'):return arg==8
    if tag=='v47f':return k!=2
    if tag=='v44f':return bool(arg)
    if tag=='v43f':return w>=129
    if tag=='v40f':return bool(arg)
    if tag=='v35g':return 8192<w<=16384 and arg>=2048
    if tag=='v35f':return w>8192 and arg>=2048
    if tag=='v26f':return arg>=512 and k!=3
    if tag=='v21g':return w*b>=6*h and arg<=4096
    if tag=='v21f':return w*b>=4*h and arg<=4096
    if tag in ('v24f','v24g'):return bool(arg)
    if tag=='v2f':return w>16 and arg<=16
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



