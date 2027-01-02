"""Summarize elapsed CUDA event intervals in paired graph replays."""
import csv, sys
from pathlib import Path
from statistics import median, geometric_mean
from collections import defaultdict

def primary(tag,w,b,h,arg,k):
    if tag in ("r1","r1f","r1g"): return k>=128
    if tag in ("r26f","r27f","r28f","r28g","r36f"): return bool(k&4)
    if tag=="r26": return w<=12
    if tag=="r27": return arg<=16
    if tag=="r28": return bool(k&4)
    if tag=="r2": return arg<=8
    if tag=="r5": return arg>=6
    if tag=="r6": return arg==1
    if tag=="r10": return k<8
    if tag in ("r21f","r10g","r10f","r11f","r14f","r15f"): return bool(k&4)
    if tag in ("r20f","r19f"):return k<2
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


