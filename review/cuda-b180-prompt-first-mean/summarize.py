"""Summarize elapsed CUDA event intervals in paired graph replays."""
import csv, sys
from pathlib import Path
from statistics import median, geometric_mean
from collections import defaultdict

def primary(tag,w,b,h,arg,k):
    if tag=='ac3': return w>=128 and arg<=8
    if tag=='ac6': return 4<=b<=8 and k==0
    if tag=='ac8': return arg==2048 and h==1
    if tag=='ac2g': return k==1
    if tag=='ac4g': return w>8
    if tag=='ac5g': return 256<=w<=2048 and h<=4 and arg==256
    if tag=='ac12': return 4<=w<=32
    if tag in ('ac11','ac13'): return 32<=w<=1024
    if tag=='ac11f': return w>=128 and b>1 and arg==8
    if tag=='ac12g': return arg==2
    if tag=='ac12f': return arg==2
    if tag=='ac2h': return k==1
    if tag=='ac18': return k>=1
    if tag=='ac11g': return w>=128 and b>1 and arg==8
    if tag=='ac2i': return k==1
    if tag=='ac24': return k>=4
    if tag=='ac25': return k>=4
    if tag=='ac26f': return arg<=4
    if tag=='ac27': return k%2==1
    if tag=='ac24g': return (k&4)!=0
    if tag=='ac24f': return k>=4
    if tag=='ac27f': return k%2==1
    if tag=='ac5f': return 256<=w<=2048 and arg==256
    if tag=='ac29f': return (k&8)!=0
    if tag in ('ac30f', 'ac30'): return arg<=4
    if tag in ('ac31', 'ac32'): return arg==32
    if tag in ('ac31f', 'ac32f'): return (k&32)!=0
    return True

def process(path):
    rows = defaultdict(list)
    result = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            key = (r['tag'],)+tuple(int(r[k]) for k in ('width','batch','heads','arg','kind'))
            a,b = ((float(r[x+'1_us'])+float(r[x+'2_us']))*.5 for x in ('a','b'))
            rows[key].append((a,b,a/b))
    for key,v in rows.items():
        a,b,r = map(median,zip(*v))
        result[key[0],primary(*key)].append((r,key[1:],a,b))
    return result

def summary(v):
    ratios = [x[0] for x in v]
    return (len(v),median(x[2] for x in v),median(x[3] for x in v),
            geometric_mean(ratios),sum(x>=1.05 for x in ratios),sum(x<1 for x in ratios),min(ratios))

if __name__=='__main__':
    for filename in sys.argv[1:]:
        for key,v in process(Path(filename)).items():
            print(filename,key,'cells %d before %.4f after %.4f geomean %.4f >=5%% %d losses %d min %.4f'%summary(v),'worst',min(v)[1])


