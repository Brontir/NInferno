"""Same-shape paired ratios for the forced CTA-size experiment."""
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean
import csv
from verify import parse

groups=defaultdict(list)
for path in sorted((Path(__file__).parent/'samples'/'gate').glob('*')):
    rows=list(parse(path,'gate'))
    checks={(r['width'],r['prior']):r for r in rows if r['arm']=='F'}
    trials=defaultdict(lambda:defaultdict(dict))
    with (path/'run.csv').open('r',encoding='ascii') as f:
        for x in csv.DictReader(f):
            trials[int(x['w']),int(x['keys'])-int(x['w'])][x['sample']][x['arm']]=(float(x['first'])+float(x['last']))*.5
    for (w,prior),tt in trials.items():
        r=checks[w,prior]
        fits=(0<((r['hq']//r['hkv']*(w-r['swept'])+31)//32)*r['hkv']*r['at_once']<=r['sms'])
        smaller=r['route']=='workers'
        scopes=['32']+(['both'] if smaller else ['32-only']) if fits else ['outside']
        for view in scopes:
            for a in ('A','B','D','E','G','AB','ABDEG')+(('C','ABCDEG') if smaller else ()):
                groups[view,a].append(median(min(t[q] for q in a)/t['F'] for t in tt.values()))
for (view,a),v in groups.items():
    print(view,'F vs',a,len(v),'%.5fx min %.5f'%(geometric_mean(v),min(v)),sum(t>=1 for t in v),'at parity or faster',sum(t>=1.05 for t in v),'>=5%')
