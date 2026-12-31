"""Report ablations, long vs cold prompt speedups and absolute savings."""
from pathlib import Path
from statistics import median, geometric_mean as gm
from collections import defaultdict
import sys
from verify import PHASES,records,compact

def run(root):
    grouped=defaultdict(list)
    for phase,path,rows in records(root):
        if phase=='release':
            for kv in 'FK':
                chosen=[r for r in rows if r['kv']==kv and r['arm']=='C']
                print(path.name,kv,compact(chosen))
                for label,test in [('cold',lambda x:x['prior']==0),('prior',lambda x:x['prior']>0),('long',lambda x:x['prior']>=8192)]:
                    part=[x for x in chosen if test(x)]
                    if part:print(' ',label,compact(part))
                for r in chosen:
                    if r['width'] in (17,1024) and r['prior'] in (0,12288) and r['hq']==24:
                        print('  24/4 W%d H%d %.2f -> %.2f us (%.2f saved)'%(r['width'],r['prior'],r['current_us'],r['arm_us'],r['saved_us']))
        for r in rows:grouped[phase,r['kv'],r['arm']].append(r)
    for key,rows in sorted(grouped.items()):
        print(*key,compact(rows))
        if key[0]=='release' and key[-1]=='C':
            for route in ('parallel','mixed','sweep'):
                part=[r for r in rows if r['route']==route]
                if part:print(' ',route,compact(part))
            for h,q in ((8,2),(16,2),(16,4),(24,4)):
                part=[r for r in rows if (r['hq'],r['hkv'])==(h,q)]
                if part:print(' ',h,q,compact(part))
            for r in sorted(rows,key=lambda t:t['over_best'])[:5]:
                print('  minimum',r['device'],r['hq'],r['hkv'],r['width'],r['prior'],f"{r['over_current']:.4f}x current, {r['over_best']:.4f}x best, {r['wins_best']} wins")
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples')
