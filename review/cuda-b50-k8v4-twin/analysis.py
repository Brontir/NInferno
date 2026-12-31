"""Read the paired medians for the K8V4 worker investigation. Python 3.9+."""
from pathlib import Path
from statistics import geometric_mean as gm
import sys
from collections import defaultdict
from verify import PHASES,records,compact

def run(root):
    grouped=defaultdict(list)
    for phase,path,rows in records(root):
        if phase in ('few','gate'):
            agents={'few':('H','F','D','E'),'gate':('C','F','D','E')}
            small,wide,plain,pair=agents[phase]
            cells=defaultdict(dict)
            for x in rows:cells[x['hq'],x['width'],x['prior']][x['arm']]=x
            hit=[v for v in cells.values() if v[small]['route']=='workers']
            print(phase,path.name,'admitted for 16 rows',len(hit))
            for alt in (plain,pair,wide):
                ratios=[v[small]['over_current']/v[alt]['over_current'] for v in hit]
                print(' ',small,'over',alt,f'{gm(ratios):.4f}x min {min(ratios):.4f}',sum(i>=1 for i in ratios),'at parity or faster')
            def fits(v):
                t=v[wide]
                return ((t['hq']//t['hkv']*t['width']+31)//32)*t['hkv']*t['at_once']<=t['sms']
            extra=[v[wide] for v in cells.values() if v[small]['route']=='outside' and fits(v)]
            if extra: print('  additional grids at 32 rows',compact(extra))
        if phase in ('dispatch','cross','twin','joint','twin0','joint0'):
            chosen=[r for r in rows if r['arm']=='C' and r['route']=='workers']
            print(phase,path.name,compact(chosen))
            for label,test in [('cold',lambda x:x['prior']==0),('prior',lambda x:x['prior']>0)]:
                part=[x for x in chosen if test(x)]
                if part: print(' ',label,compact(part))
            for r in chosen:
                if r['width']==17 and r['prior']==2048:
                    print('  %d/%d W17 H2048 %.3f -> %.3f us (%.3f saved, %.4fx, %.4fx strong)'%(r['hq'],r['hkv'],r['current_us'],r['arm_us'],r['saved_us'],r['over_current'],r['over_best']))
        for r in rows:grouped[phase,r['route'],r['arm']].append(r)
    for key,rows in sorted(grouped.items()):
        print(*key,compact(rows))
        if key[0] in ('dispatch','cross','twin','joint','twin0','joint0') and key[-1]=='C' and key[1]=='workers':
            if key[0] in ('twin','joint','twin0','joint0'):
                def small(r):
                    return ((r['hq']//r['hkv']*(r['width']-r['swept'])+15)//16)*r['hkv']*r['at_once']<=r['sms']
                for s in (True,False):
                    part=[r for r in rows if small(r)==s]
                    if part: print('  16 grid fits' if s else '  unique to 32',compact(part))
            for h,q in ((8,2),(16,2),(16,4),(24,4)):
                part=[r for r in rows if (r['hq'],r['hkv'])==(h,q)]
                if part: print(' ',h,q,compact(part))
            for r in sorted(rows,key=lambda t:t['over_best'])[:5]:
                print('  minimum',r['device'],r['hq'],r['hkv'],r['width'],r['prior'],f"{r['over_current']:.4f}x current, {r['over_best']:.4f}x best, {r['wins_best']} wins")
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples')
