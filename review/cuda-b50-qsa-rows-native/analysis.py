"""Route splits, practical verification cost and resource use. Python 3.9+."""
from pathlib import Path
from statistics import median, geometric_mean as gm
import sys,re
from verify import parse,compact,summary

def show(rows):
    n,a,b,x,lo,l,r,c,strict,_=summary(rows)
    return f'{n:4} {a:.3f} -> {b:.3f} us {x:.5f}x min {lo:.5f} losses {l} (>1% {r}) >=5% {c}'

def resources(log):
    lines=log.read_text('utf-8').splitlines()
    out={}
    for i,line in enumerate(lines):
        if 'Compiling entry function' not in line:continue
        m=re.search(r'(stock_)?qsa_row_kernelILi(\d+)ELb([01])ELi(\d+)ELi(\d+)E',line)
        if not m:continue
        old,g,whole,warps,words=m.groups()
        data=' '.join(lines[i+2:i+5])
        sp=re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads',data)
        rg=re.search(r'Used (\d+) registers',data)
        if sp and rg:
            out.setdefault((int(g),int(whole),int(words)),{})['old' if old else 'new']=(int(rg[1]),int(sp[1]),int(sp[2]))
    changes={k:v for k,v in out.items() if v.get('old')!=v.get('new')}
    print('  ptxas (registers, spill stores, loads) changed',changes or 'none','of',len(out),'kernels')

def report(rows):
    if not rows:return
    proper=[x for x in rows if x['route'] in ('one','dense','long')]
    if proper:
        print('  all changed paths',show(proper))
        lo=min(proper,key=lambda t:t['over_current'])
        print('  worst',*(lo[k] for k in ('device','route','hq','width','batch','keys','skew','wins')))
    for mode in ('one','dense','long','unchanged','whole'):
        part=[x for x in rows if x['route']==mode]
        if part: print(' ',mode,show(part))
    long=[x for x in rows if x['route']=='long']
    if not long:return
    for cat,col in [('mask','skew'),('heads','hq'),('batch','batch')]:
        for v in sorted(set(t[col] for t in long)):
            print(' ',cat,v,show([t for t in long if t[col]==v]))
    for n in sorted(set(t['keys'] for t in long)):
        for w,b in ((3,1),(4,1),(3,4),(4,4)):
            chunk=[i for i in long if i['hq']==16 and i['width']==w and i['batch']==b and i['keys']==n]
            if not chunk:continue
            costs=[10*i['saved_us'] for i in chunk]
            print('  W%d B%d K%d through 10 layers: %.2f us (%.2f to %.2f)'%(w,b,n,median(costs),min(costs),max(costs)))

def main(root):
    for phase in ('pilot','launch','repeat','controls','balance'):
        total=[]
        for path in sorted((root/phase).glob('RTX_*')):
            rows=list(parse(path,phase))
            print(phase,path.name)
            if phase=='pilot':
                for arm in 'BCDEFGH':print(' ',arm,compact([x for x in rows if x['arm']==arm]))
                total.extend(x for x in rows if x['arm']=='H')
            else:
                resources(path/'test.log')
                report(rows)
                total.extend(rows)
        if total:
            print(phase,'pooled')
            report(total)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples')
