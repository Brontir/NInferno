"""Summarize final route measurements and ptxas resources. Python 3.9+."""
from pathlib import Path
from statistics import geometric_mean as gm
import sys,re
from verify import parse,summary,PHASES

def spills(log):
    lines=log.read_text('utf-8').splitlines()
    result={}
    for i,line in enumerate(lines):
        if 'Compiling entry function' not in line or 'causal_prompt_kernel' not in line:continue
        m=re.search(r'(StockCodec|Int8PromptCodec|Fp8PromptCodec)ELi\d+ELi\d+ELb([01])E.*?GeometryILi256ELi(\d+)ELi(\d+)',line)
        if not m:continue
        name,p,q,k=m.groups()
        shape=('P' if p=='1' else 'S',int(q),int(k))
        label='stock' if name=='StockCodec' else 'new'
        d=' '.join(lines[i+2:i+5])
        sp=re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads',d)
        rg=re.search(r'Used (\d+) registers',d)
        if not sp or not rg:continue
        result.setdefault(shape,{})[label]=(int(rg[1]),int(sp[1]),int(sp[2]))
    return result

def compact(r):
    n,a,b,c,x,y,lo,ly,l,p,r,q,da=summary(r)
    return f'{n:3} {a:.2f} -> {c:.2f} ratio {x:.4f}, min {lo:.4f}, losses {l}, >1% {r}, conservative {y:.4f}, min {ly:.4f}, losses {p}, >1% {q}'

def collect(path,phase):
    rows=list(parse(path,phase))
    arm=PHASES[phase][-1]
    result=[i for i in rows if i['arm']==arm]
    print(path.name,compact(result))
    diff=spills(path/'test.log')
    details={k: v for k,v in diff.items() if v.get('stock')!=v.get('new')}
    print('ptxas registers, spill stores, spill loads for stock and final',len(diff),'kernels per version',
          'changes',details or 'none')
    if diff:
        for sched in ('S','P'):
            allvals=sorted(set(t['new'] for k,t in diff.items() if k[0]==sched and 'new' in t))
            print('  ',sched,allvals)
    for name,pred in [
        ('parallel',lambda i:i['swept']==0),('sweep',lambda i:i['swept']==i['width']),('mixed',lambda i:0<i['swept']<i['width']),
        ('short',lambda i:i['width']<=256),('wide',lambda i:i['width']>256),('wide parallel',lambda i:i['width']>256 and i['swept']==0),
        ('cold',lambda i:i['width']==i['keys']),('history',lambda i:i['width']<i['keys']),
        ('append',lambda i:i['mode']=='append'),('cached',lambda i:i['mode']=='cached'),
        ('16/2',lambda i:i['hq']==16 and i['hkv']==2),('24/4',lambda i:i['hq']==24),('8/2',lambda i:i['hq']==8),('16/4',lambda i:i['hq']==16 and i['hkv']==4)]:
        rr=list(filter(pred,result))
        if rr:print('  ',name,compact(rr))
    for i in sorted(result,key=lambda t:t['over_current'])[:2]+[j for j in result if j['hq']==16 and j['hkv']==2 and j['mode']=='append' and j['width'] in (1024,4096)]:
        print('  %d/%d %s %dx%d (swept %d) %.2f->%.2f %.3fx saved %.2f'%(i['hq'],i['hkv'],i['mode'],i['width'],i['keys'],i['swept'],i['current_us'],i['arm_us'],i['over_current'],i['saved_us']))
    print('  ablation',compact([i for i in rows if i['arm']=='B']))
    return result

def main():
    phase=list(PHASES)[-1]
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples'
    allrows=[]
    for path in sorted((root/phase).glob('RTX_*')):
        allrows.extend(collect(path,phase))
    if not allrows:raise ValueError('no final data in '+str(root))
    print('pooled',compact(allrows))
if __name__=='__main__':main()
