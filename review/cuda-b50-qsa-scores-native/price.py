import csv,sys,statistics as st
from collections import defaultdict
from pathlib import Path
def prices(path):
 products=defaultdict(dict)
 for x in csv.DictReader(open(path,newline='')):
    w,b,n=map(int,(x['w'],x['b'],x['keys']))
    if w not in (3,4) or int(x['warm']):continue
    k=w,b,n
    pairs=products[k].setdefault(int(x['sample']),{})
    pairs[x['arm']]=(float(x['first'])+float(x['last']))/2
 for k,p in sorted(products.items()):
    assert len(p)==(21 if path.parent.parent.name=='valid' else 11)
    a,b,c,z,t=map(st.median,zip(*((v['B'],min(v[i] for i in 'ABCDE'),v['F'],v['B']-v['F'],min(v[i] for i in 'ABCDE')-v['F']) for v in p.values())))
    yield (*k,a,b,c,10*z,10*t)
if __name__=='__main__':
 root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'samples'
 writer=csv.writer(sys.stdout,lineterminator='\n')
 writer.writerow('phase gpu w b keys dispatch_us best5_us new_us save10_dispatch_us save10_best5_us'.split())
 for phase in ('strict','repeat','valid'):
    for path in sorted((root/phase).glob('*/run.csv')):
       rows=list(prices(path))
       for w,b,n,*v in rows:
            writer.writerow([phase,path.parent.name,w,b,n,*[f'{x:.5f}' for x in v]])
       for b in (1,3,4):
            sel=[r for r in rows if r[1]==b]
            if not sel:continue
            print(phase,path.parent.name,b,f'{sum(x[-2]>21 for x in sel)} of {len(sel)}, vs best5 {sum(x[-1]>21 for x in sel)}, medians {st.median(x[-2] for x in sel):.2f}/{st.median(x[-1] for x in sel):.2f} µs',file=sys.stderr)
