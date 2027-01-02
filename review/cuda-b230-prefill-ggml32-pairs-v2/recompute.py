from pathlib import Path
import csv
from summarize import summarize

def regime(tag,k):
 a,b,c,m,r=map(int,k.split('_'))
 return 'offset' if m==2 else 'primary' if (a//1024)*c>=512 else 'transition' if a*c>=262144 else 'short'

def by_grid(entries,first,tag):
 allstats=[]
 for name in (first,tag):
  data=[x for x in entries if x['candidate']==name]
  if not data:continue
  for key in ['gate','bucket','location','repeatcodec','codec','control','original','pattern']:
   segment=[]
   for r in data:
    d,f,t,m,o=map(int,r['case'].split('_'))
    limit=(512+d//1024-1)//(d//1024)
    if key=='gate':g={'primary':'full grid','transition':'transition grid','short':'short','offset':'offset'}[regime('simplenatural',r['case'])]
    elif m==2:continue
    elif key=='bucket':
     if d*t<262144: continue
     count=d//1024*t
     g='below 256' if count<256 else '256 to 511' if count<512 else '512 to 1023' if count<1024 else '1024 or more'
    elif key=='location':
     if t not in (limit-1,limit,limit+1):continue
     g={-1:'below limit',0:'at limit',1:'above limit'}[t-limit]
    elif key=='codec':
     if regime(tag,r['case'])!='primary':continue
     g={4:'Q4_0',5:'Q4_1',6:'Q5_0',7:'Q5_1'}[f]
    elif key=='control':
     if d==2048 and t==128:g='2048 x 128'
     elif d==2816 and t==384:g='2816 x 384'
     elif d==1536 and t==1024:g='1536 x 1024'
     else:continue
    elif key=='pattern':
     if d!=2048 or t!=128:continue
     g='repeated 2048 x 128' if m==1 else 'scattered 2048 x 128'
    elif key=='repeatcodec':
     if d!=2048 or t!=128 or m!=1:continue
     g='repeated '+{4:'Q4_0',5:'Q4_1',6:'Q5_0',7:'Q5_1'}[f]
    elif key=='original':
     if d*t<262144:continue
     g='all original grids'
    segment.append(dict(r,regime=g,primary='0'))
   for stats in summarize(segment,False):allstats.append(dict(candidate=name,**stats))
 return allstats

p=Path(__file__).parent
rows=[]
for file in ('initial-results.csv','results.csv'):
 with (p/file).open() as f: rows.extend(csv.DictReader(f))
stats=by_grid(rows,'simple','simplenatural')
with (p/'comparison.csv').open() as f:
 assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in stats]
print('comparison.csv verified')
