import csv,math,statistics as st,sys,collections as cc,re
from pathlib import Path
def geom(a):return math.exp(st.mean(math.log(x)for x in a))
def inspect(path):
 print(path.parts[-3])
 log=(path.parent/'check.log').read_text()if(path.parent/'check.log').is_file()else''
 if log:
  print(log.splitlines()[0], 'pass',log.count('PASS hv'), 'end',log.splitlines()[-1])
  if 'FAIL'in log or 'PASS ALL'not in log:
   print(log[-300:]);return
  if 'FP64='in log:print('peak FP64',max(map(float,re.findall('FP64=([^ ]+)',log))))
 allrows=cc.defaultdict(lambda:cc.defaultdict(dict))
 for r in csv.DictReader(path.open()):
  u=float(r['us']);assert math.isfinite(u) and u>0
  levels=allrows[int(r['hv']),int(r['layers']),int(r['batch']),int(r['accepted'])][int(r['trial'])]
  assert int(r['order'])==len(levels)
  levels[int(r['arm'])]=u
 if not allrows:return
 m={}
 for k,by in allrows.items():
  assert len(by)%2==0
  assert all(list(by[j-1])==list(by[j])[::-1]for j in range(1,len(by),2))
  m[k]={arm:st.median(r[arm]for r in by.values())for arm in by[0]}
 arms=sorted(next(iter(m.values())))
 print('width    stock    best',*arms)
 for t in sorted(set(k[-1]for k in m)):
  z=[r for k,r in m.items()if k[-1]==t]
  print('%3d %8.2f %8.2f'%(t,geom([r[0]for r in z]),geom([min(r[0],r[1])for r in z])),*['%.3f'%geom([min(r[0],r[1])/r[i]for r in z])for i in arms])
 for lo,hi in [(1,4),(6,16),(8,16),(12,32),(8,32),(1,32)]:
  z=[r for k,r in m.items()if lo<=k[-1]<=hi]
  if not z:continue
  ranks=[]
  for i in arms[2:]:
   ratios=[min(r[0],r[1])/r[i]for r in z]
   ranks.append((i,round(geom(ratios),4),round(min(ratios),4),sum(v>=1.05 for v in ratios),len(z)))
  print((lo,hi),sorted(ranks,key=lambda x:x[1],reverse=True)[:3])
 if len(arms)>=10:
  for k,r in sorted(m.items()):
   if k[-1]>=6:print(k,' '.join('%.2f'%r[i]for i in [0,1,3,6,7,9]))
 return m
if __name__=='__main__':
 for name in sys.argv[1:]:
  p=Path(name)
  for f in [p]if p.is_file()else p.glob('*/rf/data.csv'):inspect(f)
