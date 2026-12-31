from pathlib import Path
import math,csv,statistics as st,collections as cc,sys
def geom(a):return math.exp(st.mean(math.log(x)for x in a))
def inspect(f):
 print('/'.join(f.parts[-4:]))
 check=f.parent/'check.log'
 if not check.is_file():return
 lines=check.read_text().splitlines();print(lines[0],lines[-1],len(lines)-2)
 if 'PASS ALL'not in lines[-1]:print(lines[-5:]);return
 assert len(lines)==44
 allrows=cc.defaultdict(lambda:cc.defaultdict(dict))
 for r in csv.DictReader(f.open()):
  m=allrows[int(r['hv']),int(r['batch']),int(r['width']),int(r['accepted']),int(r['side'])][int(r['trial'])]
  assert len(m)==int(r['order'])
  v=[float(r[k])for k in ['producer','fold','both']]
  assert all(t>0 and math.isfinite(t)for t in v) and abs(v[2]-v[1]-v[0])<2
  m[int(r['arm'])]=v
 assert len(allrows)==40
 values=[]
 for k,r in sorted(allrows.items()):
  assert len(r)%2==0 and all(list(r[t-1])==list(r[t])[::-1]for t in range(1,len(r),2))
  m=[[st.median(v[a][i]for v in r.values()) for i in range(3)]for a in range(3)]
  values.append((k,m))
  print(k,'  '.join('/'.join(f'{v:.1f}'for v in a)for a in m),'   ','  '.join('/'.join(f'{b/v:.3f}'for b,v in zip(m[0],a))for a in m[1:]))
 for lo,hi in [(1,4),(5,8),(12,16),(24,64),(32,64),(48,64)]:
  mm=[m for k,m in values if lo<=k[3]<=hi]
  print((lo,hi),len(mm),*[[round(geom([m[0][i]/m[j][i]for m in mm]),4)for i in range(3)]for j in [1,2]])
if __name__=="__main__":
 for arg in sys.argv[1:]:
  p=Path(arg)
  for f in [p]if p.is_file()else p.glob('*/*/data.csv'):
   if 'producer'in f.open().readline():inspect(f)
