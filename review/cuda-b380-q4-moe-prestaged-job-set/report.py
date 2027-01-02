from pathlib import Path
import collections,csv,statistics as st,sys
def get(path):
 samples=collections.defaultdict(lambda: collections.defaultdict(list))
 with Path(path).open(encoding='utf-8-sig')as f:
  for row in csv.DictReader(f):
   key=(row['format'],int(row['k']),int(row['rows']),int(row['seed']))
   a,b,c,d=map(float,(row['a1_us'],row['b1_us'],row['b2_us'],row['a2_us']))
   group=samples[key]
   group['stock'].append((a+d)/2)
   group[row['arm']].append((b+c)/2)
   group['pair'+row['arm']].append((a+d)/(b+c))
 result=[]
 for (fmt,k,n,seed),vals in sorted(samples.items()):
  m={s:st.median(v) for s,v in vals.items()}
  assert len(vals['R'])==len(vals['B'])
  stock=min(m['stock'],m['R'])
  result.append(dict(format=fmt,k=k,rows=n,seed=seed,stock=stock,candidate=m['B'],paired=m['pairB'],strict=min(m['pairB'],stock/m['B']),**{a:m[a]/m['B']for a in m if len(a)==1 and a not in 'BR'}))
 return result
def summary(rows,key='strict'):
 rr=[v[key]for v in rows]
 return [len(rows),round(st.geometric_mean(v['stock'] for v in rows),4),round(st.geometric_mean(v['candidate'] for v in rows),4),round(st.geometric_mean(rr),5),sum(n>=3 for n in rr),sum(n>=1.05 for n in rr),sum(n<1 for n in rr),round(min(rr),5),round(max(rr),5)]
def report(path):
 rows=get(path)
 for key in ['strict','paired']+[k for k in rows[0] if len(k)==1 and k!='k']:
  print(path,key,summary(rows,key));print(min(rows,key=lambda x:x[key]))
 for n in sorted(set(v['rows']for v in rows)):
  print(n,summary([v for v in rows if v['rows']==n]))
 with Path(path).with_name('cells.csv').open('w',newline='',encoding='utf-8')as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=="__main__":
 for path in sys.argv[1:]: report(path)
