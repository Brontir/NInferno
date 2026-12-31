import csv,statistics as st,sys,collections as cc,json,pathlib,re,math
base=pathlib.Path(sys.argv[1])
for p in sorted(base.glob('*/'+(sys.argv[2]if len(sys.argv)>2 else 'chain')+'/data.csv')):
 f=p.parent
 if not (f/'test.rc').exists():continue
 assert (f/'test.rc').read_text().strip()=='0'
 lines=(f/'check.log').read_text().splitlines()
 assert 'depth=83 seed=317111' in lines[0]
 checks=lines[1:]
 assert len(checks)==8 and all('exact ok T='in x for x in checks)
 assert {int(x.split('exact ok T=')[-1])for x in checks}==set(range(9,17))
 errors=[float(x)for l in checks for x in re.findall('max_scaled=([^ ]+)',l)]
 assert len(errors)==32 and max(errors)<.006
 print(f.parent.name,'max scaled',max(errors))
 data=cc.defaultdict(lambda:cc.defaultdict(dict))
 for x in csv.DictReader(p.open()):
  assert int(x['hidden'])==2048
  k=(int(x['T']),x['cache'])
  i=int(x['trial'])
  assert x['label'] not in data[k][i]
  data[k][i][x['label']]=float(x['us'])
  assert 0<float(x['us'])<math.inf
 assert len(data)==16
 actual=[]
 for k,r in sorted(data.items()):
  expected=('stock','up','down','both')
  assert set(r)==set(range(20))
  assert all(set(v)==set(expected)for v in r.values())
  assert all(list(r[i])==list(r[i-1])[::-1]for i in range(1,len(r),2))
  meds={l:st.median(v[l]for v in r.values())for l in expected}
  actual.append({'T':k[0],'cache':k[1],**meds})
 print('medians in us')
 for reg in ['all','warm','cold']:
  rows=[x for x in actual if reg=='all'or x['cache']==reg]
  print(reg,len(rows),*[round(st.median(x[f]for x in rows),5)for f in expected])
  for old,new in [('stock','up'),('stock','down'),('stock','both'),('up','both'),('down','both')]:
   ratios=[x[old]/x[new]for x in rows]
   print(old,new,round(st.median(ratios),5),round(min(ratios),5),sum(v>=1.05 for v in ratios),sum(v<1 for v in ratios))
