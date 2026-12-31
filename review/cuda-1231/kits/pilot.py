import csv,statistics as st,sys,collections as cc,json,pathlib,re,math
base=pathlib.Path(sys.argv[1])
kind=sys.argv[2]
assert kind in ('hc','hd')
if '684'in str(base):assert kind=='hc'
for p in sorted(base.glob('*/'+kind+'/rank.csv')):
 folder=p.parent
 h=kind=='hc'
 lines=(folder/'check.log').read_text().splitlines()
 assert (folder/'test.rc').read_text().strip()=='0'
 if h:
  sms=int(lines[0].split()[0].split('=')[-1])
  assert lines[1]=='HC seed=317067 turns=16 mode=4'
  checks=lines[2:]
  assert len(checks)==96
  assert all('final max_scaled=' in x and 'exact ok'in x for x in checks)
  peak=max(float(re.search('final max_scaled=([^ ]+)',x)[1])for x in checks)
  assert peak<.006
 else:
  checks=lines[1:]
  assert len(checks)==11
  assert all('paired max_abs=' in x and 'exact ok'in x for x in checks)
  peak=max(float(re.search('paired max_abs=([^ ]+)',x)[1])for x in checks)
  assert peak<.0001
 print(folder.parent.name,kind,'peak',peak)
 rank=list(csv.DictReader(p.open()))
 data=cc.defaultdict(lambda:cc.defaultdict(dict))
 for x in csv.DictReader((folder/'data.csv').open()):
  k=(int(x['hidden']),int(x['T']),x['cache'])
  i=int(x['trial'])
  assert x['label'] not in data[k][i]
  data[k][i][x['label']]=float(x['us'])
  assert 0<float(x['us'])<math.inf
 assert len(rank)==len(data)==(192 if h else 16)
 actual=[]
 for k,r in data.items():
  expected=('stock','simt','tile8','tile16','wide','final')if h else ('stock','simt','paired')
  assert set(r)==set(range(16 if h else 20))
  assert all(set(v)==set(expected)for v in r.values())
  assert all(list(r[i])==list(r[i-1])[::-1]for i in range(1,len(r),2))
  meds={l:st.median(v[l]for v in r.values())for l in expected}
  best=min(expected[:-1],key=meds.get)
  old=meds[best];new=meds[expected[-1]]
  a=next(x for x in rank if k==(int(x['hidden']),int(x['T']),x['cache']))
  assert float(a['best_ratio'])==old/new
  region='serial'if not h or (1024<k[0]<=32*sms) else ('small' if k[0]<=1024 else 'multiple')
  actual.append({**a,'region':region})
 for reg in ['serial','H2048','warm','cold','small','multiple']:
  rows=[x for x in actual if reg==x['region'] or (x['region']=='serial'and (reg==x['cache']or (reg=='H2048' and x['hidden']=='2048')))]
  if not rows:continue
  print(reg,len(rows),*[round(st.median(float(x[f])for x in rows),5)for f in ['stock_us','best_us','new_us','best_ratio']],round(min(float(x['best_ratio'])for x in rows),5),sum(float(x['best_ratio'])>=1.05 for x in rows),sum(float(x['best_ratio'])<1 for x in rows),sum(int(x['wins'])for x in rows))
  if reg=='serial':
   print('below5',[(x['hidden'],x['T'],x['cache'],round(float(x['best_ratio']),4))for x in rows if float(x['best_ratio'])<1.05][:12])
