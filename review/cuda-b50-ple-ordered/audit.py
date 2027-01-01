import csv, io, re, hashlib, subprocess as sp, sys
from pathlib import Path
def compare685():

 def grab(t,sm):
  obj=Path(sys.argv[1 if t=='base683' else 2])/('final-'+sm+'-qwen4_ple-qwen4_ple.obj')
  out=sp.check_output(['cuobjdump','--dump-sass',str(obj)]).decode(errors='replace')
  tab={}
  for sec in out.split('Function : ')[1:]:
   name=sec.splitlines()[0].strip()
   norm=re.sub(r'^\S*?_ZN8ninferno3ops\d+_GLOBAL__N__\w{8}_12_qwen4_ple_cu_\w{8}(?:_\d+)?(?=\d{2}ple_)','_ZN8ninferno3ops',name).replace('ELi0EEE','EEE')
   words=re.findall(r'/\* 0x([0-9a-f]{16}) \*/',sec)
   b=bytes.fromhex(''.join(words))
   assert b and norm not in tab
   tab[norm]=[len(b),hashlib.sha256(b).hexdigest()]
  return tab
 out=io.StringIO()
 wr=csv.writer(out,lineterminator='\n')
 wr.writerow(['sm','entry','before_bytes','before_sha256','after_bytes','after_sha256'])
 for sm in ('75','86','89','120a'):
  a=grab('base683',sm);b=grab('z672',sm)
  for n in sorted(set(a)|set(b)):wr.writerow([sm,n,*a.get(n,['','']),*b.get(n,['',''])])
  # print(sm,len(a),len(b),sum(a[n]==b.get(n)for n in a),sum(v[0]for v in b.values())-sum(v[0]for v in a.values()),[n[-55:] for n in a if b.get(n)!=a[n]][:4])
 sys.stdout.buffer.write(out.getvalue().encode())
compare685()
