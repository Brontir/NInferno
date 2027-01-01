from pathlib import Path
from proof import read
import sys,hashlib,csv
def digest(b):return hashlib.sha256(b).hexdigest()if b else ''
def obj(n,s):return read('cpo'+n+s+'.obj')
def main(n):
   z='86' if n=='86'else ''
   a=obj(z,'stock')
   h=read('cpe'+z+'hold.obj')
   for variant in ['U','F']:
      b=obj(z,'safe' if variant=='U' else variant)
      target='attention_kernelILi3ELb1EE'
      assert target in a
      key='probe_kernelILi3ELb1ELb1ELb1ELb'+('1'if variant=='F'else'0')+'EE'
      print(n,variant,len(a),len(b),sum(a[k]==b[k]for k in a.keys()&b.keys()),len(a[target]),len(b[target]),len(h[key]),a[target]==h[target],b[target]==h[key])
      with open('audit'+n+variant+'.csv','w',newline='')as f:
         out=csv.writer(f,lineterminator='\n')
         out.writerow('kernel old_bytes new_bytes old_sha256 new_sha256 probe_base probe_candidate'.split())
         for k in sorted(a):
             c=key if k==target else k
             out.writerow([k,len(a[k]),len(b[k]),digest(a[k]),digest(b[k]),digest(h.get(k)),digest(h.get(c))])
if __name__=="__main__":
    for n in sys.argv[1:]:main(n)
