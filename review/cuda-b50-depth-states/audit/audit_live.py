from pathlib import Path
import subprocess,re,hashlib,csv,sys
def read(p):
    data={}
    proc=subprocess.Popen(["cuobjdump","--dump-sass",str(p)],stdout=subprocess.PIPE)
    active=None
    for line in proc.stdout:
        if b'Function : 'in line:
            active=None
            s=line.split(b'Function : ',1)[1].strip().decode()
            m=re.search(r'(depth_mix_(?:out|token|sums)_kernel|early_kernel|local_kernel)(.*?)(?:Ev|E)NS\d+_9MixParams',s)
            if not m:continue
            k=m[1]+m[2]
            if k in data:raise ValueError((k,p))
            data[k]=active=bytearray()
        elif active is not None:
            word=re.search(rb'/\* 0x([0-9a-f]{16}) \*/',line)
            if word:active.extend(bytes.fromhex(word[1].decode()))
    assert not proc.wait() and data and all(o and len(o)%16==0 for o in data.values())
    return data
def digest(b):return hashlib.sha256(b).hexdigest()if b else ''
def emit(sm,arm,probe):
   n=sm if sm!='120' else ''
   a=read('cpo'+n+'stock.obj')
   b=read('cpo'+n+arm+'.obj')
   h=read('cpe'+n+probe+'.obj')
   base='depth_mix_out_kernel'
   def remap(k):
      if k==base+'ILi12EE':return base
      if k.startswith(base+'ILi'):return k.replace(base,base+'_live')[:-2]+'ELb0EE'
      return k
   assert all(v==h[k] for k,v in a.items() if 'token' not in k)
   print(sm,arm,probe,len(a),len(b),sum(a[k]==b[k]for k in a.keys()&b.keys()),sum(map(len,a.values())),sum(map(len,b.values())))
   with open('audit'+sm+arm+'-'+probe+'.csv','w',newline='')as f:
      out=csv.writer(f,lineterminator='\n')
      out.writerow('kernel previous_bytes new_bytes previous_sha256 new_sha256 probe measured_sha256'.split())
      for k in sorted(b):
          v=b[k]
          c=remap(k)
          w=a.get(k,a.get(base) if c==base else None)
          if c not in h or h[c]!=v:
             if 'token'not in k or w!=v:raise ValueError(c)
          out.writerow([k,len(w) if w else '',len(v),digest(w),digest(v),c if c in h else '',digest(h.get(c))])
if __name__=="__main__":
    for n in ('86','89','120'):emit(n,*sys.argv[1:])
