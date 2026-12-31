"""Compare old/new full IQ2 production translation units against the standalone measurement TU."""
import csv,hashlib
from pathlib import Path
import re,subprocess,sys

def read(path):
    proc=subprocess.Popen(['cuobjdump','--dump-sass',str(path)],stdout=subprocess.PIPE)
    bodies={}
    current=None
    for line in proc.stdout:
        if b'Function : ' in line:
            name=line.split(b'Function : ',1)[1].strip().decode()
            current=None
            if re.search(r'(?:16step_tile_kernel|24iq2_down_moe_gemm_kernel|15moe_gemm_kernel)I',name):
                if name in bodies:raise ValueError(('duplicate',name))
                bodies[name]=current=bytearray()
        elif current is not None:
            word=re.search(rb'/\* 0x([0-9a-f]{16}) \*/',line)
            if word:current.extend(bytes.fromhex(word[1].decode()))
    if proc.wait()!=0:raise ValueError('cuobjdump failed')
    if not bodies or not all(len(v)>0 and len(v)%16==0 for v in bodies.values()):
        raise ValueError('no instruction words')
    return {k:(len(v),hashlib.sha256(v).hexdigest()) for k,v in bodies.items()}

def main(argv):
    a,p,c=map(read,argv[1:4])
    if len(p)!=len(a)+2:raise ValueError('expected two extra GateUp bodies')
    retained=[k for k in a if '16step_tile_kernel' in k and k in p]
    assert len(retained)==2 and all('StageE1' in k and a[k]==p[k] for k in retained)
    print('retained fallback bytes',sum(a[k][0]for k in retained),file=sys.stderr)
    print('full kernels before → after:',len(a),len(p),file=sys.stderr)
    print('instruction bytes before → after:',sum(z[0]for z in a.values()),sum(z[0]for z in p.values()),file=sys.stderr)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('symbol','old_bytes','new_bytes','old_sha256','new_sha256','measured_a_sha256','measured_h_sha256','a_match','h_match','unchanged','retained_fallback'))
    n=na=np=unchanged=0
    for k in sorted(a):
        u=k.replace('8Iq2Signs','9Iq2SPairs') if '16step_tile_kernel' in k else k
        if u not in p:u=k
        hasprobe=bool(k in c and u in c and k!=u)
        out.writerow([k,a[k][0],p[u][0],a[k][1],p[u][1],c[k][1] if hasprobe else '',c[u][1] if hasprobe else '',int(c[k]==a[k]) if hasprobe else '',int(c[u]==p[u]) if hasprobe else '',int(p[u]==a[k]),int(k in retained)])
        n+=hasprobe
        na+=hasprobe and c[k]==a[k]
        np+=hasprobe and c[u]==p[u]
        unchanged+=p[u]==a[k]
    print('matched before, after, targets, unchanged:',na,np,n,unchanged,file=sys.stderr)
    if n==0:raise ValueError('no measured kernels')

if __name__=='__main__':main(sys.argv)
