"""Show all SASS differences between IQ2_XXS SM120a production and probe."""
import re,sys,subprocess,csv
def read(obj):
    out={}
    p=subprocess.Popen(['cuobjdump','--dump-sass',obj],stdout=subprocess.PIPE)
    section=None
    for line in p.stdout:
        if b'Function : 'in line:
            f=line.split(b'Function : ',1)[1].strip().decode()
            section=None
            if '_ZN8ninferno3ops6detail3moe'not in f or not re.search(r'(?:16step_tile_kernel|12iq2xxs_short|15moe_gemm_kernel|18relocated_moe_gemm)I',f):continue
            k=f[f.index('_ZN8ninferno3ops6detail3moe'):]
            k=re.sub(r'\d+_GLOBAL__N__\S+?(?=(?:12iq2xxs_short|7XxsDown))','',k)
            if k in out:raise ValueError(('duplicate',k))
            out[k]=section=[]
        elif section is not None and re.search(rb'/\* 0x([0-9a-f]{16}) \*/',line):
            section.append(' '.join(line.decode().strip().split()))
    assert not p.wait()and out and all(o and len(o)%2==0 for o in out.values())
    return out
a,b=read(sys.argv[1]),read(sys.argv[2])
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(('symbol','production','probe'))
for k in sorted(a.keys()&b.keys()):
    assert len(a[k])==len(b[k])
    for x,y in zip(a[k],b[k]):
        if x!=y:out.writerow((k,x,y))
