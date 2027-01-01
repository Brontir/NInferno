"""Compare emitted CUDA instruction words for complete production and probe TUs."""
import re,sys,subprocess,csv,hashlib
def read(obj):
    out={}
    p=subprocess.Popen(['cuobjdump','--dump-sass',obj],stdout=subprocess.PIPE)
    section=None
    for line in p.stdout:
        if b'Function : 'in line:
            f=line.split(b'Function : ',1)[1].strip().decode()
            section=None
            if '_ZN8ninferno3ops6detail3moe'not in f or not re.search(r'(?:16step_tile_kernel|24iq2_down_moe_gemm_kernel|15moe_gemm_kernel|18relocated_moe_gemm|15iq2s_frag_short|11iq2xs_short|12iq2xxs_short)I',f):continue
            k=f[f.index('_ZN8ninferno3ops6detail3moe'):]
            k=re.sub(r'\d+_GLOBAL__N__\S+?(?=(?:15iq2s_frag_short|11iq2xs_short|12iq2xxs_short|8XxsSigns|7XxsDown))','',k)
            if k in out:raise ValueError(('duplicate',k))
            out[k]=section=bytearray()
        elif section is not None:
            word=re.search(rb'/\* 0x([0-9a-f]{16}) \*/',line)
            if word:section.extend(bytes.fromhex(word[1].decode()))
    assert not p.wait()and out and all(o and len(o)%16==0 for o in out.values())
    return {k:(len(o),hashlib.sha256(o).hexdigest())for k,o in out.items()}
if __name__=='__main__':
    a,b=map(read,sys.argv[1:3])
    h=read(sys.argv[3]) if len(sys.argv)>3 else {}
    print(f'old: {len(a)}, new: {len(b)}, timing: {len(h)}',file=sys.stderr)
    print(f'bytes: {sum(v[0]for v in a.values())} -> {sum(v[0]for v in b.values())}',file=sys.stderr)
    print('retained',sum(a.get(k)==v for k,v in b.items()),'new',len(b.keys()-a.keys()),file=sys.stderr)
    for k in sorted(b):
        if k not in a: print('added',k,b[k][0],'matches probe',b[k]==h.get(k),file=sys.stderr)
        if h and k in h and k in a: print('existing',k[27:50],b[k][0],'matches probe',b[k]==h.get(k),file=sys.stderr)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('kernel old_bytes new_bytes old_sha256 new_sha256 probe_sha256'.split())
    for k in sorted(a.keys()|b.keys()):
        x,y,z=[d.get(k,('',''))for d in (a,b,h)]
        out.writerow([k,x[0],y[0],x[1],y[1],z[1]])
