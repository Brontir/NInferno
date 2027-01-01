"""Audit production and benchmark CUDA objects before linking.
python3 proof.py old.o merged.o iq2.o iq1m.o iq1s.o >sass.csv
"""
import re,sys,subprocess,csv,hashlib,collections
def read(obj):
    out={}
    p=subprocess.Popen(['cuobjdump','--dump-sass',obj],stdout=subprocess.PIPE)
    section=None
    for line in p.stdout:
        if b'Function : 'in line:
            f=line.split(b'Function : ',1)[1].strip().decode()
            section=None
            if '_ZN8ninferno3ops6detail3moe'not in f or not re.search(r'(?:17mixed_step_kernel|16step_tile_kernel|15moe_gemm_kernel|18relocated_moe_gemm)I',f):continue
            k=f[f.index('_ZN8ninferno3ops6detail3moe'):]
            k=re.sub(r'\d+_GLOBAL__N__\S+?(?=8XxsSigns)','',k)
            if k in out:raise ValueError(('duplicate',k))
            out[k]=section=(bytearray(),bytearray(),collections.Counter())
        elif section is not None:
            word=re.search(rb'/\* 0x([0-9a-f]{16}) \*/',line)
            if not word:continue
            b=bytes.fromhex(word[1].decode())
            section[0].extend(b)
            # Ignore a changed address for a module-global LUT on sm_120a. Keep
            # opcodes, registers, order, issue controls and every other bit.
            lut=re.search(rb'(LDCU?)\.64 \w+, c\[0x4\]\[(0x[0-9a-f]+)\]',line)
            if lut:
                off=int(lut[2],16)
                unit=8 if lut[1]==b'LDCU'else 4
                val=int.from_bytes(b,'big')
                assert off%unit==0 and ((val>>40)&255)==off//unit
                section[2][hex(off)]+=1
                b=(val-((off//unit)<<40)).to_bytes(8,'big')
            section[1].extend(b)
    assert not p.wait()and out and all(o[0] and len(o[0])%16==0 for o in out.values())
    def sha(v):return hashlib.sha256(v).hexdigest()
    return {k:[len(o),sha(o),sha(n),' '.join(f'{a}x{b}' for a,b in sorted(c.items()))] for k,(o,n,c) in out.items()}
if __name__=='__main__':
    runs=list(map(read,sys.argv[1:]))
    col=['old','new','iq2','iq1m','iq1s'][:len(runs)]
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['symbol']+[x+'_'+s for x in col for s in ('bytes','raw','normalized','lut')])
    for k in sorted(runs[0].keys()|runs[1].keys()):
        out.writerow([k]+sum((d.get(k,['']*4)for d in runs),[]))
