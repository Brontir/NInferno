"""Compare IQ4_XS A and X in production and the confirmation kit before linking."""
from pathlib import Path
import subprocess,re,sys,hashlib
def read(path):
    names=subprocess.check_output(['cuobjdump','--dump-elf-symbols',path]).decode()
    def entry(sym):
        if '10iq4xs_downILb' in sym:return 'X-relocated' if 'ILb1' in sym else 'X'
        if '16GgmlIq4XsDecoder' in sym and 'ILi4ELi1ELi1ELi1ELi1EEELNS2_5StageE2E' in sym:
            if 'moe_gemm_kernel' in sym:return 'A'
            if 'relocated_moe_gemm' in sym:return 'A-relocated'
    names=[row.split()[-1] for row in names.splitlines() if 'STO_ENTRY' in row and entry(row)]
    if not names:raise ValueError('no kernels')
    text=subprocess.check_output(['cuobjdump','--dump-sass','--function',','.join(names),path]).decode()
    data={}
    for section in text.split('Function : ')[1:]:
        sym=section.splitlines()[0].strip()
        key=entry(sym)
        if not key: continue
        code='\n'.join(x.split('*/',1)[1].split('/*')[0].strip() for x in section.splitlines()[1:] if re.search(r'/\*[0-9a-f]{4,}\*/',x))
        if not code or key in data: raise ValueError('bad '+key)
        data[key]=code
    return data
a,b=map(read,sys.argv[1:])
assert len(a)==4 and set(a)==set(b),list(a)
for k in sorted(a):
    s=a[k]
    sig=hashlib.sha256(s.encode()).hexdigest()
    counts=[len(re.findall(r'\b'+m+r'\b',s))for m in ('LDG','PRMT','SHFL','HMMA')]
    print(k,len(s.splitlines()),*counts,sig,'MATCH' if s==b[k] else 'DIFFERENT')
assert a==b
