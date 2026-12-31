"""Compare IQ3 Down before/after, or IQ2_XS production A and X against their kit."""
import subprocess
import re
import sys
import hashlib

def label(sym):
    if 'iq3s_downILb' in sym: return 'IQ3_S'
    if 'iq3xxs_downI' in sym: return 'IQ3_XXS-frag' if 'FragDecoder' in sym else 'IQ3_XXS'
    if 'iq2xs_shortILb' in sym: return 'iq2xs_short'
    if 'iq2_down_moe_gemm_kernelI' in sym and 'GgmlIq2XsDecoder' in sym: return 'A'
    if ('18relocated_moe_gemm' in sym and 'GgmlIq2XsDecoder' in sym and
        'ILi4ELi1ELi1ELi1ELi1EEELNS2_5StageE2E' in sym): return 'A'
    return None

def read(path):
    names=subprocess.check_output(['cuobjdump','--dump-elf-symbols',path]).decode()
    names=[row.split()[-1] for row in names.splitlines() if 'STO_ENTRY' in row and label(row)]
    if not names: raise ValueError('no kernels in '+path)
    text=subprocess.check_output(['cuobjdump','--dump-sass','--function',','.join(names),path]).decode()
    data={}
    for section in text.split('Function : ')[1:]:
        sym=section.splitlines()[0].strip()
        key=label(sym)
        if not key: continue
        if 'Lb1E' in sym or '18relocated_moe_gemm' in sym: key+='-relocated'
        code='\n'.join(x.split('*/',1)[1].split('/*')[0].strip() for x in section.splitlines()[1:] if re.search(r'/\*[0-9a-f]{4,}\*/',x))
        if not code or key in data: raise ValueError('bad '+key)
        data[key]=code
    return data

a,b=map(read,sys.argv[1:])
assert len(a) in (2,4) and set(a)<=set(b),list(a)
for k in sorted(a):
    s=a[k]
    sig=hashlib.sha256(s.encode()).hexdigest()
    counts=[len(re.findall(r'\b'+m+r'\b',s))for m in ('LDG','LDS','PRMT','SHFL','HMMA')]
    status = 'MATCH'
    if s != b[k]:
        assert k.startswith('IQ3_')
        old, new = s.splitlines(), b[k].splitlines()
        assert len(old) == len(new)
        i, = [j for j in range(len(old)) if old[j] != new[j]]
        assert re.fullmatch(r'LOP3\.LUT R\d+, R\d+, 0x30, RZ, 0xc0, !PT ;',old[i])
        assert new[i] == old[i].replace('0x30','0x1f0')
        assert all(((tid >> 1)&0x30) == ((tid >> 1)&0x1f0) for tid in range(128))
        status = 'MASK_DELTA@'+str(i+1)+' '+old[i]+' -> '+new[i]+' '+hashlib.sha256(b[k].encode()).hexdigest()
    print(k,len(s.splitlines()),*counts,sig,status)
