#!/usr/bin/env python3
"""Compare padded SM instructions, stripping only the compilation unit and fixture namespace."""
import csv,hashlib,re,sys,subprocess
def read(p):
    data=subprocess.check_output(['cuobjdump','--dump-sass',p]).decode()
    out={}
    for s in data.split('Function : ')[1:]:
        sym=s.splitlines()[0]
        if not any(x in sym for x in ('narrow_down_kernel','moe_wide_prepare','moe_wide_kernel')):continue
        sym=re.sub(r'^\S*?(moe_wide_prepare|moe_wide_kernel|narrow_down_kernel)',r'\1',sym)
        words=re.findall(r'/\* 0x([a-f0-9]{16}) \*/',s)
        assert words and not len(words)%2 and sym not in out
        op=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P[\dT]+\s+)?([A-Z0-9_]+)',s,re.M)
        out[sym]=(len(words)*8,len([v for v in op if v!='NOP']),op.count('HMMA'),op.count('LDS'),op.count('STS'),hashlib.sha256(''.join(words).encode()).hexdigest())
    return out
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version bytes nonnop hmma lds sts sha256 symbol'.split())
for i in range(1,len(sys.argv),4):
    arch,old,new,bench=sys.argv[i:i+4]
    a,b,c=map(read,[old,new,bench])
    assert len(b)==len(a)+1 and a.keys()<=b.keys() and len(c)==3
    diff=[k for k in a if a[k]!=b[k]]
    print(arch,'prior',len(a),'unrelated changes',diff,file=sys.stderr)
    print(arch,'new bytes',sum(b[k][0]for k in b if k not in a),'mismatch',[k for k in c if c[k]!=(a.get(k)or b.get(k))],file=sys.stderr)
    for version,t in [('before',a),('after',b),('timed',c)]:
        for k in sorted(t):
            out.writerow([arch,version,*t[k],k])
