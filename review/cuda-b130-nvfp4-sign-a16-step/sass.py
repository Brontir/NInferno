#!/usr/bin/env python3
"""Compare production and standalone pre-link SM code, retaining padded instructions."""
import csv,hashlib,re,sys,subprocess
def read(p):
    data=subprocess.check_output(['cuobjdump','--dump-sass',p]).decode()
    out={}
    for s in data.split('Function : ')[1:]:
        sym=re.sub(r'^_ZN\d+_INTERNAL_.*?8ninferno3ops','_ZN_INTERNAL_8ninferno3ops',s.splitlines()[0])
        words=re.findall(r'/\* 0x([a-f0-9]{16}) \*/',s)
        assert words and not len(words)%2 and sym not in out
        op=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P[\dT]+\s+)?([A-Z0-9_]+)',s,re.M)
        out[sym]=(len(words)*8,len([v for v in op if v!='NOP']),op.count('PRMT'),op.count('LOP3'),op.count('SHF'),hashlib.sha256(''.join(words).encode()).hexdigest())
    return out
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version role bytes nonnop prmt lop3 shf sha256 symbol'.split())
def down(k):return 'step_tile_kernel'in k and 'StageE2E'in k
for i in range(1,len(sys.argv),4):
    arch,old,new,bench=sys.argv[i:i+4]
    a,b,c=map(read,[old,new,bench])
    assert len(a)==len(b) and all(k in b for k in a if not down(k))
    diff=[k for k in a if not down(k) and a[k]!=b[k]]
    print(arch,'prior',len(a)-4,'unrelated changes',diff,file=sys.stderr)
    for version,t in [('before',a),('after',b)]:
        keys=[k for k in t if down(k)]
        assert len(keys)==4
        print(arch,version,'bytes',sum(t[k][0]for k in keys),'harness mismatch',[k for k in keys if c.get(k)!=t[k]],file=sys.stderr)
        for k in sorted(t):
            out.writerow([arch,version,'down' if down(k)else 'other',*t[k],k])
        for k in sorted(keys):out.writerow([arch,'timed-'+version,'down',*c[k],k])
