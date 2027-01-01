#!/usr/bin/env python3
"""Compare padded SM code words in the isolated production TU and the harness TU before linking."""
from collections import Counter
import csv,hashlib,re,sys,subprocess
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version wk nonnop slots ldg stg hmma bra sha256_sass'.split())
def get(path):
    body=subprocess.check_output(['cuobjdump','--dump-sass',path]).decode()
    names={}
    for s in body.split('Function : ')[1:]:
        sym=s.splitlines()[0]
        if not any(x in sym for x in ('expand_six','down_triple')):continue
        wk=int(re.search(r'(?:down_triple|expand_six)ILi([0-9]+)E',sym)[1])
        assert wk not in names,wk
        instructions=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P[\dT]+\s+)?([A-Z0-9_]+)',s,re.M)
        words=re.findall(r'/\* 0x([a-f0-9]{16}) \*/',s)
        assert len(words)==len(instructions)*2,(wk,len(words),len(instructions))
        digest=hashlib.sha256(b''.join(int(x,16).to_bytes(8,'little')for x in words)).hexdigest()
        c=Counter(instructions)
        names[wk]=(len(instructions)-c['NOP'],len(instructions),c['LDG'],c['STG'],c['HMMA'],c['BRA'],digest)
    assert names.keys() in ({8,16},{1,2,4,8,16})
    return names

for i in range(1,len(sys.argv),5):
    arch,old,new,wrapped,stack=sys.argv[i:i+5]
    a,b,c=get(old),get(new),get(wrapped)
    stack_result=get(stack)
    assert b==stack_result
    assert a.keys()=={8,16} and b.keys()=={1,2,4,8,16} and c.keys()==b.keys()
    print(arch,'changed existing', [k for k in a if b[k]!=a[k]],'wrapper diff',[k for k in b if c[k]!=b[k]],'added text bytes',sum(b[k][1] for k in (1,2,4))*16,file=sys.stderr)
    for version,m in [('old',a),('proposed',b),('harness',c),('stack',stack_result)]:
        for k in sorted(m):
            out.writerow([arch,version,k,*m[k]])
