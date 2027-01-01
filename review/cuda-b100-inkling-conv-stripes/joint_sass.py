#!/usr/bin/env python3
"""Compare padded SASS slots and static opcode counts in the Inkling CUDA TUs."""
from collections import Counter
import csv,re,sys,subprocess
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version function nonnop slots ldg stg ffma bra'.split())
def get(path):
    body=subprocess.check_output(['cuobjdump','--dump-sass',path]).decode()
    names={}
    for s in body.split('Function : ')[1:]:
        sym=s.splitlines()[0]
        m=re.search(r'(conv(?:_pair|_strip|_prepare)?_kernel|prepare(?:_stripes)?_kernel)(I.+?EE)?E',sym)
        if not m:continue
        name=m.group(1)+(m.group(2)or '')
        assert name not in names
        instructions=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z0-9_]+)',s,re.M)
        c=Counter(instructions)
        names[name]=(len(instructions)-c['NOP'],len(instructions),c['LDG'],c['STG'],c['FFMA'],c['BRA'])
    return names
for i in range(1,len(sys.argv),3):
    arch,old,new=sys.argv[i:i+3]
    a,b=get(old),get(new)
    assert len(a)==19 and len(b)==22,(len(a),len(b))
    print(arch,'changed',[(k,v,b[k])for k,v in a.items()if b[k]!=v],file=sys.stderr)
    print(arch,'extra',[v for k,v in b.items() if k not in a],file=sys.stderr)
    for version,m in [('old',a),('new',b)]:
        for k in sorted(m):
            out.writerow([arch,version,k,*m[k]])
        print(arch,version,'total slots',sum(v[1] for v in m.values()),file=sys.stderr)
