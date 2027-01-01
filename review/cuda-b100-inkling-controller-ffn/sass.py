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
        if not any(x in sym for x in ('expand_six','down_triple','update_ffn')):continue
        wk=re.search(r'(?:down_triple|expand_six|update_ffn)ILi[0-9]+E',sym)[0]
        assert wk not in names,wk
        instructions=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P[\dT]+\s+)?([A-Z0-9_]+)',s,re.M)
        words=re.findall(r'/\* 0x([a-f0-9]{16}) \*/',s)
        assert len(words)==len(instructions)*2,(wk,len(words),len(instructions))
        digest=hashlib.sha256(b''.join(int(x,16).to_bytes(8,'little')for x in words)).hexdigest()
        c=Counter(instructions)
        names[wk]=(len(instructions)-c['NOP'],len(instructions),c['LDG'],c['STG'],c['HMMA'],c['BRA'],digest)
    assert len(names)in(5,8)
    return names

for i in range(1,len(sys.argv),4):
    arch,old,new,wrapped=sys.argv[i:i+4]
    a,b,c=get(old),get(new),get(wrapped)
    assert a.keys()<=b.keys() and b.keys()==c.keys()
    assert len(b.keys()-a.keys())==3
    diff=[k for k in a if b[k]!=a[k]]
    mismatch=[k for k in b.keys()-a.keys() if b[k]!=c[k]]
    print(arch,'changed existing',diff,'new bytes',sum(b[k][1] for k in b.keys()-a.keys())*16,'mismatch',mismatch,file=sys.stderr)
    for version,m in [('old',a),('new',b),('harness',{k:v for k,v in c.items()if k not in a})]:
        for k in sorted(m):
            out.writerow([arch,version,k,*m[k]])
