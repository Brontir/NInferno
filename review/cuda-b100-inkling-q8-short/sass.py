#!/usr/bin/env python3
"""Compare padded SM code words in the isolated production TU and the harness TU before linking."""
from collections import Counter
import csv,hashlib,re,sys,subprocess
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version wk nonnop slots ldg stg wait pre_ld hmma bra sha256_sass'.split())
def get(path):
    body=subprocess.check_output(['cuobjdump','--dump-sass',path]).decode()
    names={}
    for s in body.split('Function : ')[1:]:
        sym=s.splitlines()[0]
        if 'q8_short_store' not in sym:continue
        wk=16
        assert wk not in names,wk
        instructions=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P[\dT]+\s+)?([A-Z0-9_]+)',s,re.M)
        words=re.findall(r'/\* 0x([a-f0-9]{16}) \*/',s)
        assert len(words)==len(instructions)*2,(wk,len(words),len(instructions))
        digest=hashlib.sha256(b''.join(int(x,16).to_bytes(8,'little')for x in words)).hexdigest()
        c=Counter(instructions)
        first=instructions.index('ACQBULK')if 'ACQBULK' in instructions else -1
        before=Counter(instructions[:max(0,first)])
        pre=before['LDG']+before['LD']
        if first>=0:assert pre==4 and not before['LD']
        names[wk]=(len(instructions)-c['NOP'],len(instructions),c['LDG'],c['STG'],first,pre,c['HMMA'],c['BRA'],digest)
    assert names.keys()=={16}
    return names

for i in range(1,len(sys.argv),3):
    arch,old,new=sys.argv[i:i+3]
    a,b=get(old),get(new)
    assert a==b
    print(arch,'changed existing', [k for k in a if b[k]!=a[k]],'added text bytes',sum(a[k][1] for k in a)*16,file=sys.stderr)
    for version,m in [('object',a),('harness',b)]:
        for k in sorted(m):
            out.writerow([arch,version,k,*m[k]])
