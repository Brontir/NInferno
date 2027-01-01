#!/usr/bin/env python3
"""Compare padded SM code in production before and after the edit, alongside the pilot."""
from collections import Counter
import csv,hashlib,re,sys,subprocess
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version function nonnop slots hmma fadd ldg bra sha256_sass'.split())
def get(path):
    body=subprocess.check_output(['cuobjdump','--dump-sass',path]).decode()
    names={}
    for s in body.split('Function : ')[1:]:
        sym=s.splitlines()[0]
        if 'ninferno3ops6detail7generic' not in sym:continue
        name=sym.split('7generic')[1].split('EEEv')[0]
        if '3old'not in name and 'down_triple' in name:name=name.replace('ELb0','')
        assert name not in names,name
        ins=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P[\dT]+\s+)?([A-Z0-9_]+)',s,re.M)
        words=re.findall(r'/\* 0x([a-f0-9]{16}) \*/',s)
        assert len(words)==len(ins)*2,(name,len(words),len(ins))
        c=Counter(ins)
        names[name]=(len(ins)-c['NOP'],len(ins),c['HMMA'],c['FADD'],c['LDG'],c['BRA'],hashlib.sha256(''.join(words).encode()).hexdigest())
    return names

for i in range(1,len(sys.argv),4):
    arch,old,new,bench=sys.argv[i:i+4]
    a,b,c=get(old),get(new),get(bench)
    changes=[k for k in a if b.get(k)!=a[k]]
    added=[k for k in b if k not in a]
    mismatch=[k for k in b if b[k]!=c.get(k)]
    mismatch.extend('old '+k for k in a if 'down_triple' in k and a[k]!=c.get('3old'+k))
    print(arch,'changed',changes,'of',len(a), 'added',len(added),'bytes',16*sum(b[k][1]for k in added),'harness mismatch',mismatch,file=sys.stderr)
    assert len(added)==2 and len(a)==8
    for version,t in [('old',a),('new',b),('bench',c)]:
        for k in sorted(t):
            out.writerow([arch,version,k,*t[k]])
