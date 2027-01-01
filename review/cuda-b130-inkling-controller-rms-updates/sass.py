#!/usr/bin/env python3
"""Compare padded SM code in production before and after the edit, alongside the pilot."""
from collections import Counter
import csv,hashlib,re,sys,subprocess
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version function nonnop slots shfl fadd ffma bra sha256_sass'.split())
def get(path):
    body=subprocess.check_output(['cuobjdump','--dump-sass',path]).decode()
    names={}
    for s in body.split('Function : ')[1:]:
        sym=s.splitlines()[0]
        if 'ninferno3ops' not in sym or 'pair_normIL'in sym:continue
        m=re.search(r'([A-Za-z_]+_kernel|depth_short_(?:out|sums))(I.+?EE)?E',sym)
        if not m:
            assert 'norm_band'in sym or 'fixed_norm'in sym,sym
            continue
        name=m.group(1)+(m.group(2)or '')
        if '4arm'in sym:name='arm'+sym.split('4arm',1)[1][0]+name
        assert name not in names,name
        ins=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P[\dT]+\s+)?([A-Z0-9_]+)',s,re.M)
        words=re.findall(r'/\* 0x([a-f0-9]{16}) \*/',s)
        assert len(words)==len(ins)*2,(name,len(words),len(ins))
        c=Counter(ins)
        names[name]=(len(ins)-c['NOP'],len(ins),c['SHFL'],c['FADD'],c['FFMA'],c['BRA'],hashlib.sha256(''.join(words).encode()).hexdigest())
    return names

for i in range(1,len(sys.argv),5):
    arch,old,new,bench,mixed=sys.argv[i:i+5]
    a,b,c=get(old),get(new),get(bench)
    changes=[k for k in a if b.get(k)!=a[k]]
    added=[k for k in b if k not in a]
    mismatch=[k for k in c if k in b and c[k]!=b.get(k)]
    stock=[k for k in c if k in a]
    print(arch,'changed',changes,'of',len(a), 'added',len(added),'bytes',16*sum(b[k][1]for k in added),'harness mismatch',mismatch,file=sys.stderr)
    combo=get(mixed)
    assert len(added)==1 and len(stock)==3 and not changes and not mismatch
    assert all(combo[k]==v for k,v in b.items()) and len(combo)==len(b)+3
    for version,t in [('old',a),('new',b),('bench',c),('combined',combo)]:
        for k in sorted(t):
            out.writerow([arch,version,k,*t[k]])
