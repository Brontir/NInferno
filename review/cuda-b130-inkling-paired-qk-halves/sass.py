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
        if 'ninferno3ops' not in sym:continue
        m=re.search(r'([A-Za-z_]+_kernel|depth_short_(?:out|sums))(I.+?EE)?E',sym)
        if not m:
            print('other',sym,file=sys.stderr)
            continue
        name=m.group(1)+(m.group(2)or '')
        if '4alt'in sym:name='alt'+sym.split('4alt',1)[1][0]+name
        assert name not in names,name
        ins=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P[\dT]+\s+)?([A-Z0-9_]+)',s,re.M)
        words=re.findall(r'/\* 0x([a-f0-9]{16}) \*/',s)
        assert len(words)==len(ins)*2,(name,len(words),len(ins))
        c=Counter(ins)
        names[name]=(len(ins)-c['NOP'],len(ins),c['SHFL'],c['FADD'],c['FFMA'],c['BRA'],hashlib.sha256(''.join(words).encode()).hexdigest())
    return names
for i in range(1,len(sys.argv),4):
    arch,old,new,bench=sys.argv[i:i+4]
    a,b,c=get(old),get(new),get(bench)
    assert a.keys()==b.keys()
    diff=[k for k in a if a[k]!=b[k]]
    focus='attention_kernelILi3ELb1EE'
    print(arch,'changed',diff,'of',len(a),file=sys.stderr)
    print(arch,'mismatch',[k for k,v in c.items()if ('alt'not in k and a.get(k)!=v)or (k=='altP'+focus and b[focus]!=v)],file=sys.stderr)
    for version,m in [('old',a),('new',b),('bench',c)]:
        for k in sorted(m):
            out.writerow([arch,version,k,*m[k]])
        print(arch,version,m[focus][:4],file=sys.stderr)
