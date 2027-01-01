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
        m=re.search(r'([A-Za-z_]+_kernel|original|fixed|depth_short_(?:out|sums))(I.+?EE)?E',sym)
        if not m:
            print('other',sym,file=sys.stderr)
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

for i in range(1,len(sys.argv),4):
    arch,old,new,bench=sys.argv[i:i+4]
    a,b,c=get(old),get(new),get(bench)
    changes=[k for k in a if b.get(k)!=a[k]]
    added=[k for k in b if k not in a]
    k='depth_pair_out_kernel'
    mismatch=[name for name in c if name.startswith('depth_pair')and c[name]!=b.get(name)]
    if c['original']!=a[k]:mismatch.append('original')
    print(arch,'changed',changes,'of',len(a), 'added',len(added),'byte delta',16*(b[k][1]-a[k][1]),'harness mismatch',mismatch,file=sys.stderr)
    assert len(added)==0 and k in changes
    for version,t in [('old',a),('new',b),('bench',c)]:
        for k in sorted(t):
            out.writerow([arch,version,k,*t[k]])
