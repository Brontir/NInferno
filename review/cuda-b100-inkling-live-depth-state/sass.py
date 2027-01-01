#!/usr/bin/env python3
"""Compare padded code words in Inkling 2 CUDA objects, excluding CUDA runtime support."""
from collections import Counter
import csv,hashlib,re,sys,subprocess
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version function nonnop slots ldg stg ffma bra sha256_sass'.split())
def get(path,harness=False):
    body=subprocess.check_output(['cuobjdump','--dump-sass',path]).decode()
    names={}
    for s in body.split('Function : ')[1:]:
        sym=s.splitlines()[0]
        if 'ninferno3ops' not in sym:continue
        if harness:
            if not any(k in sym for k in ('depth_short_sums','depth_dense_out')):continue
            sym=sym.replace('depth_dense_out','depth_short_out')
        m=re.search(r'([A-Za-z_]+_kernel|depth_short_(?:sums|out))(I.+?EE)?E',sym)
        if not m:
            print('other',sym,file=sys.stderr)
            continue
        name=m.group(1)+(m.group(2)or '')
        assert name not in names,name
        instructions=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P[\dT]+\s+)?([A-Z0-9_]+)',s,re.M)
        words=re.findall(r'/\* 0x([a-f0-9]{16}) \*/',s)
        assert len(words)==len(instructions)*2,(name,len(words),len(instructions))
        digest=hashlib.sha256(b''.join(int(x,16).to_bytes(8,'little')for x in words)).hexdigest()
        c=Counter(instructions)
        names[name]=(len(instructions)-c['NOP'],len(instructions),c['LDG'],c['STG'],c['FFMA'],c['BRA'],digest)
    return names
for i in range(1,len(sys.argv),4):
    arch,old,new,harness=sys.argv[i:i+4]
    a,b,c=get(old),get(new),get(harness,True)
    added=b.keys()-a.keys()
    assert not a.keys()-b.keys() and len(added)in(3,6) and all(k.startswith('depth_short_')for k in added)
    diff=[k for k in a if a[k]!=b[k]]
    mismatch=[k for k in sorted(added) if b[k]!=c[k]]
    print(arch,'changed',len(diff),'/',len(a),diff,'added bytes',sum(b[k][1]*16 for k in added),'harness mismatch',mismatch,file=sys.stderr)
    for version,m in [('old',a),('new',b),('harness',{k:c[k]for k in sorted(added)})]:
        for k in sorted(m):
            out.writerow([arch,version,k,*m[k]])
