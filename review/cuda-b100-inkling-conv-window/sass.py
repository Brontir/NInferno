#!/usr/bin/env python3
"""One line per convolution kernel in the before/after Inkling 2 translation units.

Usage: python3 sass.py 86 OLD86.obj NEW86.obj 89 OLD89.obj NEW89.obj 120a OLD120.obj NEW120.obj
"""
import re,sys,subprocess,csv
from collections import Counter
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version function step dynamic add tile instructions all_slots loads stores fma branches'.split())
def inspect(path):
    s=subprocess.check_output(['cuobjdump','--dump-sass',path]).decode()
    names={}
    for section in s.split('Function : ')[1:]:
        name=section.splitlines()[0]
        m=re.search(r'(conv(?:_pair|_strip)?_kernel)ILi(\d+)ELb([01])E(?:Lb([01])ELb([01])E)?E',name)
        if not m:continue
        key=(m[1],int(m[2]),int(m[3]),int(m[4]or '0'),int(m[5]or '0'))
        assert key not in names
        instructions=re.findall(r'^\s*/\*[a-f0-9]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z0-9_]+)',section,re.M)
        counts=Counter(instructions)
        names[key]=len(instructions)-counts['NOP'],len(instructions),counts['LDG'],counts['STG'],counts['FFMA'],counts['BRA']
    return names
for i in range(1,len(sys.argv),3):
    arch,old,new=sys.argv[i:i+3]
    a,b=inspect(old),inspect(new)
    assert len(a)==11 and len(b)==17,(len(a),len(b))
    for k in a:

        assert a[k]==b[k],(k,a[k],b[k])
    for version,m in [('old',a),('new',b)]:
        for k in sorted(m):
            out.writerow([arch,version,*k,*m[k]])
        print(arch,version,'total slots',sum(v[1] for v in m.values()),file=sys.stderr)
