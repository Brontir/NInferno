"""Compare wide disassembly and inspect the narrow kernels after bash build.sh."""
import re
import sys
import subprocess
from collections import Counter

binary = sys.argv[1] if len(sys.argv)>1 else './qsa'
sass = subprocess.check_output(['cuobjdump','-sass',binary],text=True)
wide = {}
for block in sass.split('Function : '):
    name = block.splitlines()[0]
    m = re.search(r'(stock|qsa)_score_kernelILi(\d+)E(?:Lb(\d)E)?',name)
    if not m:
        continue
    side,r,split = m.groups()
    inst = re.findall(r'/\*[0-9a-fA-F]+\*/\s+([^;\n]+);',block)
    words = re.findall(r'/\* (0x[\da-fA-F]{16}) \*/',block)
    print(f'{side} R={r} split={split or "0"}', ' '.join(
        f'{op}={sum(op in s for s in inst)}' for op in ('HMMA.', 'LDGSTS', 'LDSM.', 'BAR.')))
    if r=='16':
        wide[side] = words
        continue
    if r in ('2','4'):
        print('\n'.join('  '+s for s in inst if re.search(r'\b(?:HMMA|FMNMX|FFMA|FMUL)\b',s)))
if set(wide) != {'stock','qsa'} or not all(wide.values()):
    raise SystemExit('Could not decode both R=16 functions')
print('R=16 identical instruction encodings:',wide['stock']==wide['qsa'])
