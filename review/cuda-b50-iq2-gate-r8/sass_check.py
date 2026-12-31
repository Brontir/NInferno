from pathlib import Path
import subprocess,re,collections,sys,hashlib,csv
def read(n):
    s=subprocess.check_output(['cuobjdump','--dump-sass',n]).decode()
    out={}
    for section in s.split('Function : ')[1:]:
        sym=section.splitlines()[0].strip()
        if 'ELNS2_5StageE1E' not in sym:continue
        if not any(el in sym for el in ['moe_r8_kernel','relocated_moe_r8']):continue
        match=re.search(r'(W4a8Iq2(?:SFrag|XsLevels|SLevels))',sym)
        slot=re.search(r'ILi4ELi1EEELi([24])E',sym)
        if not match or not slot:continue
        key=(match[1],int(slot[1]),'relocated' if 'relocated_moe_r8' in sym else 'plain','P' if 'R8GatePair' in sym else 'A')
        code='\n'.join(x.split('*/',1)[1].split('/*')[0].strip() for x in section.splitlines()[1:] if re.search(r'/\*[0-9a-f]{4}\*/',x))
        out[key]=code
    return out
left=read(sys.argv[1]);right=read(sys.argv[2])
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['codec','nt','layout','arm','instructions','sha256','match'])
for label in sorted(right):
 code=right[label]
 writer.writerow((*label,len(code.splitlines()),hashlib.sha256(code.encode()).hexdigest(),code==left.get(label)))
if len(right)!=24 or right!=left:sys.exit(1)
