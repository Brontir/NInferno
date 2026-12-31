from pathlib import Path
import subprocess,re,collections,sys,hashlib
def read(n):
    s=subprocess.check_output(['cuobjdump','--dump-sass',n]).decode()
    out={}
    for section in s.split('Function : ')[1:]:
        sym=section.splitlines()[0].strip()
        if 'paired_iq3s_gate' in sym:label='P'
        elif 'R8GatePairINS2_12W4a8Iq3SHeld' in sym and 'ELi8ELNS2_5StageE1E' in sym and 'moe_r8_kernel' in sym:label='A'
        else:continue
        code='\n'.join(x.split('*/',1)[1].split('/*')[0].strip() for x in section.splitlines()[1:] if re.search(r'/\*[0-9a-f]{4}\*/',x))
        print(n,label,len(code.splitlines()),hashlib.sha256(code.encode()).hexdigest())
        out[label]=code
    return out
left=read(sys.argv[1]);right=read(sys.argv[2])
for label in 'AP':
 print(label,left[label]==right[label])
 if left[label]!=right[label]:
    import difflib
    print('\n'.join(list(difflib.unified_diff(left[label].splitlines(),right[label].splitlines(),n=0))[:18]))
