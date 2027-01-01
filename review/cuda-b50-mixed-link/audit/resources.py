from pathlib import Path
import subprocess,re,csv,sys
def mixed(f):
    text=subprocess.check_output(['cuobjdump','--dump-resource-usage',str(f)]).decode()
    data=[]
    for k,line in re.findall(r'Function ([^\n]*17mixed_step_kernel[^\n]*):\s*\n\s*([^\n]*)',text):
        codec='IQ1_M' if 'Iq1MDecoder' in k else 'IQ1_S' if 'Iq1SDecoder'in k else'IQ2_XXS'
        moved=int('ELb1EEE' in k)
        d=dict(re.findall(r'(REG|STACK|SHARED|LOCAL):(\d+)',line))
        data.append([codec,moved,*[int(d[z])for z in ('SHARED','REG','LOCAL','STACK')]])
    assert len(data)==6 and len(set(tuple(x[:2])for x in data))==6,(f,data)
    return sorted(data)
if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('input gate relocated shared registers local stack'.split())
    for name in sys.argv[1:]:
        for row in mixed(name):out.writerow([Path(name).name,*row])
