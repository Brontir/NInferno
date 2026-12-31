"""Compare unlinked Down instructions in a production build and the graph test kit."""
import argparse
import csv
import hashlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

def read(path):
    names=subprocess.check_output(['cuobjdump','--dump-elf-symbols',path]).decode()
    names=[row.split()[-1] for row in names.splitlines()
           if 'STO_ENTRY' in row and '15moe_w4a8_kernel' in row
           and 'ILi64ELi64ELi2ELi2EEELNS2_5StageE2E' in row]
    if not names:
        raise ValueError('no Down kernels in '+path)
    text=subprocess.check_output(['cuobjdump','--dump-sass','--function',','.join(names),path]).decode()
    out={}
    for section in text.split('Function : ')[1:]:
        sym=section.splitlines()[0].strip()
        if '15moe_w4a8_kernel' not in sym:
            continue
        if 'ILi64ELi64ELi2ELi2EEELNS2_5StageE2E' not in sym:
            continue
        if 'W4a8Iq3SHeld' in sym:fmt='IQ3_S'
        elif 'W4a8Q4KFrag' in sym:fmt='Q4_K frag'
        elif 'W4a8Q45KILi4E' in sym:fmt='Q4_K'
        elif 'W4a8Iq4Xs' in sym:fmt='IQ4_XS'
        elif '6Ggml32E4E' in sym or 'Iq4NlPairStore' in sym:fmt='IQ4_NL'
        else:continue
        paired='PairStore' in sym
        mid='5StageE2ELi3E' in sym
        ahead='ELb1EEE' in sym
        if ahead!=('Q4_K' in fmt and (not paired or mid)):
            continue
        arm=('F' if 'Q4_K' in fmt and not mid else 'E') if paired else 'A'
        code='\n'.join(x.split('*/',1)[1].split('/*')[0].strip()
                       for x in section.splitlines()[1:] if re.search(r'/\*[0-9a-f]{4,}\*/',x))
        if not code or (fmt,arm) in out:
            raise RuntimeError('invalid section '+sym)
        out[fmt,arm]=code
    return out

def audit(older,newer,kits):
    paths=older+newer+kits
    with ThreadPoolExecutor(4) as pool:
        data=dict(zip(paths,pool.map(read,paths)))
    merged={}
    for case in kits:
        for key,value in data[case].items():
            if key in merged and merged[key]!=value:
                raise RuntimeError('fixtures disagree for '+str(key))
            merged[key]=value
    for phase,files in [('base',older),('proposed',newer)]:
        actual={k:v for path in files for k,v in data[path].items()}
        expected={k for k in merged if phase=='proposed' or k[1]=='A'}
        if set(actual)!=expected:
            raise ValueError('unexpected kernel inventory '+str(set(actual)^expected))
        for (fmt,arm),code in sorted(actual.items()):
            match=merged[fmt,arm]==code
            yield [phase,fmt,arm,len(code.splitlines()),hashlib.sha256(code.encode()).hexdigest(),match]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','proposed','kits'):
        parser.add_argument('--'+key,nargs='+',required=True)
    opt=parser.parse_args()
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['stage','format','arm','instructions','sha256','match'])
    result=list(audit(opt.base,opt.proposed,opt.kits))
    writer.writerows(result)
    if not result or not all(row[-1] for row in result):raise SystemExit(1)
