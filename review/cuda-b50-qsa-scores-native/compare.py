"""Build the real index.cu alone. Match each emitted score kernel by tile and split flag."""
import hashlib
from pathlib import Path
import tempfile
import re
import subprocess
import sys
import tarfile
import os

def require(test,why):
    if not test:raise RuntimeError(why)
src='src/ops/qwen4_qsa/index.cu'
base='3489c3c434a427e42ebf7612daf90ad2152ae862'
checkout=Path(sys.argv[1]).resolve()
kit=Path(sys.argv[2]).resolve()
before=subprocess.check_output(['git','-C',str(checkout),'show',base+':'+src]).decode('utf-8')
after=(checkout/src).read_text('utf-8')

def get(arch, text):
    srcpath=work/src
    srcpath.write_bytes(text.encode('utf-8'))
    obj='score.obj' if os.name=='nt' else 'score.o'
    n=int(arch.rstrip('a'))
    args=['nvcc','-c','-rdc=false','-std=c++20','-O3','-DNDEBUG','-lineinfo','-arch=sm_'+arch,
          '-DNINFERNO_BUILD_ARCH='+str(n),'-DNINFERNO_BUILD_ARCH_LABEL="'+arch+'"',
          '-Iinclude','-Isrc','-Igenerated']
    if os.name=='nt':args+=['-Xcompiler=/Zc:preprocessor']
    if n<100:args+=['-DNINFERNO_WITHOUT_NVFP4']
    if arch.endswith('a'):args+=['-DNINFERNO_BUILD_ARCH_SPECIFIC']
    log=subprocess.check_output([*args,src,'-o',obj],cwd=work)
    sass=subprocess.check_output(['cuobjdump','-sass',obj],text=True,cwd=work)
    result={}
    for s in sass.split('Function : '):
        name=s.splitlines()[0]
        m=re.search(r'qsa_score_kernelILi(\d+)E(?:Lb(\d)E)?',name)
        if not m:continue
        tile=int(m.group(1)),int(m.group(2) or 0)
        data=re.findall(r'/\* (0x[\da-fA-F]{16}) \*/',s)
        require(data and tile not in result, 'ambiguous score function')
        result[tile]=data
    return result

with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    with tarfile.open(kit) as arc:
        for member in arc:
            f=(work/member.name).resolve()
            require(member.isfile() and work in f.parents,'unexpected archive entry')
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(arc.extractfile(member).read())
    timed=(work/src).read_text('utf-8')
    match=after
    p=re.compile(r'^#    if NINFERNO_BUILD_ARCH == 120\n(.*?)^#    else\n(.*?)^#    endif\n',re.M|re.S)
    require(len(p.findall(match))==3 and p.sub(lambda m:m.group(1),match)==timed,
            'the gated sm_120 branch differs from the measured source')
    lo=before.index('template <int R>\n__global__ void __launch_bounds__(kScorePools')
    hi=before.index('#else\n// Grid (ceil(blocks / P)',lo)
    expected=before[lo:hi].replace('qsa_score_kernel','stock_score_kernel').replace('launch_score','stock_launch')
    require((work/'stock.cuh').read_text('utf-8')==expected,'unexpected stock kernel')
    for arch in sys.argv[3:] or ['86','89','120a']:
        fast=int(arch.rstrip('a'))==120
        expect={(2,0),(8,0),(16,0)}|({(2,1),(4,1)} if fast else set())
        old=get(arch,timed if fast else before)
        new=get(arch,after)
        require(set(old)==set(new)==expect,f'{arch} unexpected tile sets {set(old)} {set(new)}')
        for tile in sorted(new):
            eq=old[tile]==new[tile]
            print(arch,'kit' if fast else 'stock',tile,len(new[tile]),hashlib.sha256(''.join(new[tile]).encode()).hexdigest(),eq,flush=True)
            require(eq,f'{arch} different machine words at {tile}')
