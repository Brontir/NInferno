"""Disassemble the FP8 prompt CTA in the gated and measured version of #2434 on #2437."""
from pathlib import Path
import tempfile,re,hashlib,tarfile,sys,os
import subprocess as sp
base='6a3f5211afb4ed2c7f1b57866138cbff82d4e831'
root=Path(sys.argv[1]).resolve()
assets=Path(__file__).parent.resolve()
codec='src/ops/softmax_attention/dense/causal_cache/fp8/prompt_codec.cuh'
production=codec.replace('prompt_codec.cuh','prompt_launch.cu')

def words(code,arch):
    (work/codec).parent.mkdir(exist_ok=True,parents=True)
    (work/codec).write_bytes(code)
    obj='prompt.obj' if os.name=='nt' else 'prompt.o'
    n=int(arch.rstrip('a'))
    args=['nvcc','-c','-rdc=false','-std=c++20','-O3','-DNDEBUG','-lineinfo','-arch=sm_'+arch,
          '-DNINFERNO_BUILD_ARCH='+str(n),'-DNINFERNO_BUILD_ARCH_LABEL="'+arch+'"',
          '-Isrc','-I'+str(root/'include'),'-I'+str(root/'src'),'-Igenerated']
    if os.name=='nt':args+=['-Xcompiler=/Zc:preprocessor']
    if n<100:args+=['-DNINFERNO_WITHOUT_NVFP4']
    if arch.endswith('a'):args+=['-DNINFERNO_BUILD_ARCH_SPECIFIC']
    sp.check_output(args+[str(root/production),'-o',obj],cwd=work)
    dump=sp.check_output(['cuobjdump','-sass',obj],cwd=work,text=True)
    result={}
    for entry in dump.split('Function : ')[1:]:
        sym=entry.splitlines()[0]
        if 'causal_prompt_kernel' not in sym or 'Fp8PromptCodec' not in sym:continue
        v=re.findall(r'/\* 0x([\da-fA-F]{16}) \*/',entry)
        if not v or sym in result:raise RuntimeError('invalid disassembly')
        result[sym]=''.join(v)
    if len(result)!=8:raise RuntimeError(('CTA count',len(result)))
    return result
with tempfile.TemporaryDirectory() as d:
    work=Path(d)
    old=sp.check_output(['git','show',base+':'+codec],cwd=root)
    (work/codec).parent.mkdir(exist_ok=True,parents=True)
    (work/codec).write_bytes(old)
    sp.run(['git','apply',str(assets/'overlay.patch')],cwd=work,check=True)
    guarded=(work/codec).read_bytes()
    with tarfile.open(assets/'kits/final.tgz') as f:timed=f.extractfile(codec).read()
    for arch in sys.argv[2:] or ['120a','86','89']:
        use=arch=='120a'
        expect=words(timed if use else old,arch)
        actual=words(guarded,arch)
        ok=sum(v==actual.get(k) for k,v in expect.items())
        print(arch,'kit' if use else 'stock',ok,'of',len(expect),'identical',flush=True)
        if ok!=8:raise RuntimeError('different machine words')
