"""Compare code words before and after the alignment of three declarations."""
from pathlib import Path
import tempfile,re,hashlib,tarfile,sys,os
import subprocess as sp

def collect(src, prefix, arch):
    obj = 'kernels.obj' if os.name == 'nt' else 'kernels.o'
    n = int(arch.rstrip('a'))
    args = ['nvcc', '-dc', '-std=c++20', '-O3', '-DNDEBUG', '-lineinfo', '-arch=sm_'+arch,
            '-DNINFERNO_BUILD_ARCH='+str(n), '-DNINFERNO_BUILD_ARCH_LABEL="'+arch+'"',
            '-I'+prefix, '-I'+str(root / 'include'), '-I'+str(root / 'src'), '-Igenerated']
    if os.name == 'nt':
        args += ['-Xcompiler=/Zc:preprocessor']
    if n < 100:
        args += ['-DNINFERNO_WITHOUT_NVFP4']
    if arch.endswith('a'):
        args += ['-DNINFERNO_BUILD_ARCH_SPECIFIC']
    sp.check_output([*args, str(root/src), '-o', obj], cwd=work)
    sass = sp.check_output(['cuobjdump', '-sass', obj], cwd=work).decode('utf-8')
    result = {}
    for entry in sass.split('Function : '):
        name = entry.splitlines()[0]
        if 'causal_prompt_kernel' not in name or 'Int8PromptCodec' not in name:
            continue
        data = re.findall(r'/\* (0x[\da-fA-F]{16}) \*/', entry)
        if not data or name in result:
            raise RuntimeError(f'unexpected disassembly for {name}')
        result[name] = ''.join(data)
    if not result:
        raise RuntimeError('no kernels')
    return result

root = Path(sys.argv[1]).resolve()
kit = Path(sys.argv[2]).resolve()
codec = 'src/ops/softmax_attention/dense/causal_cache/int8/prompt_codec.cuh'
production = codec.replace('prompt_codec.cuh', 'prompt_launch.cu')
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    with tarfile.open(kit) as arc:
        before = arc.extractfile(codec).read()
    after = (root/codec).read_bytes().replace(b'\\r\\n',b'\\n')
    assert before.split()==after.split()
    old = work/'old'/codec
    old.parent.mkdir(parents=True,exist_ok=True)
    old.write_bytes(before)
    for arch in sys.argv[3:] or ['86','89','120a']:
        a=collect(production,'old/src',arch)
        b=collect(production,str(root/'src'),arch)
        n=sum(a[key]==b.get(key) for key in a)
        digest=hashlib.sha256(''.join(b[key] for key in sorted(b)).encode()).hexdigest()
        print(arch,n,'of',len(a),'identical','current',len(b),digest,flush=True)
        if a!=b:sys.exit('SASS differs')
