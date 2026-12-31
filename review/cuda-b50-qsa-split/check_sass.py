"""Compare code words in unaffected kernels from their original translation units."""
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
        if 'qsa_row_kernel' not in name:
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
codec = 'src/ops/qwen4_qsa/row_attention.cuh'
production = codec[:-1]
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    with tarfile.open(kit) as arc:
        before = arc.extractfile(codec).read()
    after = (root/codec).read_bytes().replace(b'\\r\\n',b'\\n')
    if before==after:sys.exit('candidate missing')
    old = work/'old'/codec
    old.parent.mkdir(parents=True,exist_ok=True)
    old.write_bytes(before)
    for arch in sys.argv[3:] or ['86','89','120a']:
        a=collect(production,'old/src',arch)
        b=collect(production,str(root/'src'),arch)
        targets=[k for k in a if 'ELb0ELi4ELi0E' in k]
        assert len(targets)==2 and len(a)==len(b)==8
        print(arch,'targets changed',sum(a[k]!=b[k] for k in targets),flush=True)
        for k in sorted(a):
            if k in targets:continue
            digest=hashlib.sha256(b[k].encode()).hexdigest()
            print(arch,k.split('row_kernel')[1].split('EEEv')[0],len(a[k])//36,len(b[k])//36,'identical' if a[k]==b[k] else 'different',digest,flush=True)
