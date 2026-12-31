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
        if 'mxfp8_kv_tiled_mma_kernel' not in name:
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
base = 'c4a603922a16155feefc2b86e6fdd686607c2663'
folder = 'src/ops/softmax_attention/'
dense = folder + 'dense/causal_cache/'
changed = [folder + 'common/mxfp8_tiled_mma.cuh', folder + 'common/mxfp8_tiled_launch.cuh',
           dense + 'k8v4/tile_io.cuh', dense + 'k8v4/instances.h', dense + 'k8v4/tiled_launch.cu']
original='c26657fbe9c4d9c6d21aad657053657aea18cd4d'
before_digest={'src/ops/softmax_attention/common/mxfp8_tiled_mma.cuh': 'e6f27f6a737744a96b3c1178083975b4ab864b4114d071f82ce3cf52e831caeb', 'src/ops/softmax_attention/dense/causal_cache/k8v4/tiled_launch.cu': '7eca590e7e547eebbedfed2069e5a8c538f0989e6d00323e9bf71971e164586d'}
after_digest={'src/ops/softmax_attention/common/mxfp8_tiled_mma.cuh': '99118cc6b34f88e915e9f88bc752cf7c66f1331e4329a297073d65632b402cc4', 'src/ops/softmax_attention/dense/causal_cache/k8v4/tiled_launch.cu': 'cecd21fad53db061994e88b52192d0e7f0b4c2a4a5a6c5d2fa815f3661e236fa'}
for name in after_digest:
    actual=(root/name).read_bytes()
    if hashlib.sha256(b' '.join(actual.split())).hexdigest()!=after_digest[name]:
        raise RuntimeError(f'unexpected post-fix source {name}')
ok = True
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    with tarfile.open(kit) as arc:
        f = 'generated/core/arch_registry_rows.inc'
        (work / f).parent.mkdir(parents=True, exist_ok=True)
        (work / f).write_bytes(arc.extractfile(f).read())
    for fname in changed:
        dst = work / 'old' / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(sp.check_output(['git', 'show', base+':'+fname], cwd=root))
    for name in after_digest:
        contents=sp.check_output(['git','show',original+':'+name],cwd=root).replace(b'\r\n',b'\n')
        if hashlib.sha256(contents).hexdigest()!=before_digest[name]:
            raise RuntimeError(f'unexpected measured source {name}')
        dst=work/'timed'/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(contents)
    with tarfile.open(kit) as arc:
        f=folder+'common/mxfp8_tiled_mma.cuh'
        if arc.extractfile(f).read().split()!=(work/'timed'/f).read_bytes().split():
            raise RuntimeError('measured source differs from replay kit')
    for arch in sys.argv[3:] or ['86','89','120a','75']:
        files = [('fp8', dense+'fp8/tiled_launch.cu', 12), ('qsa', 'src/ops/qwen4_qsa/masked_attention.cu', 3),
                 ('k8v4', dense+'k8v4/tiled_launch.cu',24)]
        if arch=='75':
            files = [('turing',dense+'k8v4/tiled_launch.cu',12)]
        for label, src, count in files:
            if label=='k8v4':
                old = collect(str(work/'timed'/src),'timed/src',arch)
            else:
                old = collect(str(work/'old'/src) if src in changed else src,'old/src',arch)
            new = collect(src, str(root/'src'),arch)
            n = sum(new.get(key) == value for key, value in old.items())
            digest=hashlib.sha256(''.join(new[key] for key in sorted(new)).encode()).hexdigest()
            print(arch,label,n,'of',len(old),'identical','current',len(new),digest,flush=True)
            ok &= len(old)==len(new)==count==n
if not ok:
    sys.exit('some code words differ')
