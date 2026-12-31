"""Rebuild the four full-production CUDA objects and two-device target hashes.
Requires a CUDA shell, cl on PATH on Windows, git and this repository's sources.
Run python audit/audit.py <checkout at abe9a94c9> [89|120a] from the evidence folder.
The other target, or alternate compilers, need not have identical SHA-256 digests.
"""
from pathlib import Path
import subprocess as sp
import sys,os,tarfile,shutil,tempfile,hashlib
base=Path(__file__).parent.resolve()
repo=Path(sys.argv[1]).resolve()
arch=sys.argv[2]
assert arch in ('89','120a')
def run(*a,**kw):
    sp.run(list(map(str,a)),check=True,**kw)
with tempfile.TemporaryDirectory()as d:
    work=Path(d)
    with tarfile.open(base.parent/'kits/hold.tgz')as t:
        for i in t:
            assert i.isfile()
            p=(work/i.name).resolve()
            assert work in p.parents
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(t.extractfile(i).read())
    for line in (work/'production.sha256').read_text().splitlines():
        p=repo/line[66:]
        assert hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==line[:64],p
    os.chdir(work)
    with tarfile.open(base/'patches.tgz')as t:
        for i in ('candidate.patch','dependent.patch'):
            Path(i).write_bytes(t.extractfile(i).read())
    for side,patch in [('stock','dependent.patch'),('candidate','candidate.patch')]:
        for f in ('src/ops/moe/moe_iq2_down.cuh','tests/ops/test_moe.cpp'):
            p=Path(side)/f
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes((repo/f).read_bytes().replace(b'\r\n',b'\n'))
        run('git','apply','--whitespace=error',work/patch,cwd=side)
    cpp=['-Xcompiler=/Zc:preprocessor']if os.name=='nt'else []
    build=['nvcc',*cpp,'-std=c++20','-O3','-DNDEBUG','-arch=sm_'+arch,'-DNINFERNO_BUILD_ARCH='+arch.rstrip('a'),'-DNINFERNO_BUILD_ARCH_LABEL="'+arch+'"','-Xptxas=-v','-Iinclude']
    if arch=='89':build+=['-DNINFERNO_WITHOUT_NVFP4','-rdc=true']
    else:build+=['-DNINFERNO_BUILD_ARCH_SPECIFIC','-rdc=false','-lineinfo']
    def obj(side,src,out):
        run(*build,'-I'+side+'/src','-Isrc','-Igenerated','-c',src,'-o',out)
    obj('candidate',base/'guards.cu','guard.obj')
    obj('.','main.cu','measured.obj')
    for layout,suffix in [('f','_frag'),('p','')]:
        src='src/ops/moe/moe_gemm_ggml_iq2s'+suffix+'.cu'
        shutil.copyfile(repo/src,src)
        for side in ['stock','candidate']:obj(side,src,side+'.obj')
        out=base/('recheck'+arch+layout+'.csv')
        with out.open('wb')as f:
            run(sys.executable,base/'sass_audit.py','stock.obj','candidate.obj','measured.obj',stdout=f)
