"""Verify non-RDC CTA words against both controls on one or more architectures."""
from pathlib import Path
import tempfile,hashlib,tarfile,sys,re,subprocess as sp,os
def run(root,arch):
    n=int(arch.rstrip('a'))
    args=['nvcc','--cubin','-std=c++20','-O3','-DNDEBUG','-rdc=false','-lineinfo','-arch=sm_'+arch,
          '-DNINFERNO_BUILD_ARCH='+str(n),'-DNINFERNO_BUILD_ARCH_LABEL="'+arch+'"',
          '-Isrc','-Iinclude','-Igenerated']
    if os.name=='nt':args+=['-Xcompiler=/Zc:preprocessor']
    if n<100:args+=['-DNINFERNO_WITHOUT_NVFP4']
    if arch.endswith('a'):args+=['-DNINFERNO_BUILD_ARCH_SPECIFIC']
    p=sp.run(args+['main.cu','-o','code.cubin'],cwd=root,capture_output=True,text=True)
    if p.returncode:print(p.stdout,p.stderr);raise RuntimeError('nvcc')
    dump=sp.check_output(['cuobjdump','-sass','code.cubin'],cwd=root,text=True)
    groups={}
    for entry in dump.split('Function : ')[1:]:
        sym=entry.splitlines()[0]
        if 'causal_prompt_kernel' not in sym:continue
        m=re.search(r'(StockCodec|AllMaximumCodec|Int8PromptTileILb1EE)ELi[48]ELi[12]ELb([01])EEENS1_14CausalGeometryILi256ELi(\d+)ELi(\d+)E',sym)
        if not m:raise RuntimeError(sym)
        kind,par,h,q=m.groups()
        words=re.findall(r'/\* 0x([\da-fA-F]{16}) \*/',entry)
        if not words:raise RuntimeError('empty words')
        r=groups.setdefault((int(h),int(q),int(par)),{})
        if kind in r:raise RuntimeError('duplicate')
        r[kind]=''.join(words)
    if len(groups)!=8:raise RuntimeError('CTA count')
    ok=0
    for (h,q,par),r in sorted(groups.items()):
        want='AllMaximumCodec' if par or n>=120 else 'StockCodec'
        lhs,rhs=r['Int8PromptTileILb1EE'],r[want]
        if lhs==rhs:ok+=1
        print(f'sm_{arch} {h}/{q} {"parallel" if par else "sweep"} vs {want} equal={lhs==rhs} words={len(lhs)//16}/{len(rhs)//16}',flush=True)
    print(f'sm_{arch} {ok}/8 CTA instruction words identical',flush=True)
with tempfile.TemporaryDirectory() as td:
    root=Path(td)
    with tarfile.open(sys.argv[1]) as f:
        for x in f:
            p=root/x.name
            if not x.isfile() or root.resolve() not in p.resolve().parents:raise ValueError(x.name)
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(f.extractfile(x).read())
    for arch in sys.argv[2:] or ['89','86','120a']:run(root,arch)
