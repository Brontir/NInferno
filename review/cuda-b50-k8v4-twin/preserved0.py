"""Optionally compare existing 24/4 instruction words on the local CUDA toolchain."""
from pathlib import Path
import tempfile,tarfile,sys,re,subprocess
from collections import defaultdict

def run(root,sm):
    arch=int(sm.rstrip('a'))
    assert arch>=80
    flags=['nvcc','-std=c++20','-O3','-DNDEBUG','-lineinfo','-rdc=false',f'-arch=sm_{sm}',
           f'-DNINFERNO_BUILD_ARCH={arch}',f'-DNINFERNO_BUILD_ARCH_LABEL="{sm}"','-Iinclude','-Isrc','-Igenerated']
    if arch<100:flags+=['-DNINFERNO_WITHOUT_NVFP4']
    if sm.endswith('a'):flags+=['-DNINFERNO_BUILD_ARCH_SPECIFIC']
    if sys.platform=='win32':flags+=['-Xcompiler=/Zc:preprocessor']
    source='''#include "ops/softmax_attention/dense/causal_cache/k8v4/prompt_codec.cuh"
#include "ops/softmax_attention/dense/causal_cache/prompt/launch.cuh"
namespace ninferno::ops::detail {
template<class Codec,class G>
void emit(const CausalAttentionOperands& ops,typename Codec::Cache c,CausalPromptMetadata m,int n,WorkspaceArena& a,cudaStream_t stream){
    launch_causal_prompt<Codec,G>(ops,c,m,n,a,stream);
}
void probe(const CausalAttentionOperands& ops,CausalPromptMetadata m,int n,WorkspaceArena& a,cudaStream_t stream){
'''
    for kind in ('Fp8','K8v4','Bf16'):
        source+=f'emit<{kind}PromptCodec,CausalGeometry<256,24,4>>(ops,{{}},m,n,a,stream);\n'
    (root/'probe.cu').write_bytes((source+'}\n}\n').encode())
    p=subprocess.run(flags+['--cubin','-o','probe.cubin','probe.cu'],cwd=root,capture_output=True,text=True)
    if p.returncode:
        print(p.stdout,p.stderr);raise RuntimeError('nvcc')
    txt=subprocess.check_output(['cuobjdump','-sass','probe.cubin'],cwd=root,encoding='utf8')
    result={}
    for block in txt.split('Function : ')[1:]:
        sym=block.splitlines()[0]
        if 'causal_prompt_kernel' not in sym:continue
        encoded=tuple(re.findall(r'/\* 0x([a-fA-F0-9]{16}) \*/',block))
        if not encoded or len(encoded)%2:raise ValueError((sym,len(encoded)))
        result[sym]=encoded
    return result
if __name__=='__main__':
    kit=Path(sys.argv[1])
    repo=Path(sys.argv[2]).resolve()
    ids='6a3f5211afb4ed2c7f1b57866138cbff82d4e831'
    names=['src/ops/softmax_attention/dense/causal_cache/'+s for s in ('k8v4/prompt_codec.cuh','prompt/kernel.cuh','prompt/launch.cuh')]
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(kit,'r:gz') as f:
            for ent in f:
                p=Path(d)/ent.name
                if not ent.isfile() or Path(d).resolve() not in p.resolve().parents:raise ValueError(ent.name)
                p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(f.extractfile(ent).read())
        base={n:subprocess.check_output(['git','show',ids+':'+n],cwd=repo) for n in names}
        now={n:(Path(d)/n).read_bytes() for n in names}
        for sm in sys.argv[3:] or ['89','120a','86']:
            for n in names:(Path(d)/n).write_bytes(base[n])
            a=run(Path(d),sm)
            for n in names:(Path(d)/n).write_bytes(now[n])
            b=run(Path(d),sm)
            assert len(a)==7 and len(b)==8 and set(a)<set(b),(len(a),len(b))
            matches=sum(a[k]==b[k] for k in a)
            print(f'sm_{sm} 24/4: {matches}/{len(a)} old kernels with identical instruction words, one new kernel')
            for k in a:
                if a[k]!=b[k]:print(k,len(a[k]),len(b[k]))
