"""Optionally compare sm_89 and sm_120a instruction words on the local CUDA toolchain."""
from pathlib import Path
import tempfile,tarfile,sys,re,subprocess
from collections import defaultdict

def run(root,sm):
    arch=int(sm.rstrip('a'))
    assert arch>=89
    flags=['nvcc','-std=c++20','-O3','-DNDEBUG','-lineinfo','-rdc=false',f'-arch=sm_{sm}',
           f'-DNINFERNO_BUILD_ARCH={arch}',f'-DNINFERNO_BUILD_ARCH_LABEL="{sm}"','-Iinclude','-Isrc','-Igenerated']
    if arch<100:flags+=['-DNINFERNO_WITHOUT_NVFP4']
    if sm.endswith('a'):flags+=['-DNINFERNO_BUILD_ARCH_SPECIFIC']
    if sys.platform=='win32':flags+=['-Xcompiler=/Zc:preprocessor']
    source='''#include "pilot.cuh"
#include "ops/softmax_attention/dense/causal_cache/prompt/launch.cuh"
namespace ninferno::ops::detail {
template<class Codec,class G>
void emit(const CausalAttentionOperands& ops,typename Codec::Cache c,CausalPromptMetadata m,int n,WorkspaceArena& a,cudaStream_t stream){
    launch_causal_prompt<Codec,G>(ops,c,m,n,a,stream);
}
void probe(const CausalAttentionOperands& ops,CausalPromptMetadata m,int n,WorkspaceArena& a,cudaStream_t stream){
'''
    for h,k in ((8,2),(16,2),(16,4),(24,4)):
        for kind in ('Fp8','K8v4'):
            for arm in ('A_',''):
                source+=f'emit<{arm}{kind}PromptCodec,CausalGeometry<256,{h},{k}>>(ops,{{}},m,n,a,stream);\n'
    (root/'probe.cu').write_bytes((source+'}\n}\n').encode())
    p=subprocess.run(flags+['--cubin','-o','probe.cubin','probe.cu'],cwd=root,capture_output=True,text=True)
    if p.returncode:
        print(p.stdout,p.stderr);raise RuntimeError('nvcc')
    txt=subprocess.check_output(['cuobjdump','-sass','probe.cubin'],cwd=root,encoding='utf8')
    results=defaultdict(dict)
    for block in txt.split('Function : ')[1:]:
        sym=block.splitlines()[0]
        if 'causal_prompt_kernel' not in sym:continue
        n=re.search(r'(A_)?(Fp8|K8v4)PromptCodecELi(\d+)ELi(\d+)ELb([01])EE.*CausalGeometryILi256ELi(\d+)ELi(\d+)E',sym)
        if not n:raise ValueError(sym)
        arm,*key=n.groups()
        encoded=tuple(re.findall(r'/\* 0x([a-fA-F0-9]{16}) \*/',block))
        if not encoded or len(encoded)%2:raise ValueError((sym,len(encoded)))
        results[tuple(key)][arm or 'C']=encoded
    if len(results)!=16:raise ValueError((len(results),list(results)))
    for key,v in results.items():
        if v['A_']!=v['C']:raise ValueError((sm,key,'different',len(v['A_']),len(v['C'])))
    print(f'sm_{sm}: {len(results)} kernels with identical instruction words')
if __name__=='__main__':
    kit=Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(kit,'r:gz') as f:
            for ent in f:
                p=Path(d)/ent.name
                if not ent.isfile() or Path(d).resolve() not in p.resolve().parents:raise ValueError(ent.name)
                p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(f.extractfile(ent).read())
        for sm in sys.argv[2:] or ['89','120a']:run(Path(d),sm)
