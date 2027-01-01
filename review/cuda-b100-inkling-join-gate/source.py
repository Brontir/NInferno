#!/usr/bin/env python3
"""Check that the measured join kernels and launch dispatch are present in this checkout."""
from pathlib import Path
import subprocess,sys,tarfile
root=Path(__file__).parent
repo=Path(sys.argv[1])
src=Path(sys.argv[2]) if len(sys.argv)>2 else repo
def baseline(path):
    return subprocess.check_output(['git','-C',str(repo),'show','1bf0bcb3b77d16a51881295dd3e3df34e5a9bb14:'+path]).decode().replace('\r\n','\n')
def seg(s,a,b):
    x=s.index(a)
    return s[x:s.index(b,x)]
unit='src/ops/inkling2/inkling2.cu'
start='template <int S>\n__global__ void attention_join_wide_kernel'
with tarfile.open(root/'kits/join2.tgz')as t:
    for name in ('ops/common/math.h','ops/common/math.cuh','ops/common/memory.cuh','ops/common/bf16_vector.cuh','ops/kernel/sigmoid_gate_mul.cuh'):
        assert t.extractfile('src/'+name).read().decode().replace('\r\n','\n')==baseline('src/'+name)
    released=t.extractfile('unit.cuh').read().decode()
    for where,body in [('stock',baseline(unit)),('fused',(src/unit).read_text())]:
        assert seg(body,'constexpr int kAttnWarps',start)in released
        kernels=seg(body,start,'} // namespace\n\nstd::size_t inkling2_depth_mix_scratch_bytes')
        assert ('namespace '+where+' {\n'+kernels)in released,where
    p=baseline('src/core/pdl.cuh')
    assert seg(p,'__device__ __forceinline__ void trigger_dependents()', '// Call on every consumer')in t.extractfile('src/core/pdl.cuh').read().decode()
    assert 'observe ? Tensor{} : gate.view({D, Hq, T, B})'in (src/'src/models/inkling2/pass.cu').read_text()
print('PASS attention producer, split join and launch dispatch, aligned sigmoid gate, observer guard')
