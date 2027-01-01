#!/usr/bin/env python3
"""Compare the release kit's two launches and single launch against exact repository sources."""
from pathlib import Path
import subprocess,sys,tarfile
root=Path(__file__).parent
repo=Path(sys.argv[1])
src=Path(sys.argv[2]) if len(sys.argv)>2 else repo
def baseline(path):
    return subprocess.check_output(['git','-C',str(repo),'show','13a59c9cea915de1329013d993ae3e7b5a88a052:'+path]).decode().replace('\r\n','\n')
def seg(s,a,b):
    x=s.index(a)
    return s[x:s.index(b,x)]
def extra(s,new):
    return seg(s,'struct PrepareCache {' if new else 'struct PrepareParams {','// attention: a block')+seg(s,'int device_sms() {','// The invariant profile takes the most')
def kit(s,new=False):
    return (seg(s,'__device__ __forceinline__ float warp_sum(','__device__ __forceinline__ float warp_max(')+
            seg(s,'__device__ __forceinline__ float bf(','// depth mix')+
            seg(s,'constexpr int kConvThreads = 256;','// controller, norm pair')+extra(s,new)+'} // namespace\n'+
            seg(s,'namespace {\nvoid check_conv','void inkling2_control(')+
            seg(s,'namespace {\nStripeParams prepare_args' if new else 'namespace {\nPrepareParams prepare_args','std::size_t inkling2_attention_scratch_bytes('))
unit='src/ops/inkling2/inkling2.cu'
header='include/ninferno/ops/inkling2.h'

with tarfile.open(root/'kits/append5.tgz')as t:
    for name in ('tensor.h','dtype.h','tensor.cpp','dtype.cpp'):
        assert t.extractfile('core/'+name).read().decode().replace('\r\n','\n')==baseline('src/core/'+name)
    released=t.extractfile('conv.cuh').read().decode()
    assert seg((src/header).read_text(),'struct Inkling2PrepareParams {','void inkling2_attention_prepare(') in released
    for where,body in [('base',kit(baseline(unit))),('finalop',kit((src/unit).read_text(),True))]:
        assert ('namespace '+where+' {\nnamespace {\n'+body+'} // namespace '+where+'\n')in released,where
    kv='src/ops/softmax_attention/gemma4/'
    assert seg(baseline(kv+'kernel.cuh'),'// BF16 short calls with one column per block.','// FP8 planes: one warp per row')in released
    kernel=baseline(kv+'kernel.cuh')
    i=kernel.index('void gemma4_kv_append_kernel(')
    assert kernel[kernel.rindex('template <int D>',0,i):kernel.index('// BF16 short calls with one column per block.',i)] in released
    assert seg(baseline(kv+'kv_address.h'),'inline constexpr int kGemma4PageTokensLog2','// The shape facts')in released
    assert seg(baseline(kv+'gemma4_attention.cpp'),'Gemma4KvBinding gemma4_kv_binding(const Gemma4KvLayer& cache','} // namespace detail')in released
    pass_text=(src/'src/models/inkling2/pass.cu').read_text()
    assert 'append ? &kv : nullptr' in pass_text and 'if (!append)' in pass_text
print('PASS exact kernel sections, preparatory launches, BF16 append, address helpers and pass')
