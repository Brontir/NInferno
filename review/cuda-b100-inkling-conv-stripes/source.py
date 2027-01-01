#!/usr/bin/env python3
"""Compare the release kit's two launches and single launch against exact repository sources."""
from pathlib import Path
import subprocess,sys,tarfile
root=Path(__file__).parent
repo=Path(sys.argv[1])
src=Path(sys.argv[2]) if len(sys.argv)>2 else repo
def baseline(path):
    return subprocess.check_output(['git','-C',str(repo),'show','db7fdd6079722cc7a0edc26c441dff154e45e5f5:'+path]).decode().replace('\r\n','\n')
def seg(s,a,b):
    x=s.index(a)
    return s[x:s.index(b,x)]
def extra(s):
    return seg(s,'struct PrepareParams {','// attention: a block')+seg(s,'int device_sms() {','// The invariant profile takes the most')
def kit(s,new=False):
    return (seg(s,'__device__ __forceinline__ float warp_sum(','__device__ __forceinline__ float warp_max(')+
            seg(s,'__device__ __forceinline__ float bf(','// depth mix')+
            seg(s,'constexpr int kConvThreads = 256;','// controller, norm pair')+extra(s)+'} // namespace\n'+
            seg(s,'namespace {\nvoid check_conv','void inkling2_control(')+
            seg(s,'namespace {\nPrepareParams prepare_args' if new else 'void inkling2_attention_prepare(','std::size_t inkling2_attention_scratch_bytes('))
unit='src/ops/inkling2/inkling2.cu'
header='include/ninferno/ops/inkling2.h'
with tarfile.open(root/'kits/recheck.tgz')as t:
    for name in ('tensor.h','dtype.h','tensor.cpp','dtype.cpp'):
        assert t.extractfile('core/'+name).read().decode().replace('\r\n','\n')==baseline('src/core/'+name)
    released=t.extractfile('conv.cuh').read().decode()
    for path in (baseline(header),(src/header).read_text()):
        assert seg(path,'struct Inkling2ConvState {','void inkling2_conv(') in released
        assert seg(path,'struct Inkling2PrepareParams {','void inkling2_attention_prepare(') in released
    for where,body in [('before',kit(baseline(unit))),('after',kit((src/unit).read_text(),True))]:
        assert ('namespace '+where+' {\nnamespace {\n'+body+'} // namespace '+where+'\n')in released,where
    assert 'ops::try_inkling2_conv_prepare' in (src/'src/models/inkling2/pass.cu').read_text()
print('PASS source extraction and production host call')
