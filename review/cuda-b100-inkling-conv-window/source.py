#!/usr/bin/env python3
"""Verify the extracted kernels and production routing in the proof kit."""
from pathlib import Path
import subprocess,sys,tarfile
root=Path(__file__).parent
repo=Path(sys.argv[1])
unit='src/ops/inkling2/inkling2.cu'
header='include/ninferno/ops/inkling2.h'
def master(path):
    return subprocess.check_output(['git','-C',str(repo),'show','67c01e1615794364271e4882c80ebf664e36d1f8:'+path]).decode().replace('\r\n','\n')
def from_kit(t,path):return t.extractfile(path).read().decode().replace('\r\n','\n')
def sub(s,a,b):
    i=s.index(a)
    return s[i:s.index(b,i)]
def device(s):
    return sub(s,'constexpr int kConvThreads = 256;','// controller, norm pair')
def complete(s):
    return (sub(s,'__device__ __forceinline__ float bf(','// depth mix')+
            device(s)+sub(s,'int device_sms() {','// The invariant profile takes the most')+
            '} // namespace\n'+sub(s,'namespace {\nvoid check_conv','void inkling2_control('))
base=master(unit)
candidate=(Path(sys.argv[2]) if len(sys.argv)>2 else repo/unit).read_text()
h=master(header)
state=sub(h,'struct Inkling2ConvState {','void inkling2_conv(')
short=(sub(base,'constexpr int kConvThreads = 256;','// A block owns 32 channels of one sequence')+
       sub(base,'template <int Step, bool Dynamic>\n__global__ void conv_pair_kernel','// controller, norm pair'))
for k in ('conv','trial'):
    with tarfile.open(root/'kits'/(k+'.tgz'))as t:
        assert short in from_kit(t,'conv.cuh')
with tarfile.open(root/'kits/secure.tgz')as t:
    for name in ('tensor.h','dtype.h','tensor.cpp','dtype.cpp'):
        assert from_kit(t,'core/'+name)==master('src/core/'+name)
    src=from_kit(t,'conv.cuh')
    assert state in src
    assert complete(base)==sub(src,'namespace before {\nnamespace {\n','} // namespace before\n').split('namespace before {\nnamespace {\n',1)[1]
    measured=sub(src,'namespace after {\nnamespace {\n','} // namespace after\n').split('namespace after {\nnamespace {\n',1)[1]
    control=sub(src,'namespace control {\nusing namespace after;\n','} // namespace control\n').split('namespace control {\nusing namespace after;\n',1)[1]
    assert control==measured[measured.index('void inkling2_conv('):].replace('conv_threads(dynamic, tokens)','kConvThreads')
    # clang-format aligned a single host assignment after timing.
    assert complete(candidate).replace('const int threads  = conv_threads(dynamic, tokens);','const int threads = conv_threads(dynamic, tokens);')==measured
print('PASS stock screen kernels, core Tensor files, ConvState, device, launch and 256-thread control')
