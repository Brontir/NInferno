#!/usr/bin/env python3
"""Check launcher sources and instruction audit."""
from pathlib import Path
import subprocess,sys,csv,tarfile
root=Path(__file__).parent
repo=Path(sys.argv[1])
src=Path(sys.argv[2]) if len(sys.argv)>2 else repo
base='897e956dfb39aa746932b33f602dbe876ecdab43'
old=lambda p:subprocess.check_output(['git','-C',str(repo),'show',base+':'+p]).decode().replace('\r\n','\n')
def seg(s,a,b):
    x=s.index(a);return s[x:s.index(b,x)]
def kernel(s):
    return (seg(s,'__device__ __forceinline__ float warp_sum(','__device__ float block_sum(')
           +seg(s,'__device__ __forceinline__ float bf(','// short convolution')
           +seg(s,'int device_sms() {','// The invariant profile takes the most')+'} // namespace\n'
           +seg(s,'std::size_t inkling2_depth_mix_scratch_bytes','namespace {\nvoid check_conv'))
op='src/ops/inkling2/inkling2.cu'
header='include/ninferno/ops/inkling2.h'
with tarfile.open(root/'kits/dfinal.tgz')as a:
    code=a.extractfile('unit.cuh').read().decode()
    for name in ('arena.h','dtype.h','tensor.h','dtype.cpp','tensor.cpp'):
        assert a.extractfile('core/'+name).read().decode().replace('\r\n','\n')==old('src/core/'+name)
    arena=old('src/core/arena.cu')
    for s,e in [('namespace ninferno {','void free_pinned('),('DeviceArena::Scope::Scope(DeviceArena&','DeviceArena::DeviceArena(std::size_t'),('DeviceArena::DeviceArena(DeviceSpan','DeviceArena::DeviceArena(DeviceArena&&'),('DeviceSpan DeviceArena::alloc_bytes','namespace {\n\n// What this process pins')]:
        assert seg(arena,s,e) in code
    assert seg((src/header).read_text(),'struct Inkling2MixRequest {','/// A short pair')in code
    for where,x in [('dbase',old(op)),('dpatch',(src/op).read_text())]:
        assert 'namespace '+where+' {\nnamespace {\n'+kernel(x) in code,where
    forward=(src/'src/models/inkling2/pass.cu').read_text()
    assert 'ops::try_inkling2_depth_pair(loop, attn, H, n, work, s)'in forward
print('PASS kernels, launchers, borrowed arena and model call')
rows=list(csv.DictReader((root/'ready_sass.csv').open()))
for arch in ('86','89','120a'):
    def data(k):
        return {r['function']:(r['sha256_sass'],int(r['slots']))for r in rows if r['arch']==arch and r['version']==k}
    a,b=data('old'),data('new')
    assert len(a)==62 and len(b)==65 and all(b[k]==a[k]for k in a)
    extra=b.keys()-a.keys()
    assert all(k.startswith('depth_pair_')for k in extra)
    print(arch,'PASS all 62 existing functions identical, added bytes',sum(b[k][1]*16 for k in extra))
