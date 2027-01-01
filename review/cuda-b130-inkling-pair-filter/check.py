#!/usr/bin/env python3
"""Check executed kernel bodies and selected production conditions against the checkout."""
from pathlib import Path
import tarfile,subprocess,re,sys
checkout=Path(sys.argv[1])
root=Path(__file__).parent
before='ed4406f4e65e5543b89f468d46144db6d899b633'
def source(p):
    return subprocess.check_output(['git','-C',str(checkout),'show',before+':'+p]).decode().replace('\r\n','\n')
def work(p):return (checkout/p).read_text(encoding='utf-8')
def norm(s):return re.sub(r'\s+','',re.sub(r'//[^\n]*','',s))
def part(s,a,b):return s[s.index(a):s.index(b,s.index(a)+len(a))]
p='src/ops/inkling2/inkling2.cu'
s=source(p)
m=source('src/ops/moe/moe_route.cu')
k=work(p)
with tarfile.open(root/'kits'/'fc2.tgz')as a:
    bench=norm(a.extractfile('unit.cuh').read().decode())
    assert norm(part(s,'struct ConvRing {','struct ConvPlane {'))in bench
    assert norm(part(m,'__global__ void combine_pairs_kernel','\n}')+'\n}')in bench
    assert norm(part(k,'struct ExpertFilter {','struct ConvPlane {'))in bench
    assert 'a.tokens>=detail::moe::kMoeBandEdgeTokens'in norm(k)
    assert 'a.top_k!=8||a.add_residual||a.shared||a.shared_gate||a.hidden%64'in norm(k)
    assert 'consumer&&!w.offloaded&&!staged.cpu_merge&&consumer->launch('in norm(work('src/ops/moe/moe.cpp'))
    assert 'ops::inkling2_moe_conv('in work('src/models/inkling2/pass.cu')
    assert '"inkling2_text",WeightClass::Other,48,785,{617,617,700}'in norm(work('src/product/choice/choice_constants.h'))
print('PASS stock pair reduction and convolution, production consumer body and guards, planner correction')
