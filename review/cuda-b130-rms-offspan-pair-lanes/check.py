#!/usr/bin/env python3
"""Check both device entries and the dispatch guard against the current tree."""
from pathlib import Path
import tarfile,subprocess,re,sys
checkout=Path(sys.argv[1])
root=Path(__file__).parent
before='a441c49ca436cce2f08ec9bf0f207c0695065222'
def source(p):
    return subprocess.check_output(['git','-C',str(checkout),'show',before+':'+p]).decode().replace('\r\n','\n')
def norm(s):return re.sub(r'\s+','',re.sub(r'//[^\n]*','',s))
def part(s,a,b):return s[s.index(a):s.index(b,s.index(a)+len(a))]
p='src/ops/kernel/rmsnorm.cuh'
k=(checkout/p).read_text(encoding='utf-8')
l=(checkout/'src/ops/launcher/rmsnorm.cu').read_text(encoding='utf-8')
with tarfile.open(root/'kits'/'rgb.tgz')as a:
    bench=a.extractfile('main.cu').read().decode()
    device=a.extractfile(p).read().decode()
    assert norm(k)==norm(device)
    assert norm(part(source(p),'void rmsnorm_cta_bf16x2_kernel','\n}')) in norm(device)
    guard=part(l,'const auto addresses =','const auto kernel =')
    assert norm(guard)in norm(bench)
    assert 'd>2048&&d%4==0&&rows<=16&&addresses%alignof(uint2)==0'in norm(guard)
    assert 'd<=2560?rmsnorm_ragged_short_kernel<5>:rmsnorm_ragged_short_kernel<6>'in norm(l)
    assert 'if(d<=3072){ifconstexpr(Epilogue==RmsEpilogue::Plain)'in norm(l)
    assert 'rmsnorm_cta_bf16x2_kernel<ep,256,6,true,0,true>'in norm(bench)
print('PASS stock and two short specializations, pass-count selection and alignment predicate')
