#!/usr/bin/env python3
"""Verify production selection and compare expressions with the F layout before formatting."""
from pathlib import Path
import tarfile,subprocess,re,sys
checkout=Path(sys.argv[1])
root=Path(__file__).parent
base='a441c49ca436cce2f08ec9bf0f207c0695065222'
def source(p):
    return subprocess.check_output(['git','-C',str(checkout),'show',base+':'+p]).decode().replace('\r\n','\n')
def norm(s):return re.sub(r'\s+','',re.sub(r'//[^\n]*','',s))
def part(s,a,b):return s[s.index(a):s.index(b,s.index(a)+len(a))]
def body(s,a):
    return part(s,s[s.index(a):s.index('{',s.index(a))+1],'\n}').split('{',1)[1]
p='src/ops/inkling2/inkling2.cu'
s=source(p)
k=(checkout/p).read_text(encoding='utf-8')
with tarfile.open(root/'kits'/'dp2.tgz')as a:
    bench=a.extractfile('unit.cuh').read().decode()
    for label in ('void depth_pair_out_kernel','void mix_out','void mix_sums','void depth_pair_sums_kernel'):
        candidate='void original' if label=='void depth_pair_out_kernel'else label
        assert norm(body(s,label))==norm(body(bench,candidate)),label
    for label in ('void pair_out','void depth_pair_out_kernel'):
        assert norm(body(k,label))==norm(body(bench,label)),label
    for label in ('void mix_sums','void depth_pair_sums_kernel','bool try_inkling2_depth_pair'):
        assert norm(body(s,label))==norm(body(k,label)),label
print('PASS stock and scoped test bodies for both stages, unchanged pair guard and producer')
