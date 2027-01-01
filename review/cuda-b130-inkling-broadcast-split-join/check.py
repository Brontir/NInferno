#!/usr/bin/env python3
"""Compare the timing extract with the producer, both join kernels and launch dispatch."""
from pathlib import Path
import tarfile,subprocess,re,sys
checkout=Path(sys.argv[1])
root=Path(__file__).parent
before='a441c49ca436cce2f08ec9bf0f207c0695065222'
def source(p):
    return subprocess.check_output(['git','-C',str(checkout),'show',before+':'+p]).decode().replace('\r\n','\n')
def norm(s):return re.sub(r'\s+','',re.sub(r'//[^\n]*','',s))
def part(s,a,b):return s[s.index(a):s.index(b,s.index(a)+len(a))]
p='src/ops/inkling2/inkling2.cu'
s=source(p)
k=(checkout/p).read_text(encoding='utf-8')
with tarfile.open(root/'kits'/'j3.tgz')as a:
    bench=a.extractfile('unit.cuh').read().decode()
    for before_,after_ in [('constexpr int kAttnWarps','template <int S>\n__global__ void attention_join_wide_kernel'),('template <int S>\n__global__ void attention_join_wide_kernel','// The key splits a call takes:')]:
        assert norm(part(s,before_,after_))in norm(bench)
    candidate=part(k,'template <int S>\n__global__ void attention_join_pairs_kernel','// The key splits a call takes:')
    assert norm(candidate)in norm(bench)
    for name,src in [('stock',s),('new',k)]:
        base=part(src,'void launch_attention(','} // namespace\n\nstd::size_t inkling2_depth_mix_scratch_bytes')
        suffix=base[base.index('    if (p.splits > 1)'):]
        assert norm(suffix)in norm(bench.split('void suffix_'+name+'(',1)[1])
    assert 'static_assert(kAttnPart%2==0&&S<=32);'in norm(candidate)
    assert 'gate&&reinterpret_cast<std::uintptr_t>(p.part)%alignof(float2)==0' in norm(k)
print('PASS stock producer, scalar and paired joins, both launch suffixes and alignment guard')
