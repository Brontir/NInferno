#!/usr/bin/env python3
"""Verify production selection and compare expressions with the release before formatting."""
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
p='src/ops/inkling2/control_down.cu'
s=source(p)
k=(checkout/p).read_text(encoding='utf-8')
with tarfile.open(root/'kits'/'dn4.tgz')as a:
    bench=a.extractfile('main.cu').read().decode()
    prod=bench[bench.index('// A band of eight rows'):bench.index('} // namespace ninferno::ops::detail::generic')]
    assert norm(k[k.index('constexpr int kControlPairWidth'):k.index('} // namespace ninferno::ops::detail::generic')])==norm(prod)
    old=bench.split('namespace ninferno::ops::detail::generic::old {')[1].split('// A 64-wide BF16')[0]
    assert norm(part(s,'template <int WK>','// A 64-wide BF16'))==norm(old[:old.index('namespace ninferno::ops::detail::generic {')]).rstrip('}').replace('old::','')+'}'
    for label in ('ops/inkling2/control_down.h','ops/generic/generic_gemm.cuh'):
        assert norm(a.extractfile('src/'+label).read().decode())==norm(source('src/'+label))
for f in ['src/ops/inkling2/control_pair.cpp','src/ops/inkling2/control_down.h']:
    assert norm(source(f))==norm((checkout/f).read_text(encoding='utf-8'))
print('PASS stock, production guarded grouped launcher, expanded chain and unchanged scheduling')
