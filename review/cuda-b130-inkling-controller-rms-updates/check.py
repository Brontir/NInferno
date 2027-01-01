#!/usr/bin/env python3
"""Verify production selection and compare expressions with the X layout before formatting."""
from pathlib import Path
import tarfile,subprocess,re,sys
checkout=Path(sys.argv[1])
root=Path(__file__).parent
base='2727af5839946619ad7cd9c51e4bc0475e9b242f'
def source(p):
    return subprocess.check_output(['git','-C',str(checkout),'show',base+':'+p]).decode().replace('\r\n','\n')
def norm(s):return re.sub(r'\s+','',re.sub(r'//[^\n]*','',s))
def part(s,a,b):return s[s.index(a):s.index(b,s.index(a)+len(a))]
def body(s,a):
    return part(s,s[s.index(a):s.index('{',s.index(a))+1],'\n}').split('{',1)[1]
p='src/ops/inkling2/inkling2.cu'
s=source(p)
k=(checkout/p).read_text(encoding='utf-8')
with tarfile.open(root/'kits'/'cn2.tgz')as a:
    bench=a.extractfile('main.cu').read().decode()
    for b in (s,k):
        assert norm(body(b,'void controller_norm_kernel'))==norm(body(bench,'void controller_norm_kernel'))
    assert norm(body(k,'void controller_norm_rows_kernel'))==norm(body(bench,'void controller_norm_rows_kernel'))
    hook='if (d == 2304 && inputs.size() == 3'
    launch=part(k,hook,'// Match the exact ordinary')
    assert norm(launch)==norm(part(bench,hook,'// Match the exact ordinary'))
    assert norm(body(k.replace(launch,''),'bool try_inkling2_control_norm'))==norm(body(s,'bool try_inkling2_control_norm'))
    assert norm(a.extractfile('warp.cuh').read().decode())==norm(source('src/ops/common/warp.cuh'))
print('PASS stock and production bodies, host guard, unchanged surrounding validation and selection')
