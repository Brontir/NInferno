#!/usr/bin/env python3
"""Compare the timed source to the reviewed checkout. Ignore comments and whitespace."""
from pathlib import Path
import sys,tarfile,re,subprocess
root=Path(__file__).parent
repo=Path(sys.argv[1])
ref='b27038d0a33fcf277531bd9e3bbe153974ab5e4d'
name='src/ops/inkling2/inkling2.cu'
def unpack(b):return b.decode('utf-8').replace('\r\n','\n').rstrip()
def normalize(s):return re.sub(r'\s+','',re.sub(r'//.*','',s))
def kernel(text,sym):
    start=text.index('void '+sym+'(')
    return normalize(text[start:text.index('\n}',start)+2])
def base(n):return unpack(subprocess.check_output(['git','-C',str(repo),'show',ref+':'+n]))
orig=base(name)
new=unpack((repo/name).read_bytes())
with tarfile.open(root/'kits'/'mproof.tgz')as a:
    def get(n):return unpack(a.extractfile(n).read())
    for n in a.getnames():
        if n.startswith('src/'):assert base(n)==get(n),n
    for sym in ['depth_mix_sums_kernel','depth_mix_out_kernel','depth_mix_token_kernel']:
        assert kernel(orig,sym)==kernel(get('unit.cuh'),sym)
        assert kernel(orig,sym)==kernel(new,sym)
    k=get('kernel.inc').replace('depth_dense_out','depth_short_out_B')
    assert kernel(k,'depth_short_sums')==kernel(new,'depth_short_sums')
    assert kernel(k,'depth_short_out_B').replace('_B','')==kernel(new,'depth_short_out')
    assert "else if(c=='B')depth_dense_out<Live>"in get('main.cu')
    assert 'p.queries==1&&hidden==9*kMixThreads&&tokens<=16'in normalize(new)
print('PASS stock kernels, dependencies, B candidate and production dispatch')
