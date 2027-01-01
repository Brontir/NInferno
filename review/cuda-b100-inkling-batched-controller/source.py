#!/usr/bin/env python3
"""Match production source to the final two-TU harness and the experimental kernels."""
from pathlib import Path
import re,subprocess,sys,tarfile
root=Path(__file__).parent
repo=Path(sys.argv[1])
def baseline(path):
    return subprocess.check_output(['git','-C',str(repo),'show','9b07340a931a35dc040bd7a73702c3a873872a80:'+path]).decode().replace('\r\n','\n')
def norm(s):return re.sub(r'\s','',s).replace('Triplet','ControlDown')
def inside(s,start,end):
    a=s.index(start)
    return s[a:s.index(end,a)]
def file(ar,name):
    return ar.extractfile(name).read().decode().replace('\r\n','\n')
with tarfile.open(root/'kits'/'ctrl3.tgz')as a,tarfile.open(root/'kits'/'ctrl2sync.tgz')as p:
    path='src/ops/inkling2/control_down.cu'
    unit=file(a,path)
    assert '#include "ops/inkling2/control_down.cu"' in file(a,'down.cu')
    assert 'g::launch_control_down(view,WK,s)'in file(a,'main.cu')
    assert 'p.func!=tested_symbol(WK)'in file(a,'main.cu')
    for f in [n for n in a.getnames()if n.startswith(('src/','include/'))]:
        assert file(a,f)==(repo/f).read_text(),f
        if not f.startswith('src/ops/inkling2/control_down.'):
            assert file(a,f)==baseline(f),f
    old=file(p,'trial.cuh')
    k='// A 16 x 8 BF16 store tile'
    assert norm(inside(unit,k,'void launch_control_down'))==norm(inside(old,k,'} // namespace ninferno::ops::detail::generic'))
    assert file(a,'src/ops/generic/generic_gemm.cuh')==file(p,'src/ops/generic/generic_gemm.cuh')
    host=(repo/'src/ops/inkling2/control_pair.cpp').read_text()
    assert 'g::launch_control_down(p, r.warps_k, stream)'in host
    assert 'r.cluster != 1' in host and 'g::launch_answer' in host
    assert 'try_inkling2_control_down(pairs, down, z, work, s)'in (repo/'src/models/inkling2/pass.cu').read_text()
print('PASS stock headers, measured TU, pilot kernel, model entry and projection guard')
