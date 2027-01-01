#!/usr/bin/env python3
"""Check that the measured fragment matches the final update kernel and launch."""
from pathlib import Path
import sys,tarfile,re,subprocess
root=Path(__file__).parent
repo=Path(sys.argv[1])
ref='4c66e6cdff7545d09d6ae6a200b09aeb1d6c047f'
name='src/ops/inkling2/control_down.cu'
def unpack(b):return b.decode('utf-8').replace('\r\n','\n').rstrip()
def normalize(s):return re.sub(r'\s+','',re.sub(r'//.*','',s))
def kernel(text,sym):
    start=text.index('void '+sym+'(')
    return normalize(text[start:text.index('\n}',start)+2])
def base(n):return unpack(subprocess.check_output(['git','-C',str(repo),'show',ref+':'+n]))
def work(n):return unpack((repo/n).read_bytes())
orig=base(name)
new=work(name)
with tarfile.open(root/'kits'/'ffch2.tgz')as a:
    def get(n):return unpack(a.extractfile(n).read())
    for n in a.getnames():
        if n.startswith('src/') and '/control_down.' not in n:
            if n=='src/core/weight.h':
                assert normalize(get(n)).replace('constfloat*peak=nullptr;','')==normalize(base(n))
            else:assert base(n)==get(n),n
    for sym in ['control_kernel','controller_norm_kernel','norm_pair_resident_kernel']:
        assert kernel(base('src/ops/inkling2/inkling2.cu'),sym)==kernel(get('main.cu'),sym)
    h='src/ops/inkling2/control_down.h'
    assert normalize(work(h))==normalize(get(h))
    raw=get(name)
    for sym in ['update_ffn','launch_control_update']:
        assert kernel(raw,sym)==kernel(new,sym)
    call='expand_mma<WK>(a,col,r,quad,sum,tail);'
    helper=kernel(new,'expand_mma').split('{',1)[1][:-1]
    assert kernel(new,'expand_six').replace(call,helper)==kernel(orig,'expand_six')
    assert kernel(new,'expand_fragment').replace(call,helper)==kernel(raw,'expand_fragment')
    assert 'g::launch_control_update(y,WK,s);'in get('main.cu')
    assert 'g::launch_control_update(p,r.warps_k,stream);'in normalize(work('src/ops/inkling2/control_pair.cpp'))
    assert 'ops::try_inkling2_control_update(' in work('src/models/inkling2/pass.cu')
print('PASS measured expansion, update, controller baselines, original six expansion and route')
