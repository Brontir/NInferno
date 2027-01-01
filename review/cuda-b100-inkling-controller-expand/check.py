#!/usr/bin/env python3
"""Check the exact measured CUDA implementation and stock generic RMMA headers."""
from pathlib import Path
import subprocess,sys,tarfile
root=Path(__file__).parent
repo=Path(sys.argv[1])
def text(data):return data.decode('utf-8').replace('\r\n','\n')
def work(name):return text((repo/name).read_bytes())
def git(rev,name):return text(subprocess.check_output(['git','-C',str(repo),'show',rev+':'+name]))
for kit,base in [('gain','0610e00960f010cf2fc50bee7f644f5ae95dd694'),('gsix','9fb9841bd1fe61428cac4fc37406937b854e7680')]:
    with tarfile.open(root/'kits'/(kit+'.tgz'))as a:
        def file(name):return text(a.extractfile(name).read())
        for name in a.getnames():
            if name.startswith(('src/','include/')):
                if not name.startswith('src/ops/inkling2/control_down.'):
                    assert file(name)==git(base,name),name
                if kit=='gsix' and name=='src/core/weight.h':
                    if file(name)!=work(name):
                        assert work(name)==git('f2bb2ccf60d6b4dfa06cd4a31375fa80379f991c',name)
                        print('Using pre-2522 Weight without peak. See stack hashes.')
                elif kit=='gsix':assert file(name)==work(name),name
        if kit=='gsix':
            assert '#include "ops/inkling2/control_down.cu"' in file('down.cu')
            assert 'g::launch_control_expand(arg,WK,s)' in file('main.cu')
            assert 'p.func!=tested_symbol(WK)' in file('main.cu')
            assert 'g::launch_control_down(low,WK==1?8:16,s)' in file('main.cu')
host=work('src/ops/inkling2/control_pair.cpp')
assert 'g::launch_control_expand(p, r.warps_k, stream)' in host
assert 'plans[j].first.executed != plans[0].first.executed' in host
assert 'try_inkling2_control_expand(group, work, s)' in work('src/models/inkling2/pass.cu')
print('PASS stock headers, measured TU, model entry and projection guard')
