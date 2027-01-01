#!/usr/bin/env python3
"""Check tested source and the attempted-use path against production."""
from pathlib import Path
import subprocess,sys,tarfile
root=Path(__file__).parent
repo=Path(sys.argv[1])
def text(data):return data.decode('utf-8').replace('\r\n','\n').rstrip('\n')
def work(name):return text((repo/name).read_bytes())
def git(rev,name):return text(subprocess.check_output(['git','-C',str(repo),'show',rev+':'+name]))
for kit in ('qeight','qproof','qchain','qguard2'):
    with tarfile.open(root/'kits'/(kit+'.tgz'))as a:
        def file(name):return text(a.extractfile(name).read())
        for name in a.getnames():
            if name.startswith(('src/','include/')):
                if name.endswith('/q8_short.cuh'):
                    if kit!='qproof':
                        assert file(name).split()==work(name).split(),name
                else:
                    assert file(name)==git('b42c20b54aa5f62f8a0df03df1446c087076dbf9',name),name
                    assert file(name)==work(name),name
        if kit in ('qchain','qguard2'):
            assert '#include "ops/linear/q8/q8_short.cuh"' in file('main.cu')
            assert 'g::launch_q8_short(a,s)' in file('main.cu')
            assert 'p.func!=(void*)g::q8_short_store' in file('main.cu')
            assert 'args.pdl_prefetch=1' in file('main.cu')
host=work('src/ops/linear/q8/q8_short.cu')
assert 'g::launch_q8_short(a, stream)' in host and 'if (n / 16 > device_class().sms) return false;' in host and 'r.warps_k != 16' in host
assert 'try_linear_q8_short(x, p.weight, out, p.policy, work, s)' in work('src/models/inkling2/pass.cu')
print('PASS stock headers, measured kernel, model entry and projection guard')
