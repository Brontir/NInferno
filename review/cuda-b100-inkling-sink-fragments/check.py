#!/usr/bin/env python3
"""Match the confirmation kernel and headers to this branch."""
from pathlib import Path
import subprocess,sys,tarfile
root=Path(__file__).parent
repo=Path(sys.argv[1])
def text(data):return data.decode('utf-8').replace('\r\n','\n').rstrip('\n')
def work(name):return text((repo/name).read_bytes())
def git(rev,name):return text(subprocess.check_output(['git','-C',str(repo),'show',rev+':'+name]))
for kit in ('sink','sink2'):
    with tarfile.open(root/'kits'/(kit+'.tgz'))as a:
        def file(name):return text(a.extractfile(name).read())
        for name in a.getnames():
            if name.startswith(('src/','include/')):
                if name!='src/ops/inkling2/sink.cuh':
                    assert file(name)==git('b42c20b54aa5f62f8a0df03df1446c087076dbf9',name),name
                if name.endswith('/inkling2/sink.cuh'):
                    assert file(name).split()==work(name).split(),name
                else: assert file(name)==work(name),name
        if kit=='sink2':
            assert '#include "ops/inkling2/sink.cuh"' in file('main.cu')
            assert 'g::launch_sink(x,w,y,n,k,t,WK,s)' in file('main.cu')
            assert 'p.func!=(void*)g::sink_rows<WK>' in file('main.cu')
host=work('src/ops/inkling2/sink.cu')
assert 'g::launch_sink(x.data, w.qdata, out.data, n, k, t, r.warps_k, stream)' in host
assert 'r.warps_k != 8 && r.warps_k != 16' in host
assert 'try_inkling2_sink(hq, L.sink.weight, sink, work, s)' in work('src/models/inkling2/pass.cu')
print('PASS stock headers, measured kernel, model entry and projection guard')
