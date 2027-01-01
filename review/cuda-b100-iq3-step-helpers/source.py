#!/usr/bin/env python3
"""Compare the timed source with this proposal and its parent. No writes."""
import hashlib,subprocess,sys,tarfile
from pathlib import Path
repo=Path(sys.argv[1]);src=Path(sys.argv[2]) if len(sys.argv)>2 else repo
root=Path(__file__).parent
moe='src/ops/moe/'
step=moe+'moe_step_tile.cuh'
unit=moe+'moe_gemm_ggml_iq3xxs_frag.cu'
def git(name):
    return subprocess.check_output(['git','-C',str(repo),'show','67c01e161:'+name]).decode().replace('\r\n','\n')
def read(t,name):return t.extractfile(name).read().decode().replace('\r\n','\n')
with tarfile.open(root/'kits/confirm2.tgz')as new,tarfile.open(root/'kits/confirm.tgz')as old:
    assert {e.name for e in new}=={e.name for e in old}
    for e in new:
        n=e.name
        a,b=read(new,n),read(old,n)
        if n=='run.sh':assert a==b.replace('--f 64 ', '--f 128 ')
        else:assert a==b
    pre=git(step)
    before=pre[pre.index('template <class Decoder, int W, Stage S, bool Relocated, bool Paired>'):pre.index('template <class Decoders, int W, Stage S, bool Paired>')]
    assert read(new,'baseline.inc')==before.replace('void step_tile_kernel(', 'void stock_step_tile_kernel(')
    assert read(new,step)==(src/step).read_text()
    with tarfile.open(root/'kits/folded.tgz')as folded,tarfile.open(root/'kits/certified.tgz')as proof:
        for entry in proof:
            if entry.name!='run.sh':assert read(proof,entry.name)==read(folded,entry.name)
            if entry.name.startswith(('include/','src/'))and entry.name!=unit:
                assert read(new,entry.name)==read(folded,entry.name)
        assert read(new,'baseline.inc')==read(folded,'baseline.inc')
        assert read(folded,unit)==(src/unit).read_text()
        dispatch=read(folded,unit)
        enabled=''.join(line for line in dispatch.splitlines(True)if not line.strip().startswith(('#if','#endif','// NINFERNO-SPECIAL','// bound spills')))
        assert read(new,unit)==enabled
    for e in new:
        if e.name.startswith(('include/','src/'))and e.name not in (unit,step):
            assert read(new,e.name)==git(e.name),e.name
print('PASS stock A body, dispatcher H, transitive sources, corrected synthetic width')
