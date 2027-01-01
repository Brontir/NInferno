#!/usr/bin/env python3
"""Verify rebase against #2521, helper byte ranges and the wide-prompt file."""
import hashlib,subprocess,sys,tarfile
from pathlib import Path
repo=Path(sys.argv[1]);src=Path(sys.argv[2]) if len(sys.argv)>2 else repo
root=Path(__file__).parent
moe='src/ops/moe/'
step=moe+'moe_step_tile.cuh'
unit=moe+'moe_gemm_ggml_iq3xxs_frag.cu'
prompt=moe+'moe_iq_prompt_up.cuh'
def git(name):
    return subprocess.check_output(['git','-C',str(repo),'show','19b8d718758e6b55b1252c43a250812dfc2e700d:'+name]).decode().replace('\r\n','\n')
def read(t,name):return t.extractfile(name).read().decode().replace('\r\n','\n')
with tarfile.open(root/'rerun.tgz')as a:
    hashes=read(a,'kernels.sha256').splitlines()
    for line in hashes:
        digest,name=line.split('  ')
        assert hashlib.sha256(a.extractfile(name).read()).hexdigest()==digest
    assert read(a,'master.inc')==git(unit)
    assert read(a,prompt)==git(prompt)
    assert read(a,unit)==(src/unit).read_text()
    assert read(a,step)==(src/step).read_text()
    after=read(a,unit)
    assert after.index('launch_iq_prompt_up')<after.index('#if NINFERNO_BUILD_ARCH')<after.index('launch_iq3xxs_moe')
    assert after[:after.index('#if NINFERNO_BUILD_ARCH')]+after[after.index('    launch_iq3xxs_moe'):]==git(unit)
    stock=git(step)
    before=stock[stock.index('template <class Decoder, int W, Stage S, bool Relocated, bool Paired>'):stock.index('template <class Decoders, int W, Stage S, bool Paired>')]
    assert read(a,'baseline.inc')==before.replace('void step_tile_kernel(', 'void stock_step_tile_kernel(')
    for entry in a:
        name=entry.name
        if name.startswith(('include/','src/'))and name not in (unit,step):
            assert read(a,name)==git(name),name
print('PASS stock A body, dispatcher H, transitive sources, master.inc, shared wide dispatch, kernel SHA-256 values')
