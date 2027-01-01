#!/usr/bin/env python3
"""Check all included production source material and the placement of the dispatch."""
from pathlib import Path
import tarfile,subprocess,re,sys
checkout=Path(sys.argv[1])
root=Path(__file__).parent
before='0d77e540047a21c940d3b6f7c04d5eec3e916f86'
def source(p):
    return subprocess.check_output(['git','-C',str(checkout),'show',before+':'+p]).decode().replace('\r\n','\n')
def work(p):return (checkout/p).read_text(encoding='utf-8')
def norm(s):
    # Formatter can move a word onto a new comment line.
    s=re.sub(r'//[^\n]*', '', s)
    return re.sub(r'\s+', '', s)
with tarfile.open(root/'kits'/'w4.tgz')as a:
    def get(n):return a.extractfile(n).read().decode().replace('\r\n','\n')
    f='src/ops/moe/moe_wide.cu'
    b,h=get('before.cu'),get('after.cu')
    assert b==source(f)
    assert norm(work(f))==norm(h)
    old=b[:b.index('template <class C, bool kRelocated>')]
    tile=h[h.index('// Half the warps for a Down job'):h.index('template <class C, Stage S, bool kRelocated>')]
    new=h[h.index('// A mixed-format layer'):h.index('template <class C, bool kRelocated>')]
    assert get('base.cuh')==old+'\nnamespace revised {\n'+tile+new+'}\n} }\n'
    assert 'if(stage==Stage::Down&&a.w4a8_columns==16&&!a.expert_codes)'in norm(h)
    assert 'if(p.fp16_down)' in norm(work('src/ops/moe/moe.cpp'))
    code=norm(work('src/ops/moe/moe.cpp')).split('if(p.fp16_down){')[-1].split('launch_moe_wide')[0]
    assert 'args.w4a8_columns=p.job_columns;'in code
    for p in a.getnames():
        if p.startswith(('src/','include/')):
            assert norm(work(p))==norm(get(p)),p
print('PASS stock, production tile, dispatch guards and headers')
