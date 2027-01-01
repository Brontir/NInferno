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
for k in ('n3','n4'):
    with tarfile.open(root/'kits'/(k+'.tgz'))as a:
        def get(n):return a.extractfile(n).read().decode().replace('\\r\\n','\\n')
        p='src/ops/moe/moe_gemm_nvfp4.cu'
        b,h=get('before.cu'),get('after.cu')
        m=get('main.cu')
        assert b==source(p)
        assert norm(work(p))==norm(h)
        # New decoder is extracted from the candidate itself.
        assert h[h.index('#if'):h.index('void launch_gemm_nvfp4')] in m
        assert 'launch_step_tile<StepDecoder<Nvfp4DownShift>,kStepDown>'in norm(m)
        assert 'launch_step_tile<StepDecoder<g::Nvfp4Decoder>,kStepGateUp|kStepUp|kStepDown>'in norm(m)
        for p in a.getnames():
            if p.startswith(('src/','include/')):
                assert norm(work(p))==norm(get(p)),p
print('PASS stock, production shift, launch calls and headers')
