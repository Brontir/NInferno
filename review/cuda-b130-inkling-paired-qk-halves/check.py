#!/usr/bin/env python3
"""Check all included production source material and the placement of the dispatch."""
from pathlib import Path
import tarfile,subprocess,re,sys
checkout=Path(sys.argv[1])
root=Path(__file__).parent
before='ed4406f4e65e5543b89f468d46144db6d899b633'
def source(p):
    return subprocess.check_output(['git','-C',str(checkout),'show',before+':'+p]).decode().replace('\r\n','\n')
def work(p):return (checkout/p).read_text(encoding='utf-8')
def norm(s):
    # Formatter can move a word onto a new comment line.
    s=re.sub(r'//[^\n]*', '', s)
    return re.sub(r'\s+', '', s)
for kit in ['qk7']:
  with tarfile.open(root/'kits'/(kit+'.tgz'))as a:
    def get(n):return a.extractfile(n).read().decode().replace('\\r\\n','\\n')
    p='src/ops/inkling2/inkling2.cu'
    b,h=get('inkling2.cu'),get('after.cu')
    m=get('unit.cuh')
    assert b==source(p)
    assert norm(work(p))==norm(h)
    assert get('kv_address.h')==source('src/ops/softmax_attention/gemma4/kv_address.h')
    for s,where in [(b,m[:m.index('namespace altB')]),(h,m.split('namespace altP',1)[1].split('namespace altU')[0])]:
        tile=s[s.index('template <int G, bool Wide = false>'):s.index('__global__ void attention_join_kernel')]
        assert tile in where
    assert b[b.index('constexpr int kAttnWarps'):b.index('template <int G, bool Wide = false>')]in m
    assert b[b.index('template <int S>\n__global__ void attention_join_wide_kernel'):b.index('// The key splits a call takes:')] in m
print('PASS stock, production attention reduction, epilogue and KV helpers')
