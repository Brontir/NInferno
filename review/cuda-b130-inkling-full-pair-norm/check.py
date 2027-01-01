#!/usr/bin/env python3
"""Verify production selection and compare expressions with the F layout before formatting."""
from pathlib import Path
import tarfile,subprocess,re,sys
checkout=Path(sys.argv[1])
root=Path(__file__).parent
base='a441c49ca436cce2f08ec9bf0f207c0695065222'
def source(p):
    return subprocess.check_output(['git','-C',str(checkout),'show',base+':'+p]).decode().replace('\r\n','\n')
def norm(s):return re.sub(r'\s+','',re.sub(r'//[^\n]*','',s))
def part(s,a,b):return s[s.index(a):s.index(b,s.index(a)+len(a))]
def body(s,a):
    return part(s,s[s.index(a):s.index('{',s.index(a))+1],'\n}').split('{',1)[1]
p='src/ops/inkling2/inkling2.cu'
s=source(p)
k=(checkout/p).read_text(encoding='utf-8')
with tarfile.open(root/'kits'/'pn2.tgz')as a:
    bench=a.extractfile('main.cu').read().decode()
    w=part(bench,'namespace armF {','namespace armG {')
    stock=bench.split('namespace armD')[0]
    for name,i in [('void norm_pair_resident_kernel','kNormItems'),('void controller_pairs_kernel','Items')]:
        assert norm(body(s,name))==norm(body(stock,name))
        z=norm(body(k,name))
        z=z.replace('constexprboolfull=kNormItems==kFullPairItems;','')
        z=z.replace('constinthidden=full?kNormItems*kNormThreads:width;','constexprinthidden=2304;')
        z=z.replace('constinthidden=Items==kFullPairItems?Items*threads:width;','')
        z=z.replace('constexprintthreads=kNormThreads;','constexprinthidden=2304;constexprintthreads=256;')
        z=z.replace('__align__('+i+'==kFullPairItems?16:4)','__align__(16)')
        z=z.replace('norm_pair_sum<'+i+'>','fold')
        assert z==norm(body(w,name)),name
    z=norm(body(k,'float norm_pair_sum'))
    z=z.split('returnblock_sum(v,scratch);')[1].replace('kNormThreads/32','8').replace('v','x')
    assert z==norm(body(w,'float fold'))
    assert 'kFullPairItems=9;'in norm(k)and'kNormThreads=256;'in norm(k)
    assert 'a.ne[0]==kNormThreads*kFullPairItems&&a.ne[1]<=8'in norm(k)
    assert 'h==kNormThreads*kFullPairItems&&t<=8'in norm(k)
    assert norm(body(source('src/ops/inkling2/control_down.cu'),'void down_triple'))==norm(body(bench,'void down_triple'))
print('PASS stock and F expressions, specialization, guards and Down chain')
