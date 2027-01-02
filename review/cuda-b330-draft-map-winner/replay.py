"""Rebuild the two measured implementations with the checkout's supporting headers."""
from pathlib import Path
from subprocess import check_output,run
import hashlib,sys,tempfile
repo=Path(sys.argv[1]).resolve()
arch,seed,pairs=sys.argv[2:5]
if not arch.removesuffix('a').isdigit():
    sys.exit("Expected an architecture such as 86, 89 or 120a")
here=Path(__file__).resolve().parent
stock='016320005cffdffbe23c87a0277f0f85c59404f3'
before=[]
after=[]
for path,old,new in [('src/ops/kernel/argmax.cuh', 'b42580fcf23cdd2bdbae166e8601fd01ddac0d28e8fe736f1ae41a2f965d52c1', '0380ad0626fec41e946a5bf0fe2868d877a627e59146c8878d7aeb58f03cf5a2'), ('src/ops/launcher/argmax.cu', 'f71bfb4f9e7a5ac1547325cb92013ebc183e52aca99d981d6bdb30488c6f9dcf', '0bb7ddbe694cc9682737f709240d77d10c48ed25fb0e747ffbda5c5deb39b075'), ('src/ops/kernel/speculative_round.cuh', '9af6bb92d9c21624763cc9bfb9b66e03641ba212036889b42e1bc962ee41462b', '9af6bb92d9c21624763cc9bfb9b66e03641ba212036889b42e1bc962ee41462b')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
def frag(tag,p,l):
 a=l.index('void argmax_launch')
 b=l.index('    for_each_token_slice')
 c=l.index('        // No node')
 d=l.index('    });',c)
 x='''struct Tensor{void* data;int ne[2];};
template<class T>int div_up(T x,int y){return (x+y-1)/y;}
'''+l[l.index('bool argmax_mapped_launch') if 'bool argmax_mapped_launch' in l else a:b]+'''    const int token_count=t_count;
    const Tensor logits_slice=logits,out_slice=out;
'''+l[c:d]+'}\n'
 return ns(p[:p.rindex('} // namespace')]+x.replace('CUDA_CHECK(cudaGetLastError());','')+'}\n',tag)
def remap(q):
 return '#include <cstdint>\n'+q[q.index('__global__ void proposal_remap_token_ids_kernel'):q.index('\n}',q.index('__global__ void proposal_remap_token_ids_kernel'))+3]
body=remap(before[2])+frag('stock',*before[:2])+frag('onemap',*after[:2])
with tempfile.TemporaryDirectory() as work:
    w=Path(work)
    (w/"kernels.cuh").write_bytes(body.encode())
    (w/"main.cu").write_bytes((here/("screen.cu" if seed=="17" else "harness.cu")).read_bytes())
    flags=["-std=c++20","-arch=sm_"+arch,"-DNINFERNO_BUILD_ARCH="+arch.removesuffix("a"),"-I"+str(repo/"include"),"-I"+str(repo/"src"),"-I.","--expt-relaxed-constexpr","-O3","-lineinfo","-Xptxas=-v"]
    if (here/"generated").exists():
        flags+=["-I"+str(here/"generated")]
    if arch!="120a":
        flags+=["-DNINFERNO_WITHOUT_NVFP4"]
    run(["nvcc",*flags,"main.cu","-o","run"],cwd=w,stdout=sys.stderr,check=True)
    print("candidate,case,seed,pair,before_us,after_us,oracles,before_first,after_first,before_second,after_second,flip,cold",flush=True)
    run([str(w/"run"),seed,pairs,'mapped'],cwd=w,check=True)
