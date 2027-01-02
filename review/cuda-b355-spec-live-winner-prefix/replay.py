"""Rebuild the two measured implementations with the checkout's supporting headers."""
from pathlib import Path
from subprocess import check_output,run
import hashlib,sys,tempfile
repo=Path(sys.argv[1]).resolve()
arch,seed,pairs=sys.argv[2:5]
if not arch.removesuffix('a').isdigit():
    sys.exit("Expected an architecture such as 86, 89 or 120a")
here=Path(__file__).resolve().parent
stock='2a3b0eacc82ef3f482bb0a16819c1a7aa403e0cb'
before=[]
after=[]
for path,old,new in [('src/ops/kernel/argmax.cuh', '4802c22c2073885a20e1da4a5ed5151176b54a1a1a2260071eb954cf8e544023', '279ee08175c5c25756b510b2faada406fcde3f9f0f392a2c8b052a0d516eb63e'), ('src/ops/launcher/argmax.cu', '15c8d28663ea97b57e668f99d99aa2aeb2449d400978cf17ca3d28bca8bd6d5d', '5732f4f2be43d6f745bba207fb6853590fa7f9a16d2e6b04474568543a1b5d24')]:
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
def frag3(t,p,l):
 a=l.index('void argmax_verification_launch') if 'void argmax_verification_launch' in l else l.rindex('} // namespace')
 ll=l[:a]+l[l.rindex('} // namespace'):]
 z=frag(t,p,ll)
 i=z.rindex('}\n')
 return z[:i]+l[a:l.rindex('} // namespace')].replace('CUDA_CHECK(cudaGetLastError());','')+z[i:]
body=frag3('stock',*before)+frag3('active',*after)
with tempfile.TemporaryDirectory() as work:
    w=Path(work)
    (w/"kernels.cuh").write_bytes(body.encode())
    (w/"main.cu").write_bytes((here/"harness.cu").read_bytes())
    flags=["-std=c++20","-arch=sm_"+arch,"-DNINFERNO_BUILD_ARCH="+arch.removesuffix("a"),"-I"+str(repo/"include"),"-I"+str(repo/"src"),"-I.","--expt-relaxed-constexpr","-O3","-lineinfo","-Xptxas=-v"]
    if (here/"generated").exists():
        flags+=["-I"+str(here/"generated")]
    if arch!="120a":
        flags+=["-DNINFERNO_WITHOUT_NVFP4"]
    run(["nvcc",*flags,"main.cu","-o","run"],cwd=w,stdout=sys.stderr,check=True)
    print("candidate,case,seed,pair,before_us,after_us,oracles,before_first,after_first,before_second,after_second,flip,cold",flush=True)
    run([str(w/"run"),seed,pairs,'active'],cwd=w,check=True)
