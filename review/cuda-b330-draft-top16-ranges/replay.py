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
for path,old,new in [('src/ops/launcher/logits_top16.cu', 'd60c51587962bc03905c66fa056457f0f0f49c813a620c9be8365448b289d474', '8a255c0b0d008892931f64753fb6a7c00cb1dbf3e203864676ce295eb6407170'), ('src/ops/launcher/logits_top16.h', '5ee27e9d58a644ba3fd345d9c8a37bcdda732e8aa9a06567a146a0616b741f1a', '7f2b92fd3fbca9656750f2d00b22f08fe34fae979c38f05cf97fb3375aabb31c')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def frag(t,l,v):
 i=l.index('namespace ninferno::ops::detail')
 x=v[v.index('inline constexpr int kTop16Ranges'):v.index('void logits_top16_ranges_launch')] if 'inline constexpr int kTop16Ranges' in v else ''
 return l[l.index('#include "ops/common/score_id_order.cuh"'):i]+'namespace ninferno::ops::detail::v'+t+' {\nstruct Tensor{void* data;int ne[2];};\n'+x+l[l.index('namespace {',i):].replace('CUDA_CHECK(cudaGetLastError());','')+'\n'
def frag2(t,l,v):
 return frag(t,l,v.replace('kTop16Lists','kTop16Ranges'))
body=frag2('stock',*before)+frag2('tshort',*after)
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
    run([str(w/"run"),seed,pairs,'top16'],cwd=w,check=True)
