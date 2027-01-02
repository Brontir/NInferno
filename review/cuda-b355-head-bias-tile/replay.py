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
for path,old,new in [('src/ops/pruned_head/pruned_head.cu', '8abf3f283f9db89032e737fc07ad2d01c06b1e28098b3d4fcd117898e0c4cc92', '423e86761d0989464563ac8ffb6d94c6fc5658dcb6cb6a93529d945d2345e685')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def frag(z,tag):
 start="namespace ninferno::ops::detail {"
 x=z[z.index(start):z.index("// ---- the rows that reach")]
 x=x.replace("namespace {","namespace v"+tag+" {",1)
 x=x[:x.index("// ---- the copy")]+x[x.index("// ---- the bar"):]
 return x+"\n}\n}\n"
def cpp(b,a,t):
 x=b.split("namespace ninferno::ops::detail {")[0].replace('#include "ops/generic/generic_gemm.cuh"','').replace('#include "core/device.h"','')
 return x+frag(b,'stock')+frag(a,t)
body=cpp(before[0],after[0],'vector')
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
    run([str(w/"run"),seed,pairs,'bar'],cwd=w,check=True)
