"""Rebuild the two measured implementations with the checkout's supporting headers."""
from pathlib import Path
from subprocess import check_output,run
import hashlib,sys,tempfile
repo=Path(sys.argv[1]).resolve()
arch,seed,pairs=sys.argv[2:5]
if not arch.removesuffix('a').isdigit():
    sys.exit("Expected an architecture such as 86, 89 or 120a")
here=Path(__file__).resolve().parent
stock='5860d1f0203847c7fbde28cd0f57d7e5bf802da5'
before=[]
after=[]
for path,old,new in [('src/ops/launcher/sampling.cu', 'e5a7545555f1f1e2e6a3c067cc4acbf02828429eb33b4d4d0af7280c18baab30', 'c7664db65f34d5018ccbb8c910095bc058d9d80daad45f1ec20a9bf95320a20d'), ('include/ninferno/ops/sampling.h', 'f7f58c4253303244857fa7ee767d66a53ef72a7a8241bad3b1860c4df66bd170', '097aa7f71b7bd5c87d6b8d9584976544ff0282bece41799fc7f94dae56130fcc')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def frag(l,h):
 i=l.index('__global__ void increment_token_counts_kernel')
 j=l.index('void increment_token_rows_launch',i)
 a=h.index('struct TokenCountRows')
 b=h.index('// token_ids is',a)
 return '#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cstdint>\nnamespace ninferno::ops {\n'+h[a:b]+l[i:j]+'}\n'
body=frag(*after)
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
    run([str(w/"run"),seed,pairs,'forced'],cwd=w,check=True)
