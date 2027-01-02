"""Rebuild the two measured implementations with the checkout's supporting headers."""
from pathlib import Path
from subprocess import check_output,run
import hashlib,sys,tempfile
repo=Path(sys.argv[1]).resolve()
arch,seed,pairs=sys.argv[2:5]
if not arch.removesuffix('a').isdigit():
    sys.exit("Expected an architecture such as 86, 89 or 120a")
here=Path(__file__).resolve().parent
stock='81784a18b6d77000548888f20103f237a53e0a9a'
before=[]
after=[]
for path,old,new in [('src/ops/linear_topk/merge.cu', '3fed134bdfed6e7367ef0667a9ac81b2e229931f83fa55d997fe82cb4e6c8319', '9a58c44fb77087760b87490a3760765d659fb2618be32d5680397907fbde98c9')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def head(tag,z):
 return z.replace('#include "core/device.h"','').replace('namespace ninferno::ops::detail {','namespace ninferno::ops::detail::v'+tag+' {')
body='#include <cstdio>\n#include <cstdlib>\n#define CUDA_CHECK(expr) do{auto error=(expr);if(error!=cudaSuccess){fprintf(stderr,"CUDA failure %s\\n",cudaGetErrorString(error));std::exit(2);}}while(0)\n\n\n\n\n'+head('stock',*before)+head('closed512',*after)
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
    run([str(w/"run"),seed,pairs,'closed512'],cwd=w,check=True)
