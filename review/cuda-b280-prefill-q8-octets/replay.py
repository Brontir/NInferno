"""Rebuild the two measured implementations with the checkout's supporting headers."""
from pathlib import Path
from subprocess import check_output,run
import hashlib,sys,tempfile
repo=Path(sys.argv[1]).resolve()
arch,seed,pairs=sys.argv[2:5]
if not arch.removesuffix('a').isdigit():
    sys.exit("Expected an architecture such as 86, 89 or 120a")
here=Path(__file__).resolve().parent
stock='09c65fda636638937e784fccb1ca8e9cc5f32faa'
before=[]
after=[]
for path,old,new in [('src/ops/kernel/embed_gather.cuh', '9bba209281e758c84705b395ba2a6c4864f6549c736706e2f31e0b9eaeae24f6', '8d5007ee718e18ce98ee07062460eda4edddb3f9f5ea66c136447d233e739a50'), ('src/ops/launcher/embed_gather.cu', '2e6590b1e2504bff5cd2f6272be0ed829d798ce09b44c120cdaf885e6cedf1c9', 'f04650fe0e1fc4954cde03dcd87a7c78d7e70b1b570db0163c8ff79d002af7e1')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
def header(tag,u,v):
 v=v.replace('#include "ops/kernel/embed_gather.cuh"','')
 v=v.replace('#include "core/device.h" // CUDA_CHECK','')
 v=v.replace('namespace ninferno::ops::detail {','namespace ninferno::ops::v'+tag+' {\nusing detail::Q8EmbedRoute;')
 return ns(u,tag)+v.replace('embed_gather_q8_2048_launch(ids,','v'+tag+'::embed_gather_q8_2048_launch(ids,')+'\n'
body='#include <cstdio>\n#include <cstdlib>\n#define CUDA_CHECK(expr) do{auto error=(expr);if(error!=cudaSuccess){fprintf(stderr,"CUDA failure %s\\n",cudaGetErrorString(error));std::exit(2);}}while(0)\n\n\n\n\n\n\n'+header('stock',*before)+header('signedlarger',*after)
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
    run([str(w/"run"),seed,pairs,'signedlarger'],cwd=w,check=True)
