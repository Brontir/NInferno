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
for path,old,new in [('src/ops/kernel/embed_gather.cuh', 'f6e5416588ab1ce975455b60fa478c7239979a4f30c29a48904318ca2635229e', '9bba209281e758c84705b395ba2a6c4864f6549c736706e2f31e0b9eaeae24f6'), ('src/ops/launcher/embed_gather.cu', 'a6dbad7ae92ab9dadaf4a2f2ff080721388fb9a5238c8c5f6a5f9c316baec1ed', '2e6590b1e2504bff5cd2f6272be0ed829d798ce09b44c120cdaf885e6cedf1c9')]:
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
body='#include <cstdio>\n#include <cstdlib>\n#define CUDA_CHECK(expr) do{auto error=(expr);if(error!=cudaSuccess){fprintf(stderr,"CUDA failure %s\\n",cudaGetErrorString(error));std::exit(2);}}while(0)\n\n\n\n\n'+header('stock',*before)+header('q6bulk',*after)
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
    run([str(w/"run"),seed,pairs,'q6bulk'],cwd=w,check=True)
