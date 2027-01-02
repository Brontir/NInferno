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
for path,old,new in [('src/ops/launcher/draft_choices.cu', 'aa9bab1c1ca60084ba7670c7efae127a27ed3d4696b156668bdaba366123aa0f', '6faa53e159893963a5ab09bc8352b6fd250512f37d6c535ed1fb30aa22e0677f'), ('src/ops/kernel/logit_softcap.cuh', 'a25d577b0338e02cb090ced3b3452f0385357fe427a37f74b3ef4646a678bae1', 'a25d577b0338e02cb090ced3b3452f0385357fe427a37f74b3ef4646a678bae1'), ('src/ops/launcher/logit_softcap.cu', '1707f3ce52b0a63beaf0fd01c7d858fa77c9185773a350a0812ddf223b515835', '1707f3ce52b0a63beaf0fd01c7d858fa77c9185773a350a0812ddf223b515835')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
def frag(tag,p,l):
 a=l.index('void logit_softcap_launch(')
 b=l.index('} // namespace ninferno::ops::detail')
 z='''#include "ops/common/math.h"
#include <algorithm>
#include <limits>
namespace ninferno::ops {
struct Tensor{void* data;std::int64_t n;std::int64_t numel()const{return n;}};
'''+l[a:b].replace('CUDA_CHECK(cudaGetLastError());','')+'}\n'
 return ns(p+z,tag)
def header(tag,z):
 z=z[:z.index('// One thread for the few rows')].replace('#include "core/device.h" // CUDA_CHECK','')
 return z.replace('namespace {','namespace v'+tag+' {',1)+'}\n}\n'
body=frag('soft',*before[1:])+header('stock',before[0])+header('dcwide',after[0])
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
    run([str(w/"run"),seed,pairs,'cap'],cwd=w,check=True)
