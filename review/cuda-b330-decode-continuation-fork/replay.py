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
for path,old,new in [('src/ops/kernel/scatter.cuh', '6c72c6cbf24dbdf49fc2dadc97a5eec3ee2733fc551325691dd5b877e171bc0a', '6d08e590743328daee9170c4a8c57ad5d412fbe6c523652631d14cf334a38faa'), ('src/ops/launcher/scatter.cu', 'b9f60772262ca30a80da9824d7a7c62b6fb278c5189cad70c23f2c397d5bc681', 'b40c1b0a110068adfdf46b7cdd36a4aa8a9117098f2b5f24ffd8f0e6a36937e5')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
def frag(t,p,l):
 a=l.index('void scatter_launch(')
 b=l.index('void copy_bf16_rows_launch(')
 return ns('''#include "ops/common/math.h"
'''+p[:p.rindex('} // namespace')]+'''struct Tensor{void* data;int ne[2];};
constexpr int kMaxGridYZ=65535;
'''+l[a:b].replace('CUDA_CHECK(cudaGetLastError());','')+'}\n',t)
body=frag('stock',*before)+frag('fork',*after)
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
    run([str(w/"run"),seed,pairs,'direct'],cwd=w,check=True)
