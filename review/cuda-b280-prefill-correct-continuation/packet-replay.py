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
for path,old,new in [('src/ops/kernel/speculative_round.cuh', '9af6bb92d9c21624763cc9bfb9b66e03641ba212036889b42e1bc962ee41462b', '9af6bb92d9c21624763cc9bfb9b66e03641ba212036889b42e1bc962ee41462b'), ('src/ops/launcher/speculative_round.cu', 'c2279a359589cf00ceebc3bfccc6009f7498cac024363c215cb3b0d141c3c709', 'c2279a359589cf00ceebc3bfccc6009f7498cac024363c215cb3b0d141c3c709'), ('src/ops/kernel/scatter.cuh', '6c72c6cbf24dbdf49fc2dadc97a5eec3ee2733fc551325691dd5b877e171bc0a', '6c72c6cbf24dbdf49fc2dadc97a5eec3ee2733fc551325691dd5b877e171bc0a'), ('src/ops/launcher/scatter.cu', 'b9f60772262ca30a80da9824d7a7c62b6fb278c5189cad70c23f2c397d5bc681', 'b9f60772262ca30a80da9824d7a7c62b6fb278c5189cad70c23f2c397d5bc681'), ('src/models/qwen3_5/program/prefill.cpp', 'd5e1eb929766549d2eecdf89ba041e5ab355ed5a9727628d45718bbee2702f88', 'd71618d688f3b9e948f00964ad9b9cb37e728bf793931a2d54b3a0e354824f09')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def pre(q,l,sc,sl):
 x='''#include "ops/common/math.h"
#include "ops/common/speculative_hidden.cuh"
#include <algorithm>
#include <cuda_bf16.h>
namespace ninferno::ops {
struct Tensor{void* data;int ne[3];};
}
'''
 a=q.index('template <class Element>\n__global__ void\nspeculative_select_scatter_hidden_kernel')
 i=l.index('template <class Launch>\nvoid launch_continuation')
 j=l.index('} // namespace',i)
 k=l.index('void speculative_select_scatter_hidden_launch')
 p=sl.index('void scatter_launch(')
 r=sl.index('void copy_bf16_rows_launch')
 return x+sc.replace('#pragma once','')+'\nnamespace ninferno::ops {\n'+q[a:]+ '\nnamespace ninferno::ops::detail {\nconstexpr int kMaxGridYZ=65535;\n'+sl[p:r].replace('CUDA_CHECK(cudaGetLastError());','')+l[i:j].replace('CUDA_CHECK(cudaGetLastError());','')+l[k:]
def frag(t,q,l):
 a=q.index('template <class Element>\n__global__ void\nspeculative_select_accepted_hidden_kernel') if 'template <class Element>\n__global__ void\nspeculative_select_accepted_hidden_kernel' in q else q.index('__global__ void speculative_select_accepted_hidden_kernel')
 b=q.index('__global__ void speculative_place_side_drafts_kernel')
 i=l.index('void speculative_select_accepted_hidden_launch')
 j=l.index('void speculative_place_side_drafts_launch')
 return 'namespace ninferno::ops::v'+t+' {\n'+q[a:b]+l[i:j].replace('CUDA_CHECK(cudaGetLastError());','')+'}\n'
with tempfile.TemporaryDirectory() as t:
    temp=Path(t)
    for (name,_,_),x in zip([('src/ops/kernel/speculative_round.cuh', 0, 0), ('src/ops/launcher/speculative_round.cu', 0, 0)],before[:2]):
        (temp/name).parent.mkdir(exist_ok=True,parents=True)
        (temp/name).write_bytes(x.encode())
    run(["git","apply",str(here/"packet-baseline.patch")],cwd=temp,check=True)
    alt=[(temp/f).read_text(encoding="utf-8") for f in ['src/ops/kernel/speculative_round.cuh', 'src/ops/launcher/speculative_round.cu']]
body=pre(*before[:4])+frag('stock',*before[:2])+frag('hid8',*alt)
with tempfile.TemporaryDirectory() as work:
    w=Path(work)
    (w/"kernels.cuh").write_bytes(body.encode())
    (w/"main.cu").write_bytes((here/"packet-bench.cu").read_bytes())
    flags=["-std=c++20","-arch=sm_"+arch,"-DNINFERNO_BUILD_ARCH="+arch.removesuffix("a"),"-I"+str(repo/"include"),"-I"+str(repo/"src"),"-I.","--expt-relaxed-constexpr","-O3","-lineinfo","-Xptxas=-v"]
    if (here/"generated").exists():
        flags+=["-I"+str(here/"generated")]
    if arch!="120a":
        flags+=["-DNINFERNO_WITHOUT_NVFP4"]
    run(["nvcc",*flags,"main.cu","-o","run"],cwd=w,stdout=sys.stderr,check=True)
    print("candidate,case,seed,pair,before_us,after_us,oracles,before_first,after_first,before_second,after_second,flip,cold",flush=True)
    run([str(w/"run"),seed,pairs,'hidfuse'],cwd=w,check=True)
