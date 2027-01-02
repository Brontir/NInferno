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
for path,old,new in [('src/ops/kernel/speculative_round.cuh', '54032e7e50174fcdfcf37645f0c3a7cb85b1798f005bd8051bf9063918313c0c', '09095c67e5f86676a5bd5da3a0278170249ccd366d82f7e11173835904bb9187'), ('src/ops/kernel/sampling_device.cuh', 'a14c65a63cd66b9b0c6bbbf7821fcb95e5a9fed083fd8a4e37a84c413ec079c6', 'c5fd9b6365ac1e871feecb9753691c8db5b4ede00884272cccd4d2e5feb29f6f'), ('src/ops/kernel/sampling.cuh', '292d39e1d59bece47d59e9a58bcdaf7d76feda4e3f019f7410745751f9e93cc2', '1600db482057fa1e4f088fca39fba1fc5a44de645aaf3b5ad8e7dc8cefd8d66d')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
def fragment(n,q,s):
 q=q[:q.index('__global__ void speculative_select_accepted_hidden_kernel')]
 x=(s+q).replace('#include "ops/kernel/sampling_device.cuh"','')
 return ns(x,n)+'}\n'
def header(tag,q,s,a):
 x=a[a.index('__launch_bounds__(kSamplerBlock)',a.index('void sample_row_kernel(')):]
 x=x[:x.index('// One warp combines')]
 return fragment(tag,q,s)+ns(a[:a.index('namespace ninferno::ops {')].replace('#include "ops/kernel/sampling_device.cuh"','')+'namespace ninferno::ops {\n'+x+'}\n',tag)
body=header('stock',*before)+header('blank',*after)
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
    for variant in ('mask-normal','mask-spec'):
        run([str(w/"run"),seed,pairs,variant],cwd=w,check=True)
