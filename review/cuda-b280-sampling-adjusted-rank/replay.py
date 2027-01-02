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
for path,old,new in [('src/ops/kernel/speculative_round.cuh', '9af6bb92d9c21624763cc9bfb9b66e03641ba212036889b42e1bc962ee41462b', 'be691a7cf362abab7e02d262ab76748e691b02a5ed6e80f72d23f17bbd1bc025'), ('src/ops/kernel/sampling_device.cuh', '595786caed65120488f4b3fc2db6f038db18dc74dff3902060fb4ffad8233e9f', '025f47568a874a88964e6c3468606ad3a97af6e45ef5a2cc77b1b4d473b317dc'), ('src/ops/kernel/sampling.cuh', '3dda0ad9ed94a4572ea20059ef0e87668f96306a6c8f18283c28ff5245823432', '7b039829d77071b683cd99eab60827eeb0fb4b5293cb98837058248681f2bca9')]:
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
body=header('stock',*before)+header('prooflate',*after)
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
