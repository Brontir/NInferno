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
for path,old,new in [('src/ops/kernel/speculative_round.cuh', '54032e7e50174fcdfcf37645f0c3a7cb85b1798f005bd8051bf9063918313c0c', '271ab558635695659116c591a5f41c216cca85c2ef33ddf2e48e73a515b77555'), ('src/ops/kernel/sampling_device.cuh', 'a14c65a63cd66b9b0c6bbbf7821fcb95e5a9fed083fd8a4e37a84c413ec079c6', 'a14c65a63cd66b9b0c6bbbf7821fcb95e5a9fed083fd8a4e37a84c413ec079c6')]:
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
body=fragment('stock',*before)+fragment('direct',*after)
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
    run([str(w/"run"),seed,pairs,'group'],cwd=w,check=True)
