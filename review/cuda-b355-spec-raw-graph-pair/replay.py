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
for path,old,new in [('src/ops/kernel/speculative_round.cuh', '6e2a851f2f5d4660f28ce98453873623e6ac3d30bb9b2e034eaf970a5bf1d432', '6e2a851f2f5d4660f28ce98453873623e6ac3d30bb9b2e034eaf970a5bf1d432'), ('src/ops/kernel/sampling_device.cuh', '22ae4241b6ffac1e10e761fd9f8ef73bdabab103eac95fb9549ed2c01702a800', '22ae4241b6ffac1e10e761fd9f8ef73bdabab103eac95fb9549ed2c01702a800')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
files=['src/ops/kernel/speculative_round.cuh', 'src/ops/kernel/sampling_device.cuh']
for arr in (before,after):
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        for f,value in zip(files,arr):
            (root/f).parent.mkdir(parents=True,exist_ok=True)
            (root/f).write_bytes(value.encode())
        run(['git','-c','core.autocrlf=false','apply',str(here/"pending.patch")],cwd=root,check=True)
        arr[:]=[(root/f).read_text(encoding="utf-8") for f in files]
def frag(q,s):
 q=q[:q.index('template <class Element>',q.index('speculative_sampling_group_finalize_kernel('))]
 return (s+q).replace('#include "ops/kernel/sampling_device.cuh"','').replace('#pragma once','')+'}\n'
body=frag(*before)
assert body==frag(*after)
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
    run([str(w/"run"),seed,pairs,'trim'],cwd=w,check=True)
