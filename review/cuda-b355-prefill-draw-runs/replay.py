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
for path,old,new in [('src/ops/kernel/sampling.cuh', 'bf0941a38703628e89449a0bbe37652ba6c90b15fda445bea98cb203da9c2a65', 'bf0941a38703628e89449a0bbe37652ba6c90b15fda445bea98cb203da9c2a65'), ('src/ops/kernel/sampling_device.cuh', '22ae4241b6ffac1e10e761fd9f8ef73bdabab103eac95fb9549ed2c01702a800', '22ae4241b6ffac1e10e761fd9f8ef73bdabab103eac95fb9549ed2c01702a800'), ('src/ops/kernel/token_logprobs.cuh', '40a4d9bfd4c142aff6e7749355ce835cac690c7cd9c631aba2f9d938a703b2b1', '40a4d9bfd4c142aff6e7749355ce835cac690c7cd9c631aba2f9d938a703b2b1'), ('include/ninferno/ops/sampling.h', 'f7f58c4253303244857fa7ee767d66a53ef72a7a8241bad3b1860c4df66bd170', '8d87121945a63cf5c7f27eaf22e08e89f0c1335d17726e88314fa2afb78e8485')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
files=['src/ops/kernel/sampling.cuh', 'src/ops/kernel/sampling_device.cuh', 'src/ops/kernel/token_logprobs.cuh', 'include/ninferno/ops/sampling.h']
for arr in (before,after):
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        for f,value in zip(files,arr):
            (root/f).parent.mkdir(parents=True,exist_ok=True)
            (root/f).write_bytes(value.encode())
        run(['git','-c','core.autocrlf=false','apply',str(here/"pending.patch")],cwd=root,check=True)
        arr[:]=[(root/f).read_text(encoding="utf-8") for f in files]
def frag(a,s,f,h):
 win=h[h.index('struct TokenLogprobWindow'):h.index('void token_logprobs',h.index('struct TokenLogprobWindow'))]
 return '#include "ninferno/ops/sampling.h"\nnamespace ninferno::ops {\n'+win+'}\n'+(s+a+f).replace('#pragma once','').replace('#include "ops/kernel/sampling_device.cuh"','')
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
    run([str(w/"run"),seed,pairs,'joint'],cwd=w,check=True)
