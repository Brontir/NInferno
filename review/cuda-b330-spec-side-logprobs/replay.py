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
for path,old,new in [('src/ops/kernel/token_logprobs.cuh', '3f543b568e4620e47be997d310a94bf6a9342540c15d130db154197f588b815e', 'c884bdd4134ff45e825c5492421bf0a2845691809c00ae3c718d45e2b2ea7e3a'), ('include/ninferno/ops/sampling.h', 'f7f58c4253303244857fa7ee767d66a53ef72a7a8241bad3b1860c4df66bd170', '6fa929d391d1381a7010f93617b9e7704149c32c8398010df8b51a933f9604c8')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
files=['src/ops/kernel/token_logprobs.cuh', 'include/ninferno/ops/sampling.h']
for arr in (before,after):
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        for f,value in zip(files,arr):
            (root/f).parent.mkdir(parents=True,exist_ok=True)
            (root/f).write_bytes(value.encode())
        run(['git','-c','core.autocrlf=false','apply',str(here/"pending.patch")],cwd=root,check=True)
        arr[:]=[(root/f).read_text(encoding="utf-8") for f in files]
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
body=ns(before[0],'stock')+ns(after[0],'logside')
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
    run([str(w/"run"),seed,pairs,'verify'],cwd=w,check=True)
