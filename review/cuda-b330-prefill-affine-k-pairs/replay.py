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
for path,old,new in [('src/ops/launcher/embed_gather_generic.cu', 'c65c32abdef72a22a19244a87d35d329021d05131c8873ad9a84b69e0623dda7', '89a910fc2a62c2ef9c46323c877b681827fdad5bcc48d3376111dd99aad59917')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def frag(tag,s):
 s=s.replace('#include "core/device.h" // CUDA_CHECK','')
 s=s[:s.index('} // namespace\n\nvoid embed_gather_generic_launch')]
 s=s.replace('namespace {','namespace v'+tag+' {',1)
 s=s.replace('entry.has_value() &&', 'entry.has_value() && (*entry==WeightCodec::GgmlQ4K||*entry==WeightCodec::GgmlQ5K||*entry==WeightCodec::GgmlQ6K)&&')
 return s+'\n}\n}\n'
header=(repo/'src/ops/kernel/embed_gather_affine.cuh').read_text(encoding="utf-8")
if hashlib.sha256(header.encode()).hexdigest()!='e0d5c28c8003f1b7def696e7e97c210c5eb74c71cacce4bdbff8de2dcc1866a4':
    sys.exit("Use the checkout of this individual proposal")
candidate=after[0].replace('#include "ops/kernel/embed_gather_affine.cuh"',header.replace('#pragma once',''))
body=frag('stock',before[0])+frag('qpair',candidate)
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
    run([str(w/"run"),seed,pairs,'qpair'],cwd=w,check=True)
