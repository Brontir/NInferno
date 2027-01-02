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
for path,old,new in [('src/ops/launcher/embed_gather_generic.cu', 'c65c32abdef72a22a19244a87d35d329021d05131c8873ad9a84b69e0623dda7', '83aeddc0ae0d565cf5103e9d919f3699772ceb86bd41f2b6d53324fe2cc08a1b')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def fragiq(tag,s):
 s=s.replace('#include "core/device.h" // CUDA_CHECK','')
 s=s[:s.index('} // namespace\n\nvoid embed_gather_generic_launch')]
 s=s.replace('namespace {','namespace v'+tag+' {',1)
 s=s.replace('entry.has_value() &&', 'entry.has_value() && (*entry==WeightCodec::GgmlIq1S||*entry==WeightCodec::GgmlIq1M)&&')
 return s+'\n}\n}\n'
header=(repo/'src/ops/kernel/embed_gather_iq1.cuh').read_text(encoding="utf-8")
if hashlib.sha256(header.encode()).hexdigest()!='8fc97c78367e0662543cc038623cdb6270c14e8bc751b1b3076ad9e9a202415b':
    sys.exit("Use the checkout of this individual proposal")
candidate=after[0].replace('#include "ops/kernel/embed_gather_iq1.cuh"',header.replace('#pragma once',''))
body=fragiq('stock',before[0])+fragiq('iqonebf',candidate)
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
    run([str(w/"run"),seed,pairs,'iqonebf'],cwd=w,check=True)
