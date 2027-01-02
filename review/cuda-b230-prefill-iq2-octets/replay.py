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
for path,old,new in [('src/ops/launcher/embed_gather_generic.cu', '770492085613665e0f2cdcb5b261f482900b94bada43d938412d005967d8c6b7', 'c65c32abdef72a22a19244a87d35d329021d05131c8873ad9a84b69e0623dda7')]:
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
 # No unrelated codec instantiations in the isolated comparison.
 s=s.replace('entry.has_value() &&', 'entry.has_value() && (*entry==WeightCodec::GgmlQ2K||*entry==WeightCodec::GgmlQ3K||*entry==WeightCodec::GgmlQ4K||*entry==WeightCodec::GgmlQ5K||*entry==WeightCodec::GgmlQ6K||*entry==WeightCodec::GgmlIq2Xxs||*entry==WeightCodec::GgmlIq2Xs||*entry==WeightCodec::GgmlIq2S)&&')
 return s+'\n}\n}\n'
body=frag('stock',*before)+frag('iqsign64',*after)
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
    run([str(w/"run"),seed,pairs,'iqsign64'],cwd=w,check=True)
