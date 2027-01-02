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
for path,old,new in [('src/ops/launcher/draft_choices.cu', 'aa9bab1c1ca60084ba7670c7efae127a27ed3d4696b156668bdaba366123aa0f', '10c2bd1a4c7b0c223c148e90fb460b0b35c57d6daa9de1480c505856020980a3')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def header(tag,z):
 z=z[:z.index('// One thread for the few rows')].replace('#include "core/device.h" // CUDA_CHECK','')
 return z.replace('namespace {','namespace v'+tag+' {',1)+'}\n}\n'
body=header('stock',before[0])+header('dslot',after[0])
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
    run([str(w/"run"),seed,pairs,'draft'],cwd=w,check=True)
