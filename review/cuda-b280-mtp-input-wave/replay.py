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
for path,old,new in [('src/ops/kernel/mtp_pack.cuh', 'd48c2cb899bbe070c8a538dda8f919fad6cf78e05a72865a5b8f5e7bd196b478', '4b592f143e2bd7af097226c9ce6baa19b122039a51eaedb5facb122c91bc404c'), ('src/ops/launcher/mtp_pack.cu', '68bbea2b350ffa30ebef181afb297a2c305561cbee7860abdcac70340d4e5936', '3167d64f89124153ccdcfcf0c4fbbb629ecc8d23512c09772cae1f09fd095894')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
def frag(tag,p,l):
 a=p.index('// Even blocks')
 b=p.index('__global__ void mtp_pack_fc_input_kernel')
 x=p[:p.index('// Keep the rounded')]+p[a:b]
 i=l.index('void mtp_norm_pack_launch(')
 j=l.index('void mtp_pack_fc_input_launch(')
 return ns(x+'''struct Tensor{void* data;int ne[2];};\n'''+l[i:j].replace('CUDA_CHECK(cudaGetLastError());','')+'}\n',tag)
def frag2(tag,p,l):
 return frag(tag,p,l).replace('struct Tensor{','struct Device{int wave()const{return capacity;};int capacity;};Device facts{};Device device_class(){return facts;}struct Tensor{')
body=frag2('stock',*before)+frag2('mtpower',*after)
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
    run([str(w/"run"),seed,pairs,'mtpwave'],cwd=w,check=True)
