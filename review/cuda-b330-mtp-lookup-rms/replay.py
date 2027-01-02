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
for path,old,new in [('src/ops/kernel/embed_gather.cuh', '9bba209281e758c84705b395ba2a6c4864f6549c736706e2f31e0b9eaeae24f6', '9bba209281e758c84705b395ba2a6c4864f6549c736706e2f31e0b9eaeae24f6'), ('src/ops/launcher/embed_gather.cu', '2e6590b1e2504bff5cd2f6272be0ed829d798ce09b44c120cdaf885e6cedf1c9', '698d0f3cdee888d21fdf992c0e3d55b1f3cedc7a1c8c092ace0620c3d0d69d3e'), ('src/ops/kernel/mtp_pack.cuh', 'd48c2cb899bbe070c8a538dda8f919fad6cf78e05a72865a5b8f5e7bd196b478', 'd48c2cb899bbe070c8a538dda8f919fad6cf78e05a72865a5b8f5e7bd196b478'), ('src/ops/launcher/mtp_pack.cu', '68bbea2b350ffa30ebef181afb297a2c305561cbee7860abdcac70340d4e5936', '68bbea2b350ffa30ebef181afb297a2c305561cbee7860abdcac70340d4e5936'), ('src/ops/kernel/embed_norm_concat.cuh', '151f59ef8cf00f6e5be6f05f5905beb9e1c9e6d34068d694b0bd3498295feea2', '0f779d02e5e298735aa4bcf29c60c482f31ae88c83c05810b3ff2e752fc07fa0')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
files=['src/ops/kernel/embed_gather.cuh', 'src/ops/launcher/embed_gather.cu', 'src/ops/kernel/mtp_pack.cuh', 'src/ops/launcher/mtp_pack.cu', 'src/ops/kernel/embed_norm_concat.cuh']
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
def header(u,v,p,l):
 v=v.replace('#include "ops/kernel/embed_gather.cuh"','')
 v=v.replace('#include "core/device.h" // CUDA_CHECK','')
 v=v.replace('namespace ninferno::ops::detail {','namespace ninferno::ops::vstock {\nusing detail::Q8EmbedRoute;')
 x=ns(u,'stock')+v.replace('embed_gather_q8_2048_launch(ids,','vstock::embed_gather_q8_2048_launch(ids,')+'\n'
 a=p.index('// Even blocks')
 b=p.index('__global__ void mtp_pack_fc_input_kernel')
 y=p[:p.index('// Keep the rounded')]+p[a:b]
 i=l.index('void mtp_norm_pack_launch(')
 j=l.index('void mtp_pack_fc_input_launch(')
 return x+ns(y+'''struct Device{int wave()const{return capacity;};int capacity;};Device facts{};Device device_class(){return facts;}
'''+l[i:j].replace('CUDA_CHECK(cudaGetLastError());','')+'}\n','stock')
def cand2(t,p,v):
 v=v[v.index('void embed_norm_concat_launch('):v.index('    CUDA_CHECK',v.index('void embed_norm_concat_launch('))]+'}\n'
 return ns(p+'namespace ninferno::ops {\n'+v+'}\n',t)
body='#include <cstdio>\n#include <cstdlib>\n#define CUDA_CHECK(expr) do{auto error=(expr);if(error!=cudaSuccess){fprintf(stderr,"CUDA failure %s\\n",cudaGetErrorString(error));std::exit(2);}}while(0)\n\n\n\n\n\n\n\n\n'+header(*before[:4])+cand2('mtlook',after[4],after[1])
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
    run([str(w/"run"),seed,pairs,'mtlook'],cwd=w,check=True)
