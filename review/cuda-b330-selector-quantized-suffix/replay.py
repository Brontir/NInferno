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
for path,old,new in [('src/ops/candidate_selector/bf16/candidate_selector_path.cu', '048bf42f3e64db4bb1f06df09d0a84b8f1d3c0e1b3aaafa99427f868c40d098e', '19ba54843557aa689cf365d5792ee67570b95284467878cfd7b338b1b7c6ab44')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def frag(t,x):
 h=x[:x.index('} // namespace\n\nvoid candidate_selector_path_launch')].replace('#include "core/device.h"','').replace('namespace {','namespace v'+t+' {',1)
 head=x.index('            selector_',x.index('    const auto launch'))
 i=x.index('if (route == SelectorRoute::Direct)',x.index('    const auto launch'))
 i=x.index('\n',i)
 j=x.index('        } else {',i)
 return h+'''
template<Codec Fixed>
void direct(DeviceArgs args,int batch,cudaStream_t stream){
  constexpr bool Generic=true;
'''+x[i:j]+'''}
void test(DeviceArgs args,int kind,int batch,cudaStream_t stream){
 if(kind==0)direct<Codec::Q8>(args,batch,stream);
 else direct<Codec::GgmlQ40>(args,batch,stream);
}
}
}
'''
body=frag('stock',before[0])+frag('pathq',after[0])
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
    run([str(w/"run"),seed,pairs,'path'],cwd=w,check=True)
