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
for path,old,new in [('src/ops/kernel/prepare_masked_block.cuh', '1f48499b7b21acc76973d1e3cf1700c340e334c3a1c80eb80cee416decf2ae04', '201113e5a79129797870d60f5e33a8f0f8e00e56d7730de4f1c141a2f79e019d'), ('src/ops/launcher/prepare_masked_block.cu', '7c32721c6547718ceb4136c9e5108be7cdb4a2e0cae563ae605a22bfeff5b748', '3bf3daca4245683e419b2241a3f4133c5990bb302d97d680c8ebbb9686c8a761'), ('src/ops/kernel/rmsnorm.cuh', 'eac6a8b6d7e1c0f9db4dc308892e609c98e0f78574391042bba4bf2231ce4752', 'eac6a8b6d7e1c0f9db4dc308892e609c98e0f78574391042bba4bf2231ce4752'), ('src/ops/launcher/rmsnorm.cu', '2603ed29bd3315fa2c4bd25ddf02a22775e8f7be76794373995bb89e7d363c0e', '2603ed29bd3315fa2c4bd25ddf02a22775e8f7be76794373995bb89e7d363c0e')]:
    src=check_output(["git","show",stock+":"+path],cwd=repo).decode().replace("\r\n","\n")
    dst=(repo/path).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest()!=old or hashlib.sha256(dst.encode()).hexdigest()!=new:
        sys.exit("Use the checkout of this individual proposal at "+stock)
    before.append(src)
    after.append(dst)
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
def stock(r,l):
 z=l[l.index('constexpr std::int64_t kRmsPrefetchBlocks'):l.index('// A sliced batch')]
 return '''#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <limits>
#include "core/weight.h"
#include "core/tensor.h"
#include "ops/common/math.h"
#define CUDA_CHECK(expr) do{auto error=(expr);if(error!=cudaSuccess){fprintf(stderr,"CUDA failure %s\\n",cudaGetErrorString(error));std::exit(2);}}while(0)
'''+r+'''
namespace ninferno{
DeviceClass facts{};
const DeviceClass& current_device_class(){return facts;}
const DeviceClass* substituted_device_class()noexcept{return nullptr;}
namespace ops::vstock{
constexpr int kMaxGridYZ=65535;
'''+z+'}}\n'
def frag(t,p,l):
 a=l.index('namespace {')
 b=l.rindex('} // namespace')
 return ns(p[:p.rindex('} // namespace')]+l[a:b]+'}\n',t)
body=stock(*before[2:])+frag('stock',*before[:2])+frag('mshort',*after[:2])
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
    run([str(w/"run"),seed,pairs,'masks'],cwd=w,check=True)
