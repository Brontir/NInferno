"""Extract only the relevant device bodies at the frozen base and proposed head."""
from pathlib import Path
from subprocess import check_output, run
import sys
import hashlib
import tempfile

base, source, tag, sha, sha_stock, group, rdc = ('4f786813b44c4d2a890b03721daef0129a9a54c7', 'src/ops/kernel/argmax.cuh', 'stretch2', 'b42580fcf23cdd2bdbae166e8601fd01ddac0d28e8fe736f1ae41a2f965d52c1', '722976550878165e22bc365e279de9a7f151e6c2995a3b1a2af693571325d2e5', 'arg', False)
cwd = Path(__file__).resolve().parent
repo = Path(sys.argv[1]).resolve()
arch, seed, trials = sys.argv[2:5]
if not arch.removesuffix('a').isdigit():
    sys.exit("Expected an architecture such as 86, 89 or 120a")
old = check_output(["git","show",base+":"+source],cwd=repo).decode().replace("\r\n","\n")
new = (repo/source).read_text(encoding="utf-8")
for digest, data in [(sha_stock, old), (sha, new)]:
    if hashlib.sha256(data.encode()).hexdigest()!=digest:
        sys.exit("Use the checkout of this individual proposal against "+base)

def extract_arg(s,route,ns):
 head=s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::'+ns+' {')
 route=route[route.index('        const dim3 grid'):route.index('        CUDA_CHECK(cudaGetLastError());\n    });')]
 route=route[:route.index('        const auto* src')] + route[route.index('        // Fewer warps'):]
 return head+'''
#include "ops/common/math.h"
namespace ninferno::ops::'''+ns+''' {
void sliced(const __nv_bfloat16* src,int *dst,int valid_rows,int physical_rows,int token_count,cudaStream_t stream) {
    const int tiled_blocks=div_up(valid_rows,kArgmaxBlock);
'''+route+'\n}\n}\n'
launcher='src/ops/launcher/argmax.cu'
old_launcher=check_output(['git','show',base+':'+launcher],cwd=repo).decode().replace('\r\n','\n')
new_launcher=(repo/launcher).read_text(encoding="utf-8")
if hashlib.sha256(new_launcher.encode()).hexdigest()!='f71bfb4f9e7a5ac1547325cb92013ebc183e52aca99d981d6bdb30488c6f9dcf':
    sys.exit('Launcher does not match the proposal')
header=extract_arg(old,old_launcher,'vstock')+extract_arg(new,new_launcher,'vstretch')
with tempfile.TemporaryDirectory() as work:
    w=Path(work)
    (w/"kernels.cuh").write_text(header,encoding="utf-8")
    (w/"main.cu").write_bytes((cwd/"harness.cu").read_bytes())
    flags = ["-std=c++20","-arch=sm_"+arch,"-DNINFERNO_BUILD_ARCH="+arch.removesuffix("a"),
             "-I"+str(repo/"include"),"-I"+str(repo/"src"),"-I.",
             "--expt-relaxed-constexpr","-O3","-lineinfo","-Xptxas=-v"]
    if arch!="120a":
        flags+=["-DNINFERNO_WITHOUT_NVFP4"]
        if rdc:
            flags+=["-rdc=true"]
    run(["nvcc",*flags,"main.cu","-o","run"],cwd=w,stdout=sys.stderr,check=True)
    run([str(w/"run"),seed,trials,group],cwd=w,check=True)
