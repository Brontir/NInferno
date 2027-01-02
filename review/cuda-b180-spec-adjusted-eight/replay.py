"""Extract only the relevant device bodies at the frozen base and proposed head."""
from pathlib import Path
from subprocess import check_output, run
import sys
import hashlib
import tempfile

base, source, tag, sha, sha_stock, group, rdc = ('4f786813b44c4d2a890b03721daef0129a9a54c7', 'src/ops/kernel/sampling_device.cuh', 'eightnet', '42651c81b7a5d16685f6ae4b2d987fa2852e74df4096877793495d15f0bef7da', 'a14c65a63cd66b9b0c6bbbf7821fcb95e5a9fed083fd8a4e37a84c413ec079c6', 'rare', False)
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

def extract(name, code):
    if tag in ['pref','eightnet','shortid','shortid2','lastlists']:
        verifier="src/ops/kernel/speculative_round.cuh"
        if name=="vstock" or tag in ["pref","eightnet"]:
            q=check_output(["git","show",base+":"+verifier],cwd=repo).decode().replace("\r\n","\n")
        else:
            q=(repo/verifier).read_text(encoding="utf-8")
            if hashlib.sha256(q.encode()).hexdigest()!="54032e7e50174fcdfcf37645f0c3a7cb85b1798f005bd8051bf9063918313c0c":
                sys.exit("Verifier does not match the proposal")
        q=q[:q.index("__global__ void speculative_select_accepted_hidden_kernel")]
        x=(code+q).replace('#include "ops/kernel/sampling_device.cuh"','')
        return x.replace("#pragma once","").replace("namespace ninferno::ops {",
                                               "namespace ninferno::ops::"+name+" {")+"\n}\n"
    if tag=="ban":
        x=code[:code.index("} // namespace\n")].replace('#include "core/device.h"','')
        return x.replace("namespace {","namespace "+name+" {")+"\n}\n}\n"
    if tag in ["scatter4b","vis21","target","oneexp","cert","brief","ribbon"]:
        return code.replace("#pragma once","").replace("namespace ninferno::ops {",
                                               "namespace ninferno::ops::"+name+" {")+"\n"
    if tag=="shorttile":
        kernel=(repo/"src/ops/kernel/sampling.cuh").read_text(encoding="utf-8")
        kernel=kernel[:kernel.index("__launch_bounds__(kSamplerBlock)")]+kernel[kernel.index("__launch_bounds__(kSamplerBlock)",kernel.index("void sample_row_kernel(")):]
        kernel=kernel.replace('#include "ops/kernel/sampling_device.cuh"','')
        return (code+kernel).replace("#pragma once","").replace("namespace ninferno::ops {",
                                               "namespace ninferno::ops::"+name+" {")+"\n"
    if tag in ("sideprefix","publish","warpaccept","fullcdf"):
        x=code[:code.index("__global__ void speculative_select_accepted_hidden_kernel")]
        return x.replace("#pragma once","").replace("namespace ninferno::ops {",
                                               "namespace ninferno::ops::"+name+" {")+"\n}\n"
    start="namespace ninferno::ops::detail {"
    end={"bar":"// ---- the rows that reach",
         "forced":"template <class Decoder, int WK>\nvoid launch_rows",
         "draft":"// One thread for the few rows"}.get(tag, "} // namespace\n")
    x=code[code.index(start):code.index(end)]
    x=x.replace("namespace {","namespace "+name+" {",1)
    if tag=="bar":
        x=x[:x.index("// ---- the copy")]+x[x.index("// ---- the bar"):]
    if tag in ["path","staged"]:
        x=x[:x.index("// A candidate")]+x[x.index("__global__ __launch_bounds__(32)"):]
    return x+"\n}\n}\n"

ns0, ns1 = {"draft":("vdraft0","vdraft1"), "stripe":("vstripe0","vstripe1"),
            "path":("vwalk0","vwalk1"), "staged":("vwalk0","vwalk1"),
            "vis21":("vstock","vvis"),"scatter4b":("vstock","vscatterload"),"target":("vold","vtarget")}.get(tag, ("vstock","v"+tag))
pre = "" if tag in ["ban","pref","eightnet","shortid","shortid2","lastlists","sideprefix","publish","warpaccept","fullcdf","shorttile","scatter4b","vis21","target","oneexp","cert","brief","ribbon"] else old.split("namespace ninferno::ops::detail {")[0]
header=pre+extract(ns0,old)+extract(ns1,new)
if tag=="bar":
    marker="    const auto* head = reinterpret_cast<const __nv_bfloat16*>(a.head.codes);"
    for name,src in [("vproof0",old),("vproof",new)]:
        header+=extract(name,src.replace(marker,"    if (tid < cap) a.kept[column * 64 + tid] = seeds[tid];\n"+marker))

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
