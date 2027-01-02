from pathlib import Path
import subprocess as sp
import sys
root=Path(__file__).resolve().parent
repo=Path(sys.argv[1])
source="f727625b8b99820d143bda40d305f339113966ba"
old="9078b3d89dbbc09bfcce22fffc558efc596bc960"
def get(path,ref=source):
    return sp.check_output(["git","show",ref+":src/"+path],cwd=repo).decode()
def cut(s,a,b):
    start=s.index(a)
    return s[start:s.index(b,start)]
def part(path,s):
    if (root/path).read_text(encoding="utf-8")!=s:
        raise ValueError(f"{path} differs from its source")
    print("ok",path)
for f in ["core/arch_family.cuh","ops/common/warp.cuh","ops/common/memory.cuh","ops/common/mma.cuh"]:
    part(f,get(f))
part("host_guard.inl",cut(get("ops/common/memory.cuh"),"#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800","template <int Bytes>"))
for path,ref in [("before.inl",old),("fixed.inl",source)]:
    part(path,cut(get("ops/dsa/dsa.cu",ref),"            const int per    = kMmaRows / heads;", "            score<<<grid, 128, 0, stream>>>("))
a=get("ops/dsa/dsa.cu")
s=cut(get("ops/softmax_attention/gemma4/kv_address.h"),"inline constexpr int kGemma4PageTokensLog2","// The shape facts")
s+="\nconstexpr int kDim=128;\n"+cut(a,"__device__ __forceinline__ const __nv_bfloat16*\nrow_at(","// ---- keys")
s+=cut(a,"constexpr int kMmaRows","// One warp: the digit")
part("kernels.cuh",s)
