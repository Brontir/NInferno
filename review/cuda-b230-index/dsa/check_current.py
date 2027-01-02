"""Run a CPU-only launch selection check against a local tree or a Git revision."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import tempfile

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("tree",type=Path)
parser.add_argument("--ref",help="Defaults to working tree contents")
args=parser.parse_args()

def get(path):
    if args.ref:
        return sp.check_output(["git","show",args.ref+":src/ops/"+path],cwd=args.tree).decode()
    return (args.tree/"src/ops"/path).read_text(encoding="utf-8")

def part(text,begin,end):
    left=text.index(begin)
    return text[left:text.index(end,left)]

a=get("dsa/dsa.cu")
dispatch=part(a,"            const int per    = kMmaRows / heads;", "            score<<<grid, 128, 0, stream>>>(")
macro=part(get("common/memory.cuh"),"#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800","template <int Bytes>")
test=(root/"route.cpp").read_text(encoding="utf-8")
# The standalone draft and the integration tree differ on a separate short-grid
# heuristic. Check exactly the StagePair flag, independently of that heuristic.
assert "if(expected!=score())" in test and "bool paired=" in test
test=test.replace("if(expected!=score())","if(int(paired)!=score()%10)")
compiler=os.environ.get("CXX","cl" if os.name=="nt" else "g++")
failed=False
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    (d/"route.cpp").write_text(test,encoding="utf-8")
    (d/"host_guard.inl").write_text(macro,encoding="utf-8")
    (d/"fixed.inl").write_text(dispatch,encoding="utf-8")
    for arch in [70,75,80,86,89,120]:
        exe=d/("trial.exe" if os.name=="nt" else "trial")
        if Path(compiler).stem.lower()=="cl":
            cmd=[compiler,"/nologo","/std:c++17","/EHsc","/Fe"+str(exe),"/DNINFERNO_BUILD_ARCH="+str(arch)]
        else:
            cmd=[compiler,"-std=c++17","-o",str(exe),"-DNINFERNO_BUILD_ARCH="+str(arch)]
        sp.run(cmd+["route.cpp"],cwd=d,check=True,stdout=sp.DEVNULL)
        result=sp.run([str(exe)],cwd=d)
        failed|=result.returncode!=0
raise SystemExit(int(failed))
