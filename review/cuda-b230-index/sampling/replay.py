"""Reconstruct the archived test input from a local git object and two proposal diffs."""
from pathlib import Path
from subprocess import check_output, run
import hashlib, shutil, sys, tempfile
here = Path(__file__).resolve().parent
repo = Path(sys.argv[1]).resolve()
sha = "db862efbeede8ae8f0748396842a24928414847f"
sources = ("src/ops/kernel/speculative_round.cuh",
           "src/ops/kernel/sampling_device.cuh",
           "src/ops/kernel/sampling.cuh")
def fetch(f):
    return check_output(["git","show",sha+":"+f],cwd=repo).decode().replace("\r\n","\n")
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
def fragment(n,q,s):
 q=q[:q.index('__global__ void speculative_select_accepted_hidden_kernel')]
 x=(s+q).replace('#include "ops/kernel/sampling_device.cuh"','')
 return ns(x,n)+'}\n'
def header(tag,q,s,a):
 x=a[a.index('__launch_bounds__(kSamplerBlock)',a.index('void sample_row_kernel(')):]
 x=x[:x.index('// One warp combines')]
 return fragment(tag,q,s)+ns(a[:a.index('namespace ninferno::ops {')].replace('#include "ops/kernel/sampling_device.cuh"','')+'namespace ninferno::ops {\n'+x+'}\n',tag)

with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    build = root / "bench"
    build.mkdir()
    for f in ("main.cu","run.sh","files.sha256"):
        (build/f).write_bytes((here/f).read_text(encoding="utf-8").encode())
    orig = root / "stock"
    for f in sources:
        (orig/f).parent.mkdir(exist_ok=True,parents=True)
        (orig/f).write_bytes(fetch(f).encode())
    for tag in ("blank","maskall"):
        shutil.copytree(orig,root/tag)
        run(["git","apply",str(here/(tag+".patch"))],cwd=root/tag,check=True)
        for f in sources:
            path = root/tag/f
            path.write_bytes(path.read_text(encoding="utf-8").encode())
    joined = root / "maskjoin"
    for f in sources:
        (joined/f).parent.mkdir(exist_ok=True,parents=True)
        merged = check_output(["git","merge-file","-p",str(root/"blank"/f),
                                str(orig/f),str(root/"maskall"/f)],cwd=root)
        (joined/f).write_bytes(merged)
    kernels = ""
    for tag in ("stock","blank","maskall","maskjoin"):
        files = [(root/tag/f).read_text(encoding="utf-8") for f in sources]
        kernels += header(tag,*files)
    (build/"kernels.cuh").write_bytes(kernels.encode())
    for line in (build/"files.sha256").read_text().splitlines():
        expected,f = line.split()
        path = build/f
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(fetch(f).encode())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            sys.exit("Unexpected input "+f)
    if len(sys.argv)>2:
        run(["bash","run.sh",*sys.argv[2:]],cwd=build,check=True)
    else:
        print("All build inputs match.")
