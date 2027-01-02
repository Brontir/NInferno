"""Reconstruct the archived test input from a local git object and proposal diffs."""
from pathlib import Path
from subprocess import check_output, run
import hashlib, shutil, sys, tempfile
here = Path(__file__).resolve().parent
repo = Path(sys.argv[1]).resolve()
sha = "db862efbeede8ae8f0748396842a24928414847f"
sources = ("src/ops/kernel/speculative_round.cuh",
           "src/ops/kernel/sampling_device.cuh")
def fetch(f):
    return check_output(["git","show",sha+":"+f],cwd=repo).decode().replace("\r\n","\n")
def ns(s,tag):
 return s.replace('#pragma once','').replace('namespace ninferno::ops {','namespace ninferno::ops::v'+tag+' {')+'\n'
def fragment(n,q,s):
 q=q[:q.index('__global__ void speculative_select_accepted_hidden_kernel')]
 x=(s+q).replace('#include "ops/kernel/sampling_device.cuh"','')
 return ns(x,n)+'}\n'
with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    build = root / "bench"
    build.mkdir()
    mode = sys.argv[2]
    arms = {
        "screen": ("stock","narrow","largefirst","shortcold","scalar","coldcall","coldhint","once"),
        "confirm": ("stock","narrow","once","pairnarrow","paironce"),
        "oracle": ("corrected","merged")
    }[mode]
    for f in ("main.cu","run.sh","files.sha256"):
        (build/f).write_bytes((here/mode/f).read_text(encoding="utf-8").encode())
    orig = root / "stock"
    for f in sources:
        (orig/f).parent.mkdir(exist_ok=True,parents=True)
        (orig/f).write_bytes(fetch(f).encode())
    kernels = ""
    for tag in arms:
        folder = root / ("inputs_"+tag)
        shutil.copytree(orig,folder)
        variant = "paironce" if tag=="merged" else tag
        if tag not in ("stock","corrected"):
            patches=["narrow"]
            diff = variant.removeprefix("pair")
            if diff!="narrow":
                patches.append(diff)
            if variant.startswith("pair"):
                patches.append("direct")
            for key in patches:
                run(["git","apply",str(here/"patches"/(key+".patch"))],cwd=folder,check=True)
        files = [(folder/f).read_text(encoding="utf-8") for f in sources]
        kernels += fragment(tag,*files)
    (build/"kernels.cuh").write_bytes(kernels.encode())
    for line in (build/"files.sha256").read_text().splitlines():
        expected,f = line.split()
        path = build/f
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(fetch(f).encode())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            sys.exit("Unexpected input "+f)
    if len(sys.argv)>3:
        run(["bash","run.sh",*sys.argv[3:]],cwd=build,check=True)
    else:
        print("All build inputs match.")
