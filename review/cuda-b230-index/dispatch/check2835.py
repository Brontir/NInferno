"""Compare non-sparse group code with PR #2835 in the same standalone harness."""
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

import os
import re
head="ba9aa862e0e649d115235dff274366ed8ad2e86e"
def disassemble(build):
    flags=["-std=c++20","-arch=sm_120a","-DNINFERNO_BUILD_ARCH=120","-cubin",
           "-Iinclude","-Isrc","-I.","--expt-relaxed-constexpr","-O3","-lineinfo"]
    if os.name=="nt":
        flags.append("-Xcompiler=/Zc:preprocessor,/utf-8")
    run(["nvcc",*flags,"main.cu","-o","compare.cubin"],cwd=build,check=True)
    text=check_output(["cuobjdump","-sass","compare.cubin"],cwd=build).decode()
    table={}
    for chunk in text.split("Function : ")[1:]:
        fn=chunk.splitlines()[0]
        if "group_finalize_kernel" not in fn or "vpair" not in fn:
            continue
        name="paironce" if "vpaironce" in fn else "pairnarrow"
        block="1024" if "ILb0ELb0E" in fn else "512"
        words=re.findall(r"/\* (0x[0-9a-f]+) \*/",chunk)
        assert len(words)>100 and len(words)%2==0
        code=b"".join(int(x,16).to_bytes(8,"little") for x in words)
        table[name,block]=(len(code)//16,hashlib.sha256(code).hexdigest())
    assert len(table)==4
    return table
with tempfile.TemporaryDirectory() as work:
    root=Path(work)
    build=root/"bench"
    build.mkdir()
    mode="confirm"
    arms=("stock","narrow","once","pairnarrow","paironce")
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
    alternate=root/"aggregate"
    shutil.copytree(build,alternate)
    for line in (build/"files.sha256").read_text().splitlines():
        expected,f=line.split()
        if "/" in f:
            src=check_output(["git","show",head+":"+f],cwd=repo).decode().replace("\r\n","\n")
            assert hashlib.sha256(src.encode()).hexdigest()==expected
    kernels=""
    for tag in arms:
        folder=root/("inputs_"+tag)
        before=[(folder/f).read_text(encoding="utf-8") for f in sources]
        if tag.startswith("pair"):
            for f in sources:
                src=check_output(["git","show",head+":"+f],cwd=repo).decode().replace("\r\n","\n")
                (folder/f).write_bytes(src.encode())
            if tag=="paironce":
                patch=here/"pr2835.patch"
                if not patch.exists():
                    patch=here/"patches"/"once.patch"
                run(["git","apply",str(patch)],cwd=folder,check=True)
        files=[(folder/f).read_text(encoding="utf-8") for f in sources]
        def excerpt(q):
            a=q.index("// Four warps each collapse eight lists")
            b=q.index("__global__ void speculative_select_accepted_hidden_kernel")
            return q[a:b]
        if tag.startswith("pair"):
            assert excerpt(before[0])==excerpt(files[0])
        kernels+=fragment(tag,*files)
    (alternate/"kernels.cuh").write_bytes(kernels.encode())
    print("Both group source excerpts match.")
    if "--compile" in sys.argv[2:]:
        a=disassemble(build)
        b=disassemble(alternate)
        for key in sorted(a):
            print(*key,*a[key],a[key]==b[key])
        assert a==b
