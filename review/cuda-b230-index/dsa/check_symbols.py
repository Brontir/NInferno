from pathlib import Path
import tempfile, subprocess as sp, shutil,sys,os,re,csv
root=Path(__file__).resolve().parent
def check(d,arch,negative):
    obj=Path(d)/("probe.obj" if os.name=="nt" else "probe.o")
    flags=["-DNEGATIVE"] if negative else []
    cmd=["nvcc","-std=c++20","-arch=sm_"+str(arch),"-O3","-I"+str(root),"--expt-relaxed-constexpr","-DNINFERNO_BUILD_ARCH="+str(arch),"-c",str(root/"dispatch.cu"),"-o",str(obj)]
    sp.run(cmd+flags,check=True,cwd=d,stdout=sp.DEVNULL)
    listing=sp.check_output(["cuobjdump","-symbols",str(obj)],cwd=d,text=True)
    symbols=set(re.findall(r"STO_ENTRY\s+\S*score_mma_kernelILi(\d+)ELi(\d+)ELi(\d+)ELb([01])E",listing))
    assert symbols,"no score symbols found"
    changed={(int(h),int(r),int(t)) for h,r,t,p in symbols if p=="1"}
    assert changed==({(4,1,8),(4,2,8),(8,1,8)} if arch>=80 else set())
    return len(symbols),len(changed)
writer=csv.writer(sys.stdout,lineterminator="\n")
writer.writerow(("arch","guard","all_score_entries","paired_entries"))
with tempfile.TemporaryDirectory() as d:
    for arch in [70,75,86]:
        for negative in [True,False]:
            count,paired=check(d,arch,negative)
            writer.writerow((arch,"before" if negative else "fixed",count,paired))
