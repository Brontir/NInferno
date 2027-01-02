from pathlib import Path
import tempfile, subprocess as sp, shutil,sys,os,re,csv
root=Path(__file__).resolve().parent
cxx=os.environ.get('CXX','cl' if os.name=='nt' else 'g++')
def test(d,arch,negative):
    exe=Path(d)/('trial.exe' if os.name=='nt' else 'trial')
    defs=['NINFERNO_BUILD_ARCH='+str(arch)]+(['NEGATIVE'] if negative else [])
    if Path(cxx).stem.lower()=='cl':
        cmd=[cxx,'/nologo','/std:c++17','/EHsc','/Fe'+str(exe)]+['/D'+x for x in defs]
    else:
        cmd=[cxx,'-std=c++17','-o',str(exe)]+['-D'+x for x in defs]
    sp.run(cmd+[str(root/'route.cpp')],check=True,cwd=d,stdout=sp.DEVNULL)
    p=sp.run([str(exe)],cwd=d,stdout=sp.PIPE,text=True)
    match=re.fullmatch(r'SM(\d+) host cases=(\d+) wrong=(\d+)',p.stdout.strip())
    assert match and int(match.group(1))==arch and int(match.group(2))==7920
    count=int(match.group(3))
    assert count==(1760 if arch<80 and negative else 0)
    assert p.returncode==int(bool(count))
    return count
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(('arch','cases','before_wrong','fixed_wrong'))
with tempfile.TemporaryDirectory() as d:
    for arch in [70,75,80,86,89,120]:
        writer.writerow((arch,7920,test(d,arch,True),test(d,arch,False)))
