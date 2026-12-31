"""Verify every member hash, the source base and the original launcher in twin.tgz."""
from pathlib import Path
import hashlib,tarfile,sys,re,subprocess
from difflib import unified_diff

BASE='6a3f5211afb4ed2c7f1b57866138cbff82d4e831'
F='src/ops/softmax_attention/dense/causal_cache/fp8/prompt_codec.cuh'
K='src/ops/softmax_attention/dense/causal_cache/k8v4/prompt_codec.cuh'
T='tests/ops/test_fp8_e4m3.cu'
def require(ok,why):
    if not ok:raise ValueError(why)
def contents(path):
    out={}
    with tarfile.open(path,'r:gz') as f:
        for x in f:
            require(x.isfile() and x.name not in out and '..' not in x.name.split('/') and not x.name.startswith('/'),x.name)
            out[x.name]=f.extractfile(x).read()
    manifest=out.pop('files.sha256').decode().splitlines()
    require(sorted(manifest)==sorted([hashlib.sha256(out[n]).hexdigest()+'  '+n for n in out]),path)
    return out
def git(path,f):
    return subprocess.check_output(['git','show',BASE+':'+f],cwd=path)
L='src/ops/softmax_attention/dense/causal_cache/prompt/launch.cuh'
M='src/ops/softmax_attention/dense/causal_cache/prompt/kernel.cuh'
S='src/ops/softmax_attention/dense/causal_cache/prompt/schedule.h'
def main(path):
    expected={}
    allfiles={phase:contents(Path(__file__).parent/'kits'/(phase+'.tgz')) for phase in ('few','workers','dispatch','cross','gate','twin','joint','twin0','joint0')}
    for phase,files in allfiles.items():
        checked=0
        for n,b in files.items():
            if not n.startswith(('include/','src/','tests/')):continue
            if phase in ('few','gate') and n in (M,L):continue
            if phase=='workers' and n in (K,M,S):continue
            if phase in ('cross','joint','joint0') and n==F:continue
            if phase in ('dispatch','cross') and n in (K,M,L):continue
            if n not in expected:expected[n]=git(path,n)
            candidate=phase in ('twin','joint','twin0','joint0') and n in (K,L,M)
            content=(path/n).read_bytes() if candidate else expected[n]
            require(content.replace(b'\r\n',b'\n')==b.replace(b'\r\n',b'\n'),(phase,n))
            checked+=1
        print(phase,checked,'tracked files match')
        if phase not in ('dispatch','cross','twin','joint','twin0','joint0'):continue
        real=expected[L].decode().split('template <class Codec, class G>',1)[1]
        control=files['old_launch.cuh'].decode().split('template <class Codec, class G>',1)[1].replace('void old_launch_causal_prompt(', 'void launch_causal_prompt(')
        require(real==control,'launcher baseline changed')
    print('All original launchers match base')
    a,b=allfiles['dispatch'],allfiles['cross']
    changed={k for k in set(a)|set(b) if a.get(k)!=b.get(k)}
    require(changed=={F,'main.cu','proposal7.md'},changed)
    for f in ('main.cu','run.sh'):require(a[f].replace(b'78533',b'12919')==b[f],f)
    print('Cross adds the Ampere FP8 header and proposal, changing only seed in harness')
    print('Ampere header SHA-256',hashlib.sha256(b[F]).hexdigest())
    require(hashlib.sha256(b[F]).hexdigest()=='fe1db581c3c6d966dbb662b0341f8423f9765b309cfe775412faeb3b97ee4d4c','Ampere header changed')
    a,b=allfiles['twin'],allfiles['joint']
    changed={k for k in set(a)|set(b) if a.get(k)!=b.get(k)}
    require(changed=={F,'main.cu','run.sh','proposal7.md'},changed)
    require(b[F]==allfiles['cross'][F],F)
    for f in ('main.cu','run.sh'):require(a[f].replace(b'27471',b'75617')==b[f],f)
    for name in ('twin','joint'):
        org=allfiles[name]
        upd=allfiles[name+'0']
        require(set(upd)-set(org)=={'confirm.md'},name)
        require(upd['build.sh']==org['build.sh'].replace(b'-rdc=true',b'-rdc=false'),name)
        require(all(v==upd[k] for k,v in org.items() if k!='build.sh'),name)
        print(name+'0: original kit with release -rdc=false and confirmation note')
    print('Joint adds the same Ampere conversion and changes only the seed in the harness')
if __name__=='__main__':main(Path(sys.argv[1]))
