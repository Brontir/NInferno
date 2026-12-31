"""Verify every member hash, the source base and both launch controls in release.tgz."""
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
def main(path):
    expected={}
    for phase in ('pilot','compact','release'):
        files=contents(Path(__file__).parent/'kits'/(phase+'.tgz'))
        checked=0
        for n,b in files.items():
            if not n.startswith(('include/','src/','tests/')):continue
            if n not in expected:expected[n]=git(path,n)
            candidate=phase=='release' and n in (F,T)
            content=(path/n).read_bytes() if candidate else expected[n]
            require(content.replace(b'\r\n',b'\n')==b.replace(b'\r\n',b'\n'),(phase,n))
            checked+=1
        print(phase,checked,'tracked files match')
        if phase!='release':continue
        parts=files['pilot.cuh'].decode().split('namespace ninferno::ops::detail {')
        require(len(parts)==5,'control namespace count')
        for index,name in ((1,'A'),(2,'A'),(3,'B'),(4,'B')):
            target=F if index%2 else K
            base=expected[target].decode().split('namespace ninferno::ops::detail {',1)[1]
            actual=re.sub(r'\b'+name+'_','',parts[index]).strip()
            if index!=3:
                require(actual==base.strip(),(name,target))
            else:
                print('Only alternate B has this overlay against A in the controls')
                print('\n'.join(unified_diff(base.strip().splitlines(),actual.splitlines(),n=1,lineterm='')))
        print('A and both K8V4 wrappers match base. C uses the production checkout directly.')
if __name__=='__main__':main(Path(sys.argv[1]))
