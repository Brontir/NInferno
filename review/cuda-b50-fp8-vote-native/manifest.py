"""Check source manifests and equivalence to the original relocatable-code release kit."""
from pathlib import Path
import tarfile,sys,hashlib
def read(path):
    with tarfile.open(path) as a:
        files={}
        for m in a:
            if not m.isfile() or m.name in files or '..' in m.name.split('/') or m.name.startswith('/'):raise ValueError(m.name)
            files[m.name]=a.extractfile(m).read()
    manifest=files.pop('files.sha256').decode().splitlines()
    actual=[hashlib.sha256(v).hexdigest()+'  '+n for n,v in files.items()]
    if sorted(actual)!=sorted(manifest):raise ValueError(path.name)
    return files
for p in sorted((Path(__file__).parent/'kits').glob('*.tgz')):
    d=read(p)
    if d['build.sh'].count(b'-rdc=false')!=1:raise RuntimeError('wrong linkage')
    print(p.name,len(d),'entries verified',hashlib.sha256(p.read_bytes()).hexdigest())
    if sys.argv[1:]:
        old=Path(sys.argv[1])/p.name
        before=read(old)
        before['build.sh']=before['build.sh'].replace(b'-rdc=true',b'-rdc=false')
        if before!=d:raise RuntimeError('other differences vs '+str(old))
        print('Only -rdc=false and manifest changed')
