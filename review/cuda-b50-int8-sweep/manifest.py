"""Check the entry manifests and production linkage flags of both guard kits."""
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
