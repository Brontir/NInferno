"""Install the pinned NVIDIA x86_64 CUDA compiler inside this temporary test directory."""
import concurrent.futures,hashlib,io,json,sys,time,urllib.request,zipfile
from pathlib import Path
pins=json.loads(Path('pins.json').read_text())
def fetch(pin):
    url,size,digest=pin
    assert url.startswith('https://files.pythonhosted.org/') and url.endswith('.whl')
    for i in range(3):
        try:
            with urllib.request.urlopen(url,timeout=60)as fd:data=fd.read(size+1)
            if len(data)!=size or hashlib.sha256(data).hexdigest()!=digest:
                raise ValueError('wheel verification failed')
            return data
        except Exception:
            if i>=2:raise
            time.sleep(i+1)
root=Path('toolchain').resolve()
with concurrent.futures.ThreadPoolExecutor(4)as pool:
    for pin,data in zip(pins,pool.map(fetch,pins)):
        print('verified',pin[0].split('/')[-1],pin[2],flush=True)
        with zipfile.ZipFile(io.BytesIO(data))as a:
            for i in a.infolist():
                if i.is_dir() or not i.filename.startswith('nvidia/cu13/'):continue
                dst=(root/i.filename).resolve()
                if root not in dst.parents:raise ValueError('invalid path')
                dst.parent.mkdir(parents=True,exist_ok=True)
                dst.write_bytes(a.read(i))
                if '/bin/' in i.filename:dst.chmod(0o755)
base=root/'nvidia/cu13'
if not (base/'lib64').exists():(base/'lib64').symlink_to('lib')
(base/'targets').mkdir(exist_ok=True)
if not (base/'targets/x86_64-linux').exists():(base/'targets/x86_64-linux').symlink_to('..')
