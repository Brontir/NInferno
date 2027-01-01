from pathlib import Path
import tempfile,sys,tarfile,shutil,subprocess
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as scratch:
    d=Path(scratch).resolve()
    for path in root.glob('*.tgz'):
        if path.name!='reports.tgz':
            shutil.copyfile(path,d/path.name)
    with tarfile.open(root/'reports.tgz')as a:
        for m in a:
            p=(d/m.name).resolve()
            if not m.isfile() or not p.is_relative_to(d) or p.exists(): raise ValueError(m.name)
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(a.extractfile(m).read())
    (d/'checksums.remote').rename(d/'files.sha256')
    subprocess.run([sys.executable,'-B','verify.py'],cwd=d,stdout=sys.stderr,check=True)
    b=(d/'unified.csv').read_bytes()
    assert b==(root/'cells.csv').read_bytes()
    sys.stdout.buffer.write(b)
