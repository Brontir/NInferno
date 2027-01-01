from pathlib import Path
import tempfile,sys,tarfile,shutil,subprocess
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as scratch:
    d=Path(scratch).resolve()
    shutil.copytree(root/'kits',d/'kits')
    with tarfile.open(root/'runs.tgz')as a:
        for m in a:
            p=(d/m.name).resolve()
            if not m.isfile() or not p.is_relative_to(d) or p.exists(): raise ValueError(m.name)
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(a.extractfile(m).read())
    subprocess.run([sys.executable,'-B','reproduce.py'],cwd=d,stdout=sys.stderr,check=True)
    b=(d/'cells.csv').read_bytes()
    assert b==(root/'cells.csv').read_bytes()
    sys.stdout.buffer.write(b)
