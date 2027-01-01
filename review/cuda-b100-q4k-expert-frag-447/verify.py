from pathlib import Path
import tempfile,sys,tarfile,subprocess,shutil
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as scratch:
    d=Path(scratch).resolve()
    shutil.copytree(root/"kits",d/"kits")
    with tarfile.open(root/'replay.tgz')as a:
        for m in a:
            p=(d/m.name).resolve()
            if not m.isfile() or not p.is_relative_to(d) or p.exists(): raise ValueError(m.name)
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(a.extractfile(m).read())
    result = subprocess.run([sys.executable,'-B','verify.py'],cwd=d,stdout=subprocess.PIPE,check=True)
    assert result.stdout.replace(b'\r\n',b'\n') == (root/'cells.csv').read_bytes()
    for n in ('cells.csv',):
        assert (root/n).read_text('utf8')=='\n'.join(l.rstrip()for l in (d/n).read_text('utf8').splitlines()).rstrip()+'\n'
    sys.stdout.buffer.write((root/'cells.csv').read_bytes())
