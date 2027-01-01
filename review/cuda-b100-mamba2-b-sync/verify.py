from pathlib import Path
import tempfile, subprocess, sys, tarfile, shutil
root=Path(__file__).parent.resolve()
with tempfile.TemporaryDirectory() as work:
    d=Path(work).resolve()
    for f in root.glob('*.tgz'):
        if f.name!='replay.tgz': shutil.copy2(f,d/f.name)
    with tarfile.open(root/'replay.tgz')as a:
        for m in a:
            p=(d/m.name).resolve()
            if not m.isfile() or not p.is_relative_to(d) or p.exists(): raise ValueError(m.name)
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(a.extractfile(m).read())
    subprocess.run([sys.executable,'-B','verify.py'],cwd=d,stdout=sys.stderr,check=True)
    for f in ('cells.csv','results.md'):
        assert (root/f).read_text('utf8')=='\n'.join(l.rstrip()for l in (d/f).read_text('utf8').splitlines()).rstrip()+'\n'
    sys.stdout.buffer.write((root/'cells.csv').read_bytes())
