from pathlib import Path
import tempfile, hashlib, subprocess, sys, tarfile
p = Path(__file__).with_name('qsa-inactive.tgz')
if hashlib.sha256(p.read_bytes()).hexdigest() != '89221edb3c6fdc9da8c2c932aadbf2ef0b9e9f5b1f256101e7d6cb84bd4b023d':
    raise ValueError('packet digest')
with tempfile.TemporaryDirectory() as d:
    with tarfile.open(p) as a:
        a.extractall(path=d, filter='data')
    subprocess.run([sys.executable, '-B', 'tailprice.py'], cwd=d, check=True)
