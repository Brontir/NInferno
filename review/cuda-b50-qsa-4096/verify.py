from pathlib import Path
import tempfile, hashlib, subprocess, sys, tarfile
p = Path(__file__).with_name('qsa-4096.tgz')
if hashlib.sha256(p.read_bytes()).hexdigest() != 'ae3ef11d2b2fc319d8f43e7de990d942a4ffcd7bca3dc67e15f2c5a19a3e1a2b':
    raise ValueError('packet digest')
with tempfile.TemporaryDirectory() as d:
    with tarfile.open(p) as a:
        a.extractall(path=d, filter='data')
    subprocess.run([sys.executable, '-B', 'verify.py'], cwd=d, check=True)
