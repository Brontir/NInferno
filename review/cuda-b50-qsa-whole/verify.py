from pathlib import Path
import tempfile, hashlib, subprocess, sys, tarfile
p = Path(__file__).with_name('qsa-whole.tgz')
if hashlib.sha256(p.read_bytes()).hexdigest() != 'eda9d326326c39142478dff6cd91553d68cb0e4bd90ede86881c44fa9e4d6e9e':
    raise ValueError('packet digest')
with tempfile.TemporaryDirectory() as d:
    with tarfile.open(p) as a:
        a.extractall(path=d, filter='data')
    subprocess.run([sys.executable, '-B', 'verify.py'], cwd=d, check=True)
