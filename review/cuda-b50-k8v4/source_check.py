"""Check that the measured K8V4 kernels are the PR versions and the baseline in the supplied tree."""
import hashlib
from pathlib import Path
import subprocess as sp
import sys
import tarfile


def require(expr, why):
    if not expr:
        raise ValueError(why)


def read(path):
    with tarfile.open(path) as a:
        entries = [m for m in a if m.isfile()]
        content = {m.name: a.extractfile(m).read() for m in entries}
    require(len(content) == len(entries), 'duplicate kit entry')
    manifest = content.pop('files.sha256').decode()
    expected = ''.join(hashlib.sha256(content[f]).hexdigest() + '  ' + f + '\n' for f in sorted(content))
    require(sorted(expected.splitlines()) == sorted(manifest.splitlines()), f'{path.name} manifest mismatch')
    return content


if __name__ == '__main__':
    repo = Path(sys.argv[1])
    ref = sys.argv[2] if len(sys.argv) > 2 else 'c4a603922a16155feefc2b86e6fdd686607c2663'
    kits = Path(__file__).parent / 'kits'
    mma = 'src/ops/softmax_attention/common/mxfp8_tiled_mma.cuh'
    base = sp.check_output(['git', 'show', ref + ':' + mma], cwd=repo).replace(b'\r\n', b'\n')
    for phase in ('pilot', 'next', 'confirm', 'live'):
        content = read(kits / (phase + '.tgz'))
        if phase in ('pilot', 'next'):
            require(content[mma] == base, phase + ' baseline')
        else:
            old = base.replace(b'mxfp8_kv_tiled_mma_kernel', b'stock_kernel')
            require(content['stock.cuh'] == old, phase + ' stock')
            for name in content:
                if name.startswith(('include/', 'src/')):
                    actual = (repo / name).read_bytes().replace(b'\r\n', b'\n')
                    require(content[name] == actual, f'{phase} differs from checkout in {name}')
            require(b'with_k8v4_kv_tile(' in content['main.cu'], 'missing schedule')
            require(b'launch_mxfp8_kv_tiled_mma<G,S,Values>(' in content['main.cu'], 'missing launch')
        print(phase, len(content), 'entries verified')
