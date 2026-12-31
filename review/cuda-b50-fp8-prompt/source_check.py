"""Check that the measured FP8 kernels are the PR versions and the baseline in the supplied tree."""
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
    codec = 'src/ops/softmax_attention/dense/causal_cache/fp8/prompt_codec.cuh'
    base = sp.check_output(['git', 'show', ref + ':' + codec], cwd=repo).replace(b'\\r\\n', b'\\n')
    old = base.replace(b'Fp8PromptCodec',b'StockCodec').replace(b'fp8_prompt_decode_pair', b'stock_fp8_prompt_decode_pair')
    for jar in sorted(kits.glob('*.tgz')):
        phase = jar.stem
        content = read(jar)
        if phase in ('pilot','allcodes'):
            require(content[codec] == base, phase + ' baseline')
        else:
            require(content['stock.cuh'] == old, phase + ' stock')
        if phase in ('perm','final'):
            for name in content:
                if name.startswith(('include/', 'src/')):
                    actual = (repo / name).read_bytes().replace(b'\\r\\n', b'\\n')
                    require(content[name] == actual, f'{phase} differs from checkout in {name}')
            require(b'launch_causal_prompt<C,G>(' in content['main.cu'], 'missing launch')
        print(phase, len(content), 'entries verified')
