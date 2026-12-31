"""Check that the measured QSA row kernels are the PR versions and the baseline in the supplied tree."""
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
    ref = sys.argv[2] if len(sys.argv) > 2 else 'b62d9c432'
    kits = Path(__file__).parent / 'kits'
    header = 'src/ops/qwen4_qsa/row_attention.cuh'
    def at_base(name):
        return sp.check_output(['git', 'show', ref + ':' + name], cwd=repo).replace(b'\r\n', b'\n')
    base = at_base(header).decode()
    def stock():
        kernel = base[base.index('template <int Group, bool Whole, int Warps'):base.index("// The splits of a launch's rows")]
        s = 'namespace ninferno::ops::detail::qsa {\n'+kernel+'\n}\n'+at_base(header[:-1]).decode()
        for name in ('qsa_row_kernel','kRowSplitRows','split_rows_limit','partial_rows','row_attention_takes','row_attention_cached'):
            s=s.replace(name,'stock_'+name)
        return s.encode()
    for jar in sorted(kits.glob('*.tgz')):
        phase = jar.stem
        content = read(jar)
        if phase=='pilot':
            require(content[header] == base.encode(),phase+' baseline')
        else:
            require(content['baseline.cuh']==stock(),phase+' stock')
            for name in content:
                if name.startswith(('include/','src/')):
                    actual=(repo/name).read_bytes().replace(b'\r\n',b'\n')
                    require(content[name]==actual,f'{phase} differs from checkout in {name}')
            require(b'stock_row_attention_cached:row_attention_cached' in content['main.cu'],phase+' launcher')
            require(b'row_attention_cached_bytes(width,batch,heads,execView)' in content['main.cu'],phase+' scratch')
        print(phase,len(content),'entries verified')
