"""Compare the timed source with a local checkout, including the stock extraction."""
from pathlib import Path
import re
import subprocess
import sys
import tarfile

base='3489c3c434a427e42ebf7612daf90ad2152ae862'
repo=Path(sys.argv[1])
file='src/ops/qwen4_qsa/index.cu'
before=subprocess.check_output(['git','-C',str(repo),'show',base+':'+file]).decode('utf-8')
after=(repo/file).read_text('utf-8')
# Resolve exactly the three new performance gates to the timed sm_120 branch.
gates = re.compile(r'^#    if NINFERNO_BUILD_ARCH == 120\n(.*?)^#    else\n(.*?)^#    endif\n', re.M|re.S)
if len(gates.findall(after)) != 3:
    raise SystemExit('unexpected number of architecture gates')
after = gates.sub(lambda m:m.group(1), after)
lo=before.index('template <int R>\n__global__ void __launch_bounds__(kScorePools')
hi=before.index('#else\n// Grid (ceil(blocks / P)',lo)
expected=before[lo:hi].replace('qsa_score_kernel','stock_score_kernel').replace('launch_score','stock_launch')
with tarfile.open(Path(__file__).parent/'kits'/'strict.tgz') as archive:
    text=lambda name:archive.extractfile(name).read().decode('utf-8')
    if text('stock.cuh')!=expected:
        raise SystemExit('stock extraction differs')
    if text(file)!=after:
        raise SystemExit('candidate source differs')
    i=after.index('        if (tile <= 2)',after.index('void qwen4_qsa_index_select('))
    dispatch=after[i:after.index('#else',i)]
    if dispatch not in text('main.cu'):
        raise SystemExit('benchmark dispatch differs')
with tarfile.open(Path(__file__).parent/'kits'/'valid.tgz') as archive:
    text=lambda name:archive.extractfile(name).read().decode('utf-8')
    if text('stock.cuh')!=expected or text(file)!=after or dispatch not in text('main.cu'):
        raise SystemExit('verification-width price kit differs')
print('Exact stock score extraction, sm_120 candidate source and dispatch')
