"""Reproduce the host identity using the checkout's committed fact rows."""
from pathlib import Path
import hashlib,sys
repo=Path(sys.argv[1]).resolve()
sha=lambda data:hashlib.sha256(data).hexdigest()
sys.path.insert(0,str(repo/'tools/bench'))
import relative_fit_digest as fd
lines='src/ops/generic/relative_fit_aged.txt'
paths=fd.selected_inputs(repo)
def sources(edits):
    text=''
    for p in paths:
        t=edits.get(p)
        if t==None:t=(repo/p).read_bytes().replace(b'\r\n',b'\n')
        else:t=t.encode()
        text+=sha(t)+'  '+p+'\n'
    return sha(text.encode())
def archfacts(label):
    import re
    p=repo/'src/ops/generic/data/kernel_facts'/f'sm_{label}.txt'
    text='';dense=True;chained=False
    for line in p.read_text('utf8').splitlines():
        if line.startswith('columns ') and line.endswith(' wldg_chain'):chained=True
        if line.startswith('family '):
            chained=False
            dense=line[7:] in ('mmq','w4a8','r8','vec','vecmma')
        if dense and line and line[0]!='#' and not line.startswith('source '):
            row=line.startswith(('rmma ','columns '))
            text+=(line.rsplit(' ',1)[0] if chained and row else line)+'\n'
    return sha(text.encode())
def ids(edits):
    source=sources(edits)
    out={}
    for label in ('75','86','89','120a'):
        fact=archfacts(label)
        out[label.rstrip('a')]=sha(f'projection-kernels/1\n{label}\n{source}\n{fact}'.encode())
    return out
for arch,digest in ids({}).items():
    print(arch,digest)
