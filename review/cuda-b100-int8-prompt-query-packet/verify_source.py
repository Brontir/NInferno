"""Verify final timed codec and stock names against the PR tree."""
import csv
from collections import Counter
import subprocess as sp
from pathlib import Path
import sys
import tarfile

base='063365870997784c8288a427198f150f3dac0217'
repo=Path(sys.argv[1])
root=Path(__file__).parent
sub='src/ops/softmax_attention/dense/causal_cache/'
codec=sub+'int8/prompt_codec.cuh'
with tarfile.open(root/'kits/proof.tgz')as f:
    def get(name):
        return f.extractfile(name).read().decode().replace('\r\n','\n')
    files=[codec,sub+'prompt/kernel.cuh',sub+'prompt/launch.cuh',sub+'prompt/schedule.h','src/ops/kv_cache/append/packet.cuh','src/ops/kv_cache/hadamard_d256.cuh','src/ops/kv_cache/int8_g64_codec.cuh']
    for name in files:
        if get(name)!=(repo/name).read_text(encoding='utf-8'):
            raise ValueError(name)
    old=sp.check_output(['git','-C',str(repo),'show',base+':'+codec]).decode()
    if old!=get('StockCodec.cuh').replace('StockCodec_decode_pair','int8_prompt_decode_pair').replace('StockCodec','Int8PromptCodec'):
        raise ValueError('prior source')
    print(len(files),'matching production headers and exact stock control')
path=root/'windows.csv'
if path.exists():
    rows=list(csv.DictReader(path.open()))
    for arch in sorted(set(r['arch']for r in rows)):
        sub=[r for r in rows if r['arch']==arch]
        if Counter(r['comparison']for r in sub)!=Counter(new=8,prior=8,sweep=4):
            raise ValueError(arch)
        bad=[r for r in sub if r['same_text']!='1' or r['actual_sha256']!=r['reference_sha256'] or r['actual_size']!=r['reference_size']]
        if bad:
            raise ValueError(bad)
        print(arch,len(sub),'matching .text comparisons')
