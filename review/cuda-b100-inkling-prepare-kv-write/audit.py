#!/usr/bin/env python3
"""Check all instruction hashes, including exact fallback and active equivalence."""
from pathlib import Path
import csv
root=Path(__file__).parent
def read(name,arch,version):
    return {r['function']: (r['sha256_sass'],int(r['slots'])) for r in csv.DictReader((root/name).open()) if r['arch']==arch and r['version']==version}
for arch in ('86','89','120a'):
    before=read('kv_sass.csv',arch,'old')
    mid=read('kv_sass.csv',arch,'new')
    after=read('kv_sass2.csv',arch,'new')
    assert before==read('kv_sass2.csv',arch,'old')
    assert len(before)==71 and set(mid)==set(before)
    assert after.keys()-before.keys()=={'prepare_append_kernel'} and not before.keys()-after.keys()
    diff=[k for k in before if before[k]!=after[k]]
    assert len(diff)==3 and all(k.startswith('conv_prepare_kernel')for k in diff)
    for k in mid:assert mid[k]==after[k if k!='prepare_stripes_kernel' else 'prepare_append_kernel']
    def size(k):return sum(n for h,n in k.values())*16
    print(arch,'PASS active hash match and restored fallback, 68 original symbols unchanged, byte growth',size(after)-size(before))
