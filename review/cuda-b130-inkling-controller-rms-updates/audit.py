#!/usr/bin/env python3
"""Check CUDA ELF resource sections and PDL for the controller on matching builds."""
import csv,subprocess,re,sys
def dump(p,what):
    return subprocess.check_output(['cuobjdump','--dump-'+what,p]).decode(errors='replace')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('arch version registers stack local static_shared_elf section_text pdl_controller pdl_attention'.split())
name='controller_norm_rows_kernel'
for arch,path,v in zip(sys.argv[1::3],sys.argv[2::3],sys.argv[3::3]):
    elf=dump(path,'elf')
    rec={}
    for line in elf.splitlines():
        if name not in line:continue
        row=line.split()
        if len(row)<10 or row[5]not in ('NOBITS','CUDA_SHARED','PROGBITS'):continue
        if row[-1].startswith('.nv.shared.'):rec['shared']=int(row[2],16)
        if row[-1].startswith('.text.'):rec['text']=int(row[2],16)
    res=dump(path,'resource-usage')
    sec,=[chunk for chunk in res.split('Function ')if name in chunk.split('\n')[0]]
    r={k:int(n)for k,n in re.findall(r'([A-Z]+):(\d+)',sec)}
    assert r['STACK']==0 and r['LOCAL']==0 and r['SHARED']==rec['shared']
    assert 4640<=rec['shared']<49152 and rec['text']>0
    pdl=['unavailable','unavailable']
    if int(arch)>=90:
        ptx=dump(path,'ptx')
        symbols={block.splitlines()[0]:block.split('\n}')[0].count('griddepcontrol')for block in ptx.split('.entry ')[1:]}
        controller=[n for k,n in symbols.items()if 'controller_norm_' in k]
        attention=[n for k,n in symbols.items()if 'attention_join_wide_kernel'in k]
        assert len(controller)==4 and sum(controller)==0
        assert attention and sum(attention)>0
        pdl=[sum(controller),sum(attention)]
    out.writerow([arch,v,r['REG'],r['STACK'],r['LOCAL'],rec['shared'],rec['text'],*pdl])
