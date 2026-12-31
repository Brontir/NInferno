"""Compare old/new full iq2 translation units and the standalone measurement TU."""
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys

def decode(path):
    proc=subprocess.Popen(['cuobjdump','--dump-sass',str(path)],stdout=subprocess.PIPE)
    bodies={}
    current=None
    for line in proc.stdout:
        if b'Function : ' in line:
            name=line.split(b'Function : ',1)[1].strip().decode()
            current=None
            if re.search(r'(?:13moe_r8_kernel|16relocated_moe_r8|17short_down_moe_r8)I',name):
                if name in bodies:raise ValueError(('duplicate',name))
                bodies[name]=current=bytearray()
        elif current is not None:
            word=re.search(rb'/\* 0x([0-9a-f]{16}) \*/',line)
            if word:current.extend(bytes.fromhex(word[1].decode()))
    if proc.wait()!=0:raise ValueError('cuobjdump failed')
    if not bodies or not all(len(v)>0 and len(v)%16==0 for v in bodies.values()):
        raise ValueError('no instruction words')
    return {k:(len(v),hashlib.sha256(v).hexdigest()) for k,v in bodies.items()}

def main():
    old,new,case=map(decode,sys.argv[1:4])
    print('old, new, case',*(len(s)for s in (old,new,case)),file=sys.stderr)
    print('instruction bytes old, new',*(sum(v[0]for v in s.values())for s in (old,new)),file=sys.stderr)
    print('lost',len(old.keys()-new.keys()),'added',len(new.keys()-old.keys()),'changed',sum(new[k]!=old[k]for k in old.keys()&new.keys()),file=sys.stderr)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('symbol','old_bytes','new_bytes','old_sha256','new_sha256','probe_sha256','old_vs_new','probe_vs_new'))
    for key in sorted(old.keys()|new.keys()|case.keys()):
        pre,pst,measured=(data.get(key,('',''))for data in (old,new,case))
        old_match='added'if not pre[0]else 'removed'if not pst[0]else 'match'if pre==pst else 'different'
        match=''if not measured[0]else 'match'if measured==pst else 'different'
        out.writerow([key,pre[0],pst[0],pre[1],pst[1],measured[1],old_match,match])
        if measured[0]:print('measurement',match,measured[0],key,file=sys.stderr)

if __name__=='__main__':main()
