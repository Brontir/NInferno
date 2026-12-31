"""Compare old/new full IQ2 production translation units against the standalone measurement TU."""
import csv,hashlib
from pathlib import Path
import re,subprocess,sys

def read(path):
    proc=subprocess.Popen(['cuobjdump','--dump-sass',str(path)],stdout=subprocess.PIPE)
    bodies={}
    current=None
    for line in proc.stdout:
        if b'Function : ' in line:
            name=line.split(b'Function : ',1)[1].strip().decode()
            current=None
            if re.search(r'(?:16step_tile_kernel|24iq2_down_moe_gemm_kernel|15moe_gemm_kernel)I',name):
                if name in bodies:raise ValueError(('duplicate',name))
                bodies[name]=current=bytearray()
        elif current is not None:
            word=re.search(rb'/\* 0x([0-9a-f]{16}) \*/',line)
            if word:current.extend(bytes.fromhex(word[1].decode()))
    if proc.wait()!=0:raise ValueError('cuobjdump failed')
    if not bodies or not all(len(v)>0 and len(v)%16==0 for v in bodies.values()):
        raise ValueError('no instruction words')
    return {k:(len(v),hashlib.sha256(v).hexdigest()) for k,v in bodies.items()}
