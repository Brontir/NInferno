from pathlib import Path
import re,csv,hashlib,subprocess,sys
def read(p):
    data={}
    proc=subprocess.Popen(["cuobjdump","--dump-sass",str(p)],stdout=subprocess.PIPE)
    active=None
    for line in proc.stdout:
        if b'Function : ' in line:
            active=None
            s=line.split(b'Function : ',1)[1].strip().decode()
            m=re.search(r'(attention_kernel|probe_kernel|attention_join_kernel|attention_join_wide_kernel|stride_kernel|exact_kernel)(I.*?EE|)Ev?.*?AttnParams',s)
            if not m:continue
            k=m[1]+m[2]
            if k in data:raise ValueError((k,p))
            data[k]=active=bytearray()
        elif active is not None:
            word=re.search(rb'/\* 0x([0-9a-f]{16}) \*/',line)
            if word:active.extend(bytes.fromhex(word[1].decode()))
    assert not proc.wait() and data and all(o and len(o)%16==0 for o in data.values())
    return data
if __name__=="__main__":
    a,b=map(read,sys.argv[1:3])
    print("counts",len(a),len(b),sum(a[k]==b[k]for k in a.keys()&b.keys()))
    for k in sorted(a.keys()&b.keys()):
        if a[k]!=b[k]:
            print(k,len(a[k]),len(b[k]),"different bytes",sum(u!=v for u,v in zip(a[k],b[k])))
