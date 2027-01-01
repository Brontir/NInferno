from collections import Counter
import csv,re,sys,subprocess
from hashlib import sha256
from pathlib import Path
import json

def read(p):
    data={}
    proc=subprocess.Popen(["cuobjdump","--dump-sass",str(p)],stdout=subprocess.PIPE)
    active=None
    for line in proc.stdout:
        if b'Function : 'in line:
            active=None
            s=line.split(b'Function : ',1)[1].strip().decode()
            m=re.search(r'(stock_)?step_tile_kernelI.*Iq3Signs.*FragDecoderEEELi([48])ELNS\d+_5StageE([1-4])ELb([01])ELb([01])E(?:Li([02])E)?EEvNS\d+_8GemmArgsE',s)
            if not m:continue
            k=''.join(v or '0' for v in m.groups())
            if k in data: raise ValueError((k,p))
            data[k]=active=bytearray()
        elif active is not None:
            word=re.search(rb'/\* 0x([0-9a-f]{16}) \*/',line)
            if word:active.extend(bytes.fromhex(word[1].decode()))
    assert not proc.wait() and data and all(o and len(o)%16==0 for o in data.values()),p
    return data

def objdigest(bin):
    cache=Path(bin+'.json')
    if cache.exists() and cache.stat().st_mtime>Path(bin).stat().st_mtime:
        return json.loads(cache.read_text())
    obj=read(bin)
    data={s:[len(b),sha256(b).hexdigest()]for s,b in obj.items()}
    cache.write_text(json.dumps(data))
    return data

def run(sm):
    ps='prod'+sm
    a,b,e=[objdigest(p) for p in (ps+'stock.obj',ps+'confirm.obj','probe'+sm+'.obj')]
    print(sm,len(a),len(b),len(e),'old==new',sum(a[k]==b[k]for k in a),'old==probe',sum(a[k]==e['stock_'+k[1:]]for k in a if 'stock_'+k[1:] in e),'new==probe',sum(b[k]==e[k]for k in b))
    with open('audit'+(sm or '120')+'.csv','w',newline='')as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('warps stage relocated paired helpers before_bytes before_hash after_bytes after_hash newprobe_bytes newprobe_hash oldprobe_bytes oldprobe_hash'.split())
        for k in sorted(b):
            before=a.get(k,['',''])
            oldprobe=e.get('stock_'+k[1:],['','']) if k[-1]=='0' else ['','']
            out.writerow([*k[1:],*before,*b[k],*e[k],*oldprobe])
            print(k,*[str(x[0])+':'+x[1][:10]for x in [before,b[k],e[k],oldprobe]])
if __name__=="__main__":
    for n in sys.argv[1:]:run('' if n=='120'else n)
