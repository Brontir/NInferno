#!/usr/bin/env python3
"""Check the real Inkling controller geometry using the original 11.98 MB header."""
import io,struct,csv,re,hashlib,tarfile,json,sys,urllib.request
from pathlib import Path
root=Path(__file__).parent
with tarfile.open(root/'kits'/'dn4.tgz')as a:
    m=json.load(a.extractfile('manifest.json'))
n=m['header_bytes']
if len(sys.argv)>1:
    data=b''.join(Path(x).read_bytes() for x in sys.argv[1:])[:n]
else:
    req=urllib.request.Request(m['url']+f'?download=true&off=0&n={n}',headers={'Range':f'bytes=0-{n-1}','Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=60)as resp:
        assert resp.status==206 and resp.headers['Content-Range']==f"bytes 0-{n-1}/{m['shard_bytes']}"
        data=resp.read(n+1)
assert len(data)==n and hashlib.sha256(data).hexdigest()==m['header_sha256']
f=io.BytesIO(data)
def word(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def text():return f.read(word('Q'))
def value(t):
    if t==8:return text()
    if t==9:
        item,count=word('I'),word('Q')
        for _ in range(count):value(item)
        return
    return word({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
assert f.read(4)==b'GGUF'and word('I')==3
nt,nm=word('Q'),word('Q')
meta={}
for _ in range(nm):
    key=text().decode()
    meta[key]=value(word('I'))
for key,v in (('loop.gate_rank',64),('loop.start',6),('loop.end',18),('loop.count',3),('embedding_length',2304)):
    assert meta['inkling2_loop.'+key]==v
rows={}
for _ in range(nt):
    key=text().decode()
    shape=tuple(word('Q')for _ in range(word('I')))
    ggml,offset=word('I'),word('Q')
    if re.fullmatch(r'blk\.\d+\.loop_[qkv]_ctrl_(down|gain|forget)\.weight',key):
        assert ggml==0 and shape==((4608,64)if 'down'in key else (64,2304))
        rows[key]=(ggml,*shape,n+offset)
assert (f.tell()+31)//32*32==n
assert set(rows)=={f'blk.{b}.loop_{j}_ctrl_{tag}.weight'for b in range(6,18)for j in 'qkv'for tag in ('down','gain','forget')}
for r in m['ranges']:assert rows[r['name']][-1]==r['offset']
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('name ggml k rows offset'.split())
for key in sorted(rows):out.writerow([key,*rows[key]])
