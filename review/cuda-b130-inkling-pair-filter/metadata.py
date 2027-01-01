"""Read the GGUF v3 tensor table from a cached header, without model runtime dependencies."""
import hashlib,io,struct,sys
from pathlib import Path
simple={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def read_header(raw):
    f=io.BytesIO(raw)
    def take(n):
        if not (0<=n<=len(raw)): raise ValueError('invalid length')
        b=f.read(n)
        if len(b)!=n: raise ValueError('truncated header')
        return b
    def val(fmt):return struct.unpack('<'+fmt,take(struct.calcsize('<'+fmt)))[0]
    def string():return take(val('Q'))
    def item(t):
        if t in simple:return val(simple[t])
        if t==8:return string()
        if t!=9:raise ValueError('unknown GGUF type')
        at,count=val('I'),val('Q')
        if at in simple:take(count*struct.calcsize('<'+simple[at]))
        else:
            for _ in range(count):item(at)
    if take(4)!=b'GGUF' or val('I')!=3:raise ValueError('GGUF 3 expected')
    nt,nkv=val('Q'),val('Q')
    metadata={}
    for _ in range(nkv):
        key=string().decode()
        metadata[key]=item(val('I'))
    alignment=metadata.get('general.alignment',32)
    if alignment!=32:raise ValueError('expected 32-byte alignment')
    table={}
    for _ in range(nt):
        key=string().decode()
        dims=tuple(val('Q')for _ in range(val('I')))
        typ,offset=val('I'),val('Q')
        if key in table or offset%alignment:raise ValueError('invalid tensor table')
        table[key]=(typ,dims,offset)
    base=(f.tell()+alignment-1)//alignment*alignment
    if base>len(raw):raise ValueError('truncated header')
    return base,table,metadata

import csv
data=Path(sys.argv[1]).read_bytes()[:11979968]
assert hashlib.sha256(data).hexdigest()=="c4a9706c9dc1a96b7626c5527b78d386feb2b6043e8a95c30e97c896db9d008e"
base,t,m=read_header(data)
assert base==11979968 and m['inkling2_loop.loop.gate_rank']==64
assert [i for i in range(24)if f'blk.{i}.loop_ffn_ctrl_gain.weight'in t]==list(range(6,18))
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('name type n0 n1 offset bytes'.split())
for i in range(6,18):
    for role in ['down','gain','forget']:
        name=f'blk.{i}.loop_ffn_ctrl_{role}.weight'
        typ,dims,off=t[name]
        assert typ==0 and dims==((4608,64)if role=='down'else(64,2304))
        out.writerow([name,typ,*dims,base+off,4*dims[0]*dims[1]])
