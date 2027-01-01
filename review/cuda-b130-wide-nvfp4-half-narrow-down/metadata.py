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

out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('layer gate_type down_type k hidden experts scale_count stage'.split())
for i in range(24):
    gt,gshape,_=t[f'blk.{i}.ffn_gate_up_exps.weight']
    dt,dshape,_=t[f'blk.{i}.ffn_down_exps.weight']
    assert dshape==(1152,2304,128) and gshape==(2304,2304,128)
    q=t.get(f'blk.{i}.ffn_down_exps.scale')
    out.writerow([i,gt,dt,*dshape,q[1][0]if q else 0,'candidate' if dt==40 else 'other'])
