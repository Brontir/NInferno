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

if __name__=='__main__':
    size=11979968
    if len(sys.argv)==2:
        with open(sys.argv[1],'rb') as src: data=src.read(size)
    elif len(sys.argv)==4:data=b''.join(Path(t).read_bytes() for t in sys.argv[1:])[:size]
    else: raise SystemExit('Pass the pinned GGUF or its first 11979968 bytes')
    assert hashlib.sha256(data).hexdigest()=='c4a9706c9dc1a96b7626c5527b78d386feb2b6043e8a95c30e97c896db9d008e'
    base,t,m=read_header(data)
    assert base==size
    n,s,e,p,h,f,E,k,g,u=(m['inkling2_loop.'+q]for q in 'block_count loop.start loop.end loop.count embedding_length expert_feed_forward_length expert_count expert_used_count activation.situ_beta activation.situ_linear_beta'.split())
    assert (n,s,e,p,h,f,E,k,g,u)==(24,6,18,3,2304,1152,128,8,4.,25.)
    ids=[i for i in range(n)if t[f'blk.{i}.ffn_gate_up_exps.weight'][:2]==(18,(h,2*f,E))]
    visits=list(range(s))+list(range(s,e))*p+list(range(e,n))
    print('IQ3_XXS GateUp:',ids,'visits',sum(i in ids for i in visits),'of',len(visits))
    assert base+t['blk.9.ffn_gate_up_exps.weight'][2]==4719958208
    assert t['blk.9.ffn_gate_up_exps.scale']==(0,(128,),4719957696-base)
