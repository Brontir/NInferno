"""Read the GGUF v3 tensor table from a cached header, without model runtime dependencies."""
import hashlib,io,struct,sys,json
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

if __name__=="__main__":
    with Path(sys.argv[1]).open("rb")as f:
        header=f.read(11006560)
    if hashlib.sha256(header).hexdigest()!="54b8a2f204ec6732b4bb855da2f59844b4cb2566b98d89490a3213896547a660":
        raise ValueError("header mismatch for pinned first shard")
    base,table,meta=read_header(header)
    count=meta["qwen4exp.block_count"]
    nextn=meta["qwen4exp.nextn_predict_layers"]
    if count!=41 or nextn!=1 or base!=len(header) or len(table)!=911:
        raise ValueError("unexpected GGUF layout")
    rows=[]
    for n in range(count):
        fields={"block":n,"role":"trunk"if n<count-nextn else"nextn"}
        for label in ("gate","up"):
            name=f"blk.{n}.ffn_{label}_exps.weight"
            typ,shape,start=table[name]
            size=min(t[2]for t in table.values()if t[2]>start)-start
            block_bytes={18:98,21:110,12:144}
            if shape!=(2048,512,256)or size!=1048576*block_bytes[typ]:
                raise ValueError(f"unexpected shape or padding for {name}")
            fields[label]=dict(type=typ,start=base+start,bytes=size)
        rows.append(fields)
    groups={}
    for row in rows:
        key=f'{row["role"]} gate {row["gate"]["type"]} up {row["up"]["type"]}'
        groups.setdefault(key,[]).append(row["block"])
    print(json.dumps({"groups":groups,"tensor_pairs":rows},indent=2))
