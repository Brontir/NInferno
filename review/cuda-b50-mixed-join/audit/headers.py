"""Read the GGUF v3 tensor table from public or cached headers, without model runtime dependencies."""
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

def manifests():
    import tarfile
    for target in ['fuse','iqm','iqs','iqmh','iqsh']:
        with tarfile.open(Path(__file__).resolve().parents[1]/'kits'/(target+'.tgz'))as tf:
            for n in tf.getnames():
                if n.endswith('/manifest.json'):
                    yield json.loads(tf.extractfile(n).read())

def fetch(m):
    from urllib.request import Request,urlopen
    length=m['header_bytes']
    url=m['url']
    assert url.startswith('https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/')
    if len(sys.argv)>1:
        key=url.split('/')[-2]
        with open(Path(sys.argv[1])/key/'header0.bin','rb')as f:return f.read(length)
    req=Request(url+f'?download=true&off=0&n={length}',headers={'Range':f'bytes=0-{length-1}','Accept-Encoding':'identity'})
    with urlopen(req,timeout=60)as resp:
        assert resp.status==206 and resp.headers.get('Content-Range')==f"bytes 0-{length-1}/{m['shard_bytes']}"
        return resp.read(length+1)

def main():
    import csv,collections
    rows=[]
    cache={}
    for m in manifests():
        digest=m['header_sha256']
        if digest not in cache:
            raw=fetch(m)
            assert hashlib.sha256(raw).hexdigest()==digest
            base,table,meta=read_header(raw)
            assert base==m['header_bytes']
            cache[digest]=(base,table)
            for i in range(40):
                g=table[f'blk.{i}.ffn_gate_exps.weight']
                u=table[f'blk.{i}.ffn_up_exps.weight']
                assert g[1]==u[1]==(2048,512,256)
                rows.append((m['url'].split('/')[-2],i,g[0],u[0],base+g[2],base+u[2],digest))
        base,table=cache[digest]
        for v in m['files'].values():
            q,shape,off=table[v['tensor']]
            assert (q,list(shape),base+off)==(v['type'],v['dims'],v['offset'])
    assert len(rows)==120
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('file layer gate_type up_type gate_offset up_offset header_sha256'.split())
    writer.writerows(sorted(rows))
if __name__=='__main__':main()
