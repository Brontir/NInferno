"""Optional public GGUF header audit. Run with --public to read only the
pinned header bytes, or point at a directory with {q3616,gemma,ink}.gguf
files or header prefixes. No allocation proportional to tensor sizes.
"""
import json,tarfile,urllib.request as ur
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

def public(m):
    pos,cap,total=0,m['header_bytes'],m['shard_bytes']
    if cap>20*1024*1024 or not m['url'].startswith('https://huggingface.co/unsloth/'):
        raise ValueError('unexpected model location or header size')
    data=bytearray()
    while pos<cap:
        n=min(cap-pos,4194304)
        req=ur.Request(m['url']+f'?download=true&off={pos}&n={n}',headers={
            'Range':f'bytes={pos}-{pos+n-1}', 'Accept-Encoding':'identity',
            'User-Agent':'NInferno-cuda-validation/1.0'})
        with ur.urlopen(req,timeout=60) as f:
            if f.status!=206 or f.headers.get('Content-Range')!=f'bytes {pos}-{pos+n-1}/{total}':
                raise ValueError('wrong public range')
            chunk=f.read(n+1)
            if len(chunk)!=n: raise ValueError('wrong public size')
            data.extend(chunk)
        pos+=n
    return bytes(data)

def validate(raw,m,label):
    if len(raw)!=m['header_bytes'] or hashlib.sha256(raw).hexdigest()!=m['header_sha256']:
        raise ValueError('header digest mismatch')
    start,table,meta=read_header(raw)
    prefix=meta['general.architecture'].decode()
    top=meta[prefix+'.expert_used_count']

    def checked(b):
        typ,dims,off=table[b['tensor']]
        if (start!=len(raw) or start+off!=b['offset'] or typ!=22 or list(dims)!=b['dims']
            or meta[prefix+'.expert_count']!=dims[2] or top!=m['top_k'] or top!=8
            or b['bytes']!=dims[0]//256*82*dims[1]*dims[2]):
            raise ValueError('bank properties differ from manifest')
        return dims

    if 'tensor' in m:
        k,rows,e=checked(m)
        dims=(k,rows//2,e)
        banks=[entry for key,entry in table.items() if key.endswith('.ffn_gate_up_exps.weight')]
        valid=sum(q==22 and s==(k,rows,e) for q,s,_ in banks)
        key=m['tensor']
    else:
        gate,up=m['files']['gate.bin'],m['files']['up.bin']
        dims=checked(gate)
        key=gate['tensor']
        if checked(up)!=dims or key.replace('_gate_', '_up_')!=up['tensor']:
            raise ValueError('gate/up shape mismatch')
        banks=[key for key in table if key.endswith('.ffn_gate_exps.weight')]
        valid=sum(table[key][:2]==table[key.replace('_gate_', '_up_')][:2]==(22,dims) for key in banks)
    if any(list(dims)!=a['dims'] for a in m['files'].values()):
        raise ValueError('extracted shape mismatch')
    print(label,key,dims,'top',top,'IQ2_S',f'{valid}/{len(banks)}')

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: python3 verify_headers.py --public | DIRECTORY')
    with tarfile.open(Path(__file__).parent/'kits/proof.tgz','r:gz') as proof:
        for label in ('q3616','gemma','ink'):
            manifest=json.loads(proof.extractfile(label+'/manifest.json').read())
            if sys.argv[1]=='--public':
                raw=public(manifest)
            else:
                with (Path(sys.argv[1])/(label+'.gguf')).open('rb') as f:
                    raw=f.read(manifest['header_bytes'])
            validate(raw,manifest,label)
