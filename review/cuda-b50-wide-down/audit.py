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

if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('usage: python audit.py --public | PATH-TO-FIRST-SHARD-OR-HEADER')
    def item(kit, file):
        with tarfile.open(Path(__file__).parent/'kits'/kit,'r:gz') as proof:
            return json.loads(proof.extractfile(file).read())
    entries=[item('wide.tgz','iq3/manifest.json'), item('wide.tgz','q4/manifest.json'),
             item('iq4xs.tgz','manifest.json')]
    m=entries[0]
    if sys.argv[1]=='--public':
        raw=public(m)
    else:
        with Path(sys.argv[1]).open('rb') as f:
            raw=f.read(m['header_bytes'])
    if len(raw)!=m['header_bytes'] or hashlib.sha256(raw).hexdigest()!=m['header_sha256']:
        raise ValueError('header digest mismatch')
    start,table,meta=read_header(raw)
    prefix=meta['general.architecture'].decode()
    count=meta[prefix+'.block_count']
    drafts=meta[prefix+'.nextn_predict_layers']
    top=meta[prefix+'.expert_used_count']
    if (count,drafts,top)!=(41,1,8):
        raise ValueError('model metadata')
    dims=(512,2048,256)
    if meta[prefix+'.expert_count']!=dims[2] or meta[prefix+'.expert_feed_forward_length']!=dims[0]:
        raise ValueError('shape or count')
    for bank in entries:
        x=bank['files']['down.bin']
        typ,shape,off=table[x['tensor']]
        if (start!=len(raw) or start+off!=x['offset'] or typ!=x['type'] or shape!=dims
            or list(shape)!=x['dims'] or top!=bank['top_k'] or m['url']!=bank['url']
            or x['bytes']!=dims[0]//256*{12:144,21:110,23:136}[typ]*dims[1]*dims[2]):
            raise ValueError('tensor and manifest disagree')
    layers={}
    for i in range(count):
        q,shape,_=table[f'blk.{i}.ffn_down_exps.weight']
        if shape!=dims:raise ValueError('Down shape')
        layers.setdefault(q,[]).append(i)
    for q,ids in sorted(layers.items()):
        print('type',q,'trunk',[i for i in ids if i<count-drafts],'draft',[i for i in ids if i>=count-drafts])
