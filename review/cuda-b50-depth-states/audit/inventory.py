"""Optional. Confirm head, window and visit structure from the pinned GGUF header."""
from pathlib import Path
import struct,hashlib,sys,json,tarfile
f=Path(__file__).resolve().parent
with tarfile.open(f.parent/'kits/first.tgz')as a:
    metadata=json.loads(a.extractfile('manifest.json').read())
with Path(sys.argv[1]).open('rb') as g:
    data=g.read(metadata['header_bytes'])
assert hashlib.sha256(data).hexdigest()==metadata['header_sha256']
def fetch(suffix):
 k=('inkling2_loop.'+suffix).encode()
 idx=data.index(struct.pack('<Q',len(k))+k)
 off=idx+8+len(k)
 t=struct.unpack_from('<I',data,off)[0]
 if t in (4,5):return struct.unpack_from('<I',data,off+4)[0]
 typ,n=struct.unpack_from('<IQ',data,off+4)
 assert t==9 and n==24
 return list(struct.unpack_from('<'+str(n)+{0:'B',4:'I',5:'i',7:'?'}[typ],data,off+16))
assert fetch('attention.head_count')==[24]*24
assert fetch('attention.head_count_kv')==[8]*24
assert fetch('attention.key_length')==fetch('attention.value_length')==128
assert fetch('attention.relative_length')==16
assert fetch('attention.sliding_window')==fetch('attention.relative_extent')==1024
s,e,n=map(fetch,['loop.start','loop.end','loop.count'])
assert (s,e,n)==(6,18,3)
pattern=fetch('attention.sliding_window_pattern')
assert pattern==([True]*5+[False])*4
visits=pattern[:s]+pattern[s:e]*n+pattern[e:]
print('Verified',len(visits),'visits of which',sum(visits),'sliding')
assert fetch('attn_res.block_size')==6
assert fetch('embedding_length')==2304
assert fetch('block_count')==24
from collections import Counter
states=1
counts=Counter()
for i,layer in enumerate(list(range(s))+list(range(s,e))*n+list(range(e,24))):
 if layer==s:states=2
 if i>=e and i<s+(e-s)*n:counts[2,4]+=1
 if layer!=0:counts[states,1 if pattern[layer] else 3]+=1
 if layer%6==0:states+=1
 counts[states,1]+=1
counts[states,1]+=1
assert sum(counts.values())==120
print(counts)
for kit in sorted((f.parent/'kits').glob('*.tgz')):
 with tarfile.open(kit) as ar:
    m=json.loads(ar.extractfile('manifest.json').read())
 assert m['header_sha256']==metadata['header_sha256']
 for r in m['ranges']:
    name=r['name'].encode()
    off=data.index(struct.pack('<Q',len(name))+name)+8+len(name)
    dim=struct.unpack_from('<I',data,off)[0]
    shape=struct.unpack_from('<'+'Q'*dim,data,off+4)
    t,pos=struct.unpack_from('<IQ',data,off+4+dim*8)
    assert list(shape)==r['dims'] and t==r['type']==0
    assert pos+len(data)==r['offset'],(pos,len(data),r['offset'])
    print(kit.stem,r['name'],shape,'F32',r['offset'])
