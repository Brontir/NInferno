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
