from itertools import product
from struct import pack,unpack
f32=lambda v:unpack('f',pack('f',v))[0]
def check():
 states=0
 largest=0
 # extent may vanish in a batch row. A copy length of zero addresses ranks slots.
 for extent,copied,r in product(range(16),range(32),range(1,17)):
  both=min(extent,copied)

  for fork in range(both+1):
   forks=fork<both
   slots=r+int(forks)
   for copy in range(1+int(forks)):
    full=fork+1 if copy else extent
    places=copied if copy else extent if forks else max(extent,copied)
    assert 0<=full<=places<=31
    dense=full*slots
    values=dense+places-full
    assert 0<=values<=271
    largest=max(largest,values)
    for i in range(full,places):
     at=dense+i-full
     assert at>=dense and at<values
     assert i>=extent or (copy and i>fork)
    states+=1
 for slots in range(1,18):
  for at in range(271):
   place=int(f32(f32(at+.5)*f32(1/slots)))
   assert place==at//slots
   assert (place*slots==at)==(at%slots==0)
 print(states,largest)
if __name__=='__main__':check()

