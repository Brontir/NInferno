from pathlib import Path
import csv,sys,re,hashlib,subprocess
def read(f):
    text=subprocess.check_output(['cuobjdump','--dump-sass',f],encoding='utf-8')
    data={}
    for section in text.split('Function : '):
        m=re.search(r'router_simt_kernelILi(\d+)ELi(\d+)ELb([01])E(?:Li(\d+)E)?E',section.splitlines()[0]if section.splitlines() else '')
        if m is None:continue
        key=tuple(int(x or 0)for x in m.groups())
        raw=b''.join(bytes.fromhex(word)for word in re.findall(r'/\* 0x([0-9a-f]{16}) \*/',section))
        assert raw and not len(raw)%16 and key not in data
        data[key]=(len(raw),hashlib.sha256(raw).hexdigest())
    return data
old,hold,review,chain=([read(path) for path in sys.argv[1:]]+[{},{}])[:4]
print(len(old),len(hold),len(review),len(chain),file=sys.stderr)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['t','route','staged','whole','bytes','sha256','old','check','chain'])
for k,(n,d) in sorted(hold.items()):
    row=[*k,n,d]
    for ref in (old,review,chain):
        row.append('match' if ref.get(k)==hold[k] else 'different' if k in ref else '-')
    w.writerow(row)
