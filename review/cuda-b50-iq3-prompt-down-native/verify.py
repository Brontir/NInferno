"""Regenerate the CSV without a GPU. Python 3.10+ and the standard library only."""
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tarfile

root = Path(__file__).parent
stages = {
    'screen': (24801, 5, 'BCDEFGHIJKL', 12, 16),
    'limits': (72530, 7, 'BCGHMNO', 24, 16),
    'proof': (84341, 9, 'BCGO', 45, 16),
    'holdout': (66323, 9, 'BCGO', 7, 0)
}
median = statistics.median

def require(test, msg):
    if not test:
        raise ValueError(msg)

def check_kit(phase, bank):
    with tarfile.open(root/'kits'/(phase+'.tgz')) as archive:
        require(all(m.isfile() and m.size < 2_000_000 for m in archive), phase)
        def get(name):
            return archive.extractfile(name).read()
        rows = [line.split(None, 1) for line in get('files.sha256').decode().splitlines()]
        require(len(rows) == len(archive.getnames())-1, 'manifest size')
        for digest, name in rows:
            require(hashlib.sha256(get(name)).hexdigest()==digest, name)
        meta = json.loads(get('manifest.json'))
        name = f'blk.{bank}.ffn_down_exps.weight'
        require(meta['tensor']['dims']==[512, 2048, 256] and meta['tensor']['type']==18, name)
        require(meta['tensor']['bytes']==102760448 and len(meta['data'])==16, name)
        off = meta['tensor']['start']
        for tensor, start, size, digest in meta['data']:
            require(tensor==name and start==off and size==6422528 and len(digest)==64, tensor)
            off += size
        if phase in ('proof','holdout') and len(sys.argv)==2:
            file = 'src/ops/moe/moe_iq3_down.cuh'
            require(get(file)==(Path(sys.argv[1])/file).read_bytes().replace(b'\r\n', b'\n'), file)
        return 'Verified '+name+' 102760448 '+meta['sha256']

def verify(folder, seed, samples, arms, expected, digest):
    log = (folder/'test.log').read_text(encoding='utf-8')
    require(digest in log, folder)
    counts = re.findall(r'cases=(\d+) checks=(\d+) mismatches=(\d+)',log)
    require(sum(int(n) for n,_,_ in counts)==expected and
            all(int(c)==int(n)*len(arms) and bad=='0' for n,c,bad in counts),folder)
    require(log.count('FP64 n=512 worst=')==expected, 'oracle count')
    cells = collections.defaultdict(lambda: collections.defaultdict(dict))
    with (folder/'run.csv').open(encoding='utf-8',newline='') as stream:
        for r in csv.DictReader(stream):
            require(r['real']=='1' and r['fmt']=='1' and int(r['seed'])==seed, 'raw row')
            key = tuple(int(r[k]) for k in ('h','f','t','act','layout','skew','jobs'))
            sample, arm = int(r['sample']), r['arm']
            times = [float(r[k]) for k in ('a1_us','b1_us','b2_us','a2_us')]
            require(all(math.isfinite(x) and x>0 for x in times), key)
            require(sample not in cells[key][arm], 'duplicate pair')
            a,b,c,d = times
            cells[key][arm][sample] = ((a+d)/2,(b+c)/2)
    require(len(cells)==expected, folder)
    for key, data in sorted(cells.items()):
        require(set(data)==set(arms), key)
        ratios = {}
        elapsed = {}
        for arm, pairs in data.items():
            require(set(pairs)==set(range(samples)),key)
            ratios[arm] = median(a/b for a,b in pairs.values())
            elapsed[arm] = median(b for a,b in pairs.values())
        elapsed['A'] = median(a for pairs in data.values() for a,b in pairs.values())
        ratios['A'] = 1.
        controls = 'ABCO' if 'O' in data else 'ABC'
        best = min(controls,key=elapsed.get)
        best_rel = max(controls,key=ratios.get)
        k,h,t,small,bias,skew,jobs = key
        for arm in sorted(data):
            yield [folder.parent.name,folder.name,k,h,t,32 if small else 64,
                   skew,bias,jobs,arm,best,best_rel,samples,
                   *(f'{x:.7f}' for x in (elapsed['B' if small else 'A'],elapsed[best],
                   elapsed[arm],elapsed[best]/elapsed[arm],ratios[arm]/ratios[best_rel])),
                   sum(a>b for a,b in data[arm].values())]

def main():
    rows = []
    for phase, (seed, samples, arms, expected, bank) in stages.items():
        if phase != 'proof': continue
        digest = check_kit(phase, bank)
        runs = sorted((root/'samples'/phase).glob('RTX_*'))
        require(len(runs)>0,phase)
        for folder in runs:
            rows.extend(verify(folder,seed,samples,arms,expected,digest))
    buf=io.StringIO(newline='')
    out=csv.writer(buf,lineterminator='\n')
    out.writerow('phase,gpu,k,rows,t,width,skew,bias,jobs,arm,best_time,best_ratio,pairs,dispatch_us,best_us,arm_us,direct_x,paired_relative_x,wins_vs_a'.split(','))
    out.writerows(rows)
    sys.stdout.buffer.write(buf.getvalue().encode())

if __name__=='__main__':
    main()
