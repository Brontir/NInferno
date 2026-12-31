"""Verify the frozen IQ2_XS experiments and print cells.csv (Python >= 3.10)."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tarfile

here = Path(__file__).resolve().parent
experiments = {
    # kit, arms, samples per arm, seed, byte checks, launches through the correctness path
    'pilot': ('OBCDEFGHIJKLMNPQRST', 5, 39016, 3724, 2),
    'second': ('BCDEFGHIJKLMNPQRSTUVWX', 5, 47854, 4312, 2),
    'final': ('OBCFWX', 9, 62543, 2296, 6),
    'bound': ('OBXW', 11, 74819, 1632, 6),
}
columns = 'case,fmt,h,f,t,hot,warm,arm,sample,a1_us,b1_us,b2_us,a2_us,base,skew,seed'.split(',')
names = {'RTX_4080S': 'RTX 4080 SUPER'}
def require(test, msg):
    if not test:
        raise ValueError(msg)
def verify_kit(path):
    with tarfile.open(path, 'r:gz') as archive:
        manifest = archive.extractfile('files.sha256').read().decode('utf-8')
        inventory = {'files.sha256'}
        for line in manifest.splitlines():
            digest, name = line.split('  ')
            require(name not in inventory and '..' not in name and not name.startswith('/'), name)
            inventory.add(name)
            content = archive.extractfile(name).read()
            require(hashlib.sha256(content).hexdigest() == digest, name)
        require(len(inventory) == len(archive.getnames()) and inventory == set(archive.getnames()), path)
        source = json.load(archive.extractfile('manifest.json'))
        bank = source['files']['down.bin']
        require(source['revision'] == 'e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda', 'revision')
        require(bank['type'] == 17 and bank['bytes'] == 77594624, 'weight bytes')
        layer = {'second':23,'bound':12}.get(path.stem,0)
        digest = ('f3b03368075981a31f2a3b8026992dba5a838e1b8a0f9115841283ccfe6901b6' if layer == 23
                  else 'fad90cb63170f1fc204e06201528176af36394de3cabf0250a414a984a5e4a2d')
        if layer == 12:
            digest = '512f36ad367c9235cf4d291e8359524cbcb94f30cfe5dffc8c9824fce3bc1380'
        require(bank['dims'] == [512,2048,256] and bank['tensor'] == f'blk.{layer}.ffn_down_exps.weight', 'bank')
        require(bank['sha256'] == digest, 'sha256')
def verify_gpu(phase, folder, writer):
    arms, ns, seed, checks, checked = experiments[phase]
    name = folder.name
    label = names.get(name, name.replace('_', ' '))
    log = (folder/'test.log').read_text('utf-8')
    require('device=NVIDIA GeForce '+label+' sm=' in log, folder)
    checks_found = re.findall(r'cases=\d+ checks=(\d+) mismatches=(\d+)',log)
    require(sum(int(k) for k, n in checks_found) == checks and all(int(n)==0 for k,n in checks_found), 'mismatches')
    require(log.count('gapped=1 pdl_capability='+str(int('RTX_5' in name))) == checked, 'PDL mode')
    require('Loaded 77594624 IQ2_XS tensor bytes' in log, 'missing model')
    widths = {'spread': [1,2,3,4,6,8,12,16,24,32], 'relocated': [1,3,4,8,16,32], 'warm': [3,4,8,16]}
    if phase in ('final','bound'):
        require('exact finite IQ2_XS scales 1015808' in log, 'scale test')
        widths['uniform'] = widths['hotrel'] = [3,4,8,16]
        widths['synth256'] = widths['synth768'] = [1,3,4,8,16]
        widths['reloc256'] = widths['reloc768'] = [1,3,4,8,16]
    synthetic = ('synth256','synth768','reloc256','reloc768')
    samples = defaultdict(dict)
    with (folder/'run.csv').open(encoding='ascii', newline='') as stream:
        read = csv.DictReader(stream)
        require(read.fieldnames == columns, 'columns')
        for r in read:
            require(r['base']=='A' and int(r['seed']) == seed and r['fmt']=='0', 'baseline')
            case = r['case']
            expected = (int(case[5:]),960) if case in synthetic else (512,2048)
            require((int(r['h']),int(r['f'])) == expected, 'geometry')
            require(int(r['warm'])==int(r['hot'])==int(case in ('warm','hotrel')), 'hot')
            require(int(r['skew'])==int(case not in ('warm','uniform','hotrel')), 'routing')
            a1,b1,b2,a2 = [float(r[k+'_us']) for k in ('a1','b1','b2','a2')]
            require(all(x>0 and math.isfinite(x) for x in (a1,b1,b2,a2)), 'duration')
            group = samples[case,int(r['t']),r['arm']]
            i = int(r['sample'])
            require(i not in group, 'duplicate sample')
            group[i] = ((a1+a2)/2,(b1+b2)/2,(a1+a2)/(b1+b2),max(a1,a2)/min(a1,a2))
    expected = {(case,t,c) for case,ts in widths.items() for t in ts
                for c in (arms[-1] if case in synthetic else arms)}
    require(samples.keys()==expected, 'case coverage')
    for case,t,c in sorted(samples):
        group = samples[case,t,c]
        require(group.keys() == set(range(ns)), 'missing sample')
        a,b,r,drift = zip(*group.values())
        writer.writerow([phase,name,case,t,c,seed,ns,*(f'{statistics.median(v):.7f}' for v in (a,b,r,drift)),
                         sum(x>1 for x in r)])
def main():
    sys.stdout.reconfigure(newline='')
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['phase','gpu','case','t','arm','seed','samples','a_us','b_us','speedup','a_skew','wins'])
    for phase in experiments:
        verify_kit(here/'kits'/(phase+'.tgz'))
        folders=sorted((here/'samples'/phase).glob('RTX_*'))
        require(len(folders)=={'pilot':2,'second':4,'final':6,'bound':6}[phase],phase)
        for folder in folders:
            verify_gpu(phase,folder,writer)
if __name__ == '__main__':
    main()
