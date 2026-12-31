"""Verify the frozen IQ4_XS experiments and print cells.csv (Python >= 3.10)."""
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
    'probe': ('WSLTBCDFGHMN', 5, 48273, 2304, 2),
    'geometry': ('EFHJKBDPQRS', 7, 59288, 2200, 2),
    'selectors': ('TBRFGUVWXYZ', 7, 93155, 2200, 2),
    'confirm': ('RUX', 11, 82621, 1296, 6),
    'guarded': ('X', 9, 68232, 480, 5),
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
        require(bank['type'] == 23 and bank['bytes'] == 142606336, 'weight bytes')
        require(bank['dims'] == [512,2048,256] and bank['tensor'] == 'blk.8.ffn_down_exps.weight', 'bank')
        require(bank['sha256'] == '07ceb4dd187dfea3690554081cc7a44040f9db698792fde26058c90f02997401', 'sha256')
def verify_gpu(phase, folder, writer):
    arms, ns, seed, checks, checked = experiments[phase]
    name = folder.name
    label = names.get(name, name.replace('_', ' '))
    log = (folder/'test.log').read_text('utf-8')
    require('device=NVIDIA GeForce '+label+' sm=' in log, folder)
    checks_found = re.findall(r'cases=\d+ checks=(\d+) mismatches=(\d+)',log)
    require(sum(int(k) for k, n in checks_found) == checks and all(int(n)==0 for k,n in checks_found), 'mismatches')
    require(log.count('gapped=1 pdl_capability='+str(int('RTX_5' in name))) == checked, 'PDL mode')
    require('Loaded 142606336 IQ4_XS tensor bytes' in log, 'missing model')
    if phase == 'confirm':
        require('all 65536 packed selectors return exact BF16 values' in log, 'selector test')
    widths = {'spread': [1,2,3,4,6,8,12,16,24,32], 'uniform': [3,4,8,16], 'warm': [3,4,8,16]}
    if phase != 'probe':
        widths['relocated'] = [3,4,8,16]
    if phase == 'confirm':
        widths['synth256'] = widths['synth768'] = [1,3,4,8,16,32]
    if phase == 'guarded':
        require('all 65536 packed selectors return exact BF16 values' in log, 'selector test')
        require(log.count('code_offset=4 relocated=1') == 6, 'misaligned coverage')
        del widths['uniform'], widths['warm']
        widths['relocated'] = widths['shifted'] = [1,3,4,8,16,32]
        widths['shift256'] = widths['shift768'] = [3,4,8,16]
    samples = defaultdict(dict)
    with (folder/'run.csv').open(encoding='ascii', newline='') as stream:
        read = csv.DictReader(stream)
        require(read.fieldnames == columns, 'columns')
        for r in read:
            require(r['base']=='A' and int(r['seed']) == seed and r['fmt']=='0', 'baseline')
            case = r['case']
            expected = (int(case[5:]),960) if case.startswith('synth') or case in ('shift256','shift768') else (512,2048)
            require((int(r['h']),int(r['f'])) == expected, 'geometry')
            require(int(r['warm'])==int(r['hot'])==int(case=='warm'), 'hot')
            require(int(r['skew'])==int(case not in ('warm','uniform')), 'routing')
            a1,b1,b2,a2 = [float(r[k+'_us']) for k in ('a1','b1','b2','a2')]
            require(all(x>0 and math.isfinite(x) for x in (a1,b1,b2,a2)), 'duration')
            group = samples[case,int(r['t']),r['arm']]
            i = int(r['sample'])
            require(i not in group, 'duplicate sample')
            group[i] = ((a1+a2)/2,(b1+b2)/2,(a1+a2)/(b1+b2),max(a1,a2)/min(a1,a2))
    expected = {(case,t,c) for case,ts in widths.items() for t in ts
                for c in ('X' if case.startswith('synth') else arms)}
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
        require(len(folders)>=(2 if phase=='guarded' else 4),phase)
        for folder in folders:
            verify_gpu(phase,folder,writer)
if __name__ == '__main__':
    main()
