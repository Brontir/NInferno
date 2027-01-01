"""Reproduce every per-device comparison. No GPU or network required."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv
import hashlib
import math
import re
import sys
import tarfile

root = Path(__file__).parent
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['gpu','stage','scope','k','t','n','arm','pairs','base_us','new_us',
                 'speedup','pair_wins','min_pair','max_pair','seed'])
def check(v, why):
    if not v:
        raise ValueError(why)
def digest(b):
    return hashlib.sha256(b).hexdigest()

with (root/'runs.csv').open() as meta:
    for m in csv.DictReader(meta):
        stage, gpu, suite = m['stage'], m['gpu'], m['suite']
        path = root/'runs'/stage/gpu
        sample = path/'time.csv'
        log = (path/'test.log').read_text(encoding='utf8')
        check(digest(sample.read_bytes())==m['times'] and digest((path/'test.log').read_bytes())==m['log'], str(path))
        check(gpu.replace('_',' ') in log and '13.4.59' in log, log[:350])
        check('FAIL' not in log and ('PASS' in log or stage=='pilot' and suite=='pair'), str(path))
        kit=root/'kits'/(stage+'.tgz')
        check(digest(kit.read_bytes())==m['kit'],str(kit))
        with tarfile.open(kit) as tar:
            for line in tar.extractfile('files.sha256').read().decode().splitlines():
                h, name=line.split(None,1)
                check(h==digest(tar.extractfile(name).read()), name)
        cells=defaultdict(lambda:defaultdict(list))
        with sample.open() as f:
            for r in csv.DictReader(f):
                k,t=int(r['k']),int(r['t'])
                n=int(r.get('n',0))
                flag=int(r['mx'] if suite=='mqa' else r.get('cold',r.get('full')))
                if suite=='mqa':
                    label=('mx8' if flag else 'a4x2')
                    marker=f'K{k} T{t} mx={flag} exact'
                elif stage=='pilot':
                    label='rotating' if flag else 'same'
                    marker=f"K{k} T{t} sets={r['sets']} exact"
                else:
                    label='project' if flag else 'quantize'
                    marker=f'K{k} T{t} N{n} full={flag} exact'
                check(marker in log,marker)
                j=int(r.get('round',r.get('turn')))
                if 'step' in r:
                    check(int(r['step'])==len(cells[label,k,t,n][j]), r)
                check(math.isfinite(float(r['us'])) and float(r['us'])>0,r)
                cells[label,k,t,n][j].append((r['arm'],float(r['us'])))
        count=(38 if stage=='pilot' else 101) if suite=='mqa' else (40 if stage=='pilot' else 52)
        check(len(cells)==count, (gpu,stage,len(cells),count))
        for (label,k,t,n),batch in sorted(cells.items()):
            if suite=='mqa':
                ref='base'
                arms=(['base','live'] if stage!='pilot' else
                      ['base','pair','share','both'] if label=='a4x2' else
                      ['base','bf','two','four','twob','fourb'])
            elif stage=='pilot':
                ref='base'
                arms=['base','redux','longer']+(['cache','both'] if k<=4096 else [])
            else:
                ref='0'
                arms=['0','1']
            rounds=int(m['rounds'])
            abba=suite=='pair' and stage!='pilot'
            check(set(batch)==set(range(rounds*(1 if abba else 2))),str(batch.keys()))
            pairs=[]
            for j in range(rounds):
                values=batch[j] if abba else batch[2*j]+batch[2*j+1]
                seq=[v[0] for v in values]
                half=len(arms)
                check(sorted(seq[:half])==sorted(arms) and seq==seq[::-1],seq)
                pairs.append({arm:(x+values[-1-i][1])/2 for i,(arm,x) in enumerate(values[:half])})
            for a in arms:
                if a==ref:
                    continue
                ratios=[p[ref]/p[a] for p in pairs]
                writer.writerow([gpu,stage,label,k,t,n,a,rounds,
                                 *[f'{median(v):.6f}' for v in ([p[ref] for p in pairs],[p[a] for p in pairs],ratios)],
                                 sum(x>1 for x in ratios),f'{min(ratios):.6f}',f'{max(ratios):.6f}',m['seed']])
