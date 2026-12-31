from pathlib import Path
import csv, io, subprocess, sys
import hashlib, tarfile, math
from statistics import geometric_mean as gm
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['codec','gpu','scope','cells','current_us','control_us','candidate_us',
                 'vs_current','vs_best','minimum_vs_current','minimum_vs_best',
                 'ge_105_vs_best','loss_current','loss_best'])
for kind,n in [('fp8',152),('int8',168)]:
    folder=root/kind
    with tarfile.open(folder/'kit.tgz') as a:
        files={i.name:a.extractfile(i).read() for i in a if i.isfile()}
        inventory=files.pop('files.sha256').decode().splitlines()
        if sorted(inventory)!=sorted(hashlib.sha256(b).hexdigest()+'  '+x for x,b in files.items()):
            raise ValueError('kit mismatch')
    saved=(folder/'cells.csv').read_bytes()
    got=subprocess.check_output([sys.executable,'-B',str(folder/'verify.py')])
    if saved!=got.replace(b'\r\n',b'\n'):
        raise ValueError('digest, shape or timing data changed')
    rows=[r for r in csv.DictReader(io.StringIO(saved.decode())) if r['arm']=='C']
    boards=sorted({r['device'] for r in rows})
    if len(boards)!=5 or len(rows)!=5*n:
        raise ValueError('missing rows')
    for card in boards+['all','SM120']:
        cells=[r for r in rows if r['device']==card or card=='all' or card=='SM120' and r['sm']=='120']
        for scope in ['all','parallel','with sweep']:
            g=[r for r in cells if scope=='all' or (r['swept']=='0')==(scope=='parallel')]
            def col(k):return [float(r[k]) for r in g]
            a,b=col('over_current'),col('over_best')
            writer.writerow([kind,card,scope,len(g),*[round(gm(col(k)),7) for k in
                ('current_us','best_us','arm_us','over_current','over_best')],
                min(a),min(b),sum(x>=1.05 for x in b),sum(x<1 for x in a),sum(x<1 for x in b)])
