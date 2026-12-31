"""Validate boundary coverage, source identity and all-arm timing trials."""
from verify import root, require, check_kit, tarfile, hashlib, csv, io, median, sys, Path
from itertools import product
from math import isfinite

def extra():
    out = io.StringIO(newline='')
    table = csv.writer(out,lineterminator='\n')
    table.writerow('gpu,t,best_us,new_us,paired_x,win_pairs,pairs'.split(','))
    for phase in ('edge','mirror'):
        with tarfile.open(root/'kits'/(phase+'.tgz')) as archive:
            require(all(m.isfile() and m.size < 2_000_000 for m in archive), phase)
            def get(name):
                return archive.extractfile(name).read()
            hashes = [l.split(None, 1) for l in get('files.sha256').decode().splitlines()]
            require(len(hashes)==len(archive.getnames())-1,phase)
            for digest,name in hashes:
                require(hashlib.sha256(get(name)).hexdigest()==digest,name)
            if len(sys.argv)==2:
                name='src/ops/moe/moe_iq3_down.cuh'
                require(get(name)==(Path(sys.argv[1])/name).read_bytes().replace(b'\r\n',b'\n'),name)
        folders = sorted((root/'samples'/phase).glob('RTX_*'))
        require(len(folders)==(5 if phase=='edge' else 2),phase)
        for folder in folders:
            rows = list(csv.DictReader((folder/'run.csv').read_text().splitlines()))
            if phase=='edge':
                shape = set(product((256,512,768),(32,64),range(3),range(2)))
                require(len(rows)==36 and shape=={tuple(int(r[x]) for x in ('k','width','bias','special')) for r in rows},folder)
                require(all(r['jobs']==('15' if r['width']=='32' else '29') and r['result']=='ok' and int(r['pdl'])==int('5070' in folder.name) for r in rows),folder)
                continue
            log = (folder/'test.log').read_text(encoding='utf-8')
            require(check_kit(phase,0) in log and 'cases=3 checks=12 mismatches=0' in log and log.count('FP64 n=512 worst=')==3,folder)
            arms = 'ABCGO'
            require(len(rows)==390,folder)
            for t in (2048,8192,36864):
                trials = []
                for i in range(13):
                    group = [r for r in rows if int(r['t'])==t and int(r['pair'])==i]
                    require([(int(r['reverse']), int(r['position'])) for r in group]==list(product(range(2),range(5))),group)
                    order=''.join(r['arm'] for r in group)
                    require(order==order[::-1] and sorted(order[:5])==list(arms),order)
                    require(all(isfinite(float(r['us'])) and float(r['us'])>0 for r in group),group)
                    times={a:median(float(r['us']) for r in group if r['arm']==a) for a in arms}
                    best=min(times[a] for a in 'ABCO')
                    trials.append((best,times['G'],best/times['G']))
                table.writerow([folder.name,t,*['%.6f'%median(x) for x in zip(*trials)],sum(x[2]>1 for x in trials),len(trials)])
    sys.stdout.buffer.write(out.getvalue().encode())

if __name__=='__main__':
    extra()
