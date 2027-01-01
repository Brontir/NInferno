"""Rebuild pair estimates on the ticket reduction in Q8 Down."""
from pathlib import Path
import collections,csv,hashlib,io,sys,tarfile,re,math
from statistics import median, geometric_mean as gm
root=Path(__file__).resolve().parent
def unpack(name):
    with tarfile.open(root/'kits'/(name+'.tgz'))as tf:
        data={m.name:tf.extractfile(m).read()for m in tf if m.isfile()}
    for line in data['files.sha256'].decode().splitlines():
        h,n=line.split(None,1)
        assert hashlib.sha256(data[n.removeprefix('./')]).hexdigest()==h
    return data
source=unpack("final")
def down(blob):
    a=blob.index(b'template <Fmt F, int TB, bool kCluster, bool ')
    return blob[a:blob.index(b'// The down projection of a wide call',a)]
assert down(source['release.cu']) in source['decode.cuh']
assert down(source['parent.cu']).replace(b'down_mma_kernel',b'baseline_mma') in source['decode.cuh']
for sm in ('75','86','89','120a'):
    rows=list(csv.DictReader(open(root/'audit'/('audit'+sm+'.csv'))))
    new=[r for r in rows if r['status']=='new']
    assert len(rows)=={'75':70,'86':126,'89':126,'120a':118}[sm]
    assert all(r['before_sha256']==r['after_sha256'] for r in rows if r not in new)
    assert len(new)==(5 if sm in ('86','89')else 0)
    if new:
        assert sum(r['kernel']=='__cuda_sm70_shflsync_idx_p' for r in new)==1
        short=[r for r in rows if re.search(r'down_mma_kernel.*FmtE0ELi[1248]ELb0ELb[01]EEE',r['kernel'])]
        assert len(short)==8 and all(r['kit']=='match'for r in short)
def parse(path,reps,arms):
    x=collections.defaultdict(dict)
    for r in csv.DictReader(open(path,encoding='utf-8')):
        key=r['phase'],int(r['T']),r['cache'],r['label']
        assert r['hidden']=='2048' and int(r['trial'])not in x[key]
        x[key][int(r['trial'])]=float(r['us'])
    assert len(x)==32*(len(arms)+1)
    def pair(k):
        v=x[k]
        assert set(v)==set(range(2*reps)) and all(a>0 and math.isfinite(a)for a in v.values())
        return [(v[n]+v[n+1])/2 for n in range(0,2*reps,2)]
    for phase in ('down','mix'):
        for cache in ('cold','warm'):
            for t in range(1,9):
                key=phase,t,cache
                a=pair((*key,'stock'))
                reg=[pair((*key,n))for n in arms if n in ('a2','a3','reg2','reg3')]
                best=[min(v)for v in zip(a,*reg)]
                for arm in arms:
                    b=pair((*key,arm))
                    assert all(i>0 for i in a+b)
                    yield phase,t,cache,arm,median(a),median(b),median(i/j for i,j in zip(a,b)),median(i/j for i,j in zip(best,b)),sum(i>j for i,j in zip(a,b))
stages=[
    ('second',8,'red pre warp rp rw rw2 rp2'),
    ('third',8,'a2 r2 p2 w2 pr2 wr2 a3 r3 p3 w3 pr3 wr3'),
    ('release',13,'reg2 reg3 pr2 wr2 wr3 release'),
    ('final',13,'reg2 reg3 pr2 wr2 wr3 pr3 release')]
sys.stdout.reconfigure(newline='')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('stage gpu phase t cache arm old_us new_us speedup best_reg_speedup pairs_won pairs sms old_one_wave'.split())
for stage,reps,options in stages:
    arms=options.split()
    data=unpack(stage)
    assert data['manifest.json']==source['manifest.json']
    if stage=="final":assert sorted(p.name for p in (root/"raw"/stage).iterdir()if p.is_dir())==['RTX_3060', 'RTX_3070', 'RTX_3080', 'RTX_3090', 'RTX_4060_Ti', 'RTX_4070_Ti', 'RTX_4080S', 'RTX_4090']
    for path in sorted((root/'raw'/stage).glob('*/run.csv')):
        gpu=path.parent.name
        info=path.with_name('test.log').read_text()
        assert path.with_name('test.rc').read_text().strip()=='0'
        assert info.count("PASS mix T=")==8 and info.count("PASS down T=")==8
        assert 'PASS codes=67108864' in info and 'verified q6dn.bin' in info and 'verified q6up.bin' in info
        assert 'FAIL' not in info and 'pdl=0' in info
        assert info.count('PASS ')==17
        sms=int(re.search(r'sms=(\d+)',info).group(1))
        for phase,t,cache,arm,a,b,r,c,w in parse(path,reps,arms):
            out.writerow([stage,gpu,phase,t,cache,arm,f'{a:.6f}',f'{b:.6f}',f'{r:.8f}',f'{c:.8f}',w,reps,sms,int(sms*2>=144)])
