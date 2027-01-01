from pathlib import Path
import math,csv,statistics as st,sys,re,io,collections as c,hashlib,tarfile,subprocess
root=Path(__file__).resolve().parent
def gm(items):return math.exp(st.mean(math.log(x)for x in items))
def med(items):return st.median(items)
def sha(b):return hashlib.sha256(b).hexdigest()
def expected(part):
    cases=([(3,1,16,2),(4,1,16,2),(2,1,16,2),(4,4,16,2),(1,1,16,2),(8,1,16,2)] if part in (1,3) else
        [(5,1,24,4),(5,4,24,4),(6,1,8,2),(7,4,8,2),(8,1,16,4),(8,4,16,4)])
    if part==4:cases=[(w,8,16,2)for w in (1,3,4)]+[(w,4,24,4)for w in (1,3,4,8)]
    checks=set()
    timed=set()
    for w,b,h,v in cases:
        for n in ((191,1511,4099,8241,21859,33113)if part!=4 else (63,129,257,511,1021,2047,4093,8179)):
            timed.add((h,v,b,0,w,n))
        if b>1:
            for n in ((421,2017)if part==4 else(8217,)):timed.add((h,v,b,1,w,n))
        checks.update({(h,v,b,1,w,65),(h,v,b,1,w,129),(h,v,b,2,w,67)})
    return checks|timed,timed
def check(path):
    part=['','confirm','other','native','served'].index(path.parent.name)
    seed=97729 if part==4 else 95717
    checks,timed=expected(part)
    log=(path/'test.log').read_text('utf8')
    assert 'append oracle=2097152 mismatches=0 reserved=0' in log,path
    assert f'seed {seed} samples 8'in log,path
    assert not re.search(r'ERROR|mismatch row=|FAIL',log)
    sms=int(re.search(r'SMS (\d+)',log).group(1))
    seen={}
    for entry in re.findall(r'OK h=(\d+) kv=(\d+) b=(\d+) w=(\d+) n=(\d+) splits=(\d+) kind=(\d+)',log):
        h,v,b,w,n,s,k=map(int,entry);key=(h,v,b,k,w,n)
        assert s>0 and key not in seen
        seen[key]=s
    assert set(seen)==checks,(path,set(seen)^checks)
    rows=c.defaultdict(dict)
    for r in csv.DictReader((path/'run.csv').read_text('utf8').splitlines()):
        f=float(r['forward_us']);b=float(r['reverse_us'])
        assert min(f,b)>0 and math.isfinite(f*b)
        assert int(r['sms'])==sms and int(r['seed'])==seed
        key=tuple(int(r[x])for x in ('q_heads','kv_heads','batch','kind','width','keys'))
        assert seen[key]==int(r['splits'])
        assert int(r['nodes'])==(12 if int(r['keys'])<=8192 else 4)
        p=rows[key].setdefault(int(r['trial']),{})
        assert r['arm']not in p
        p[r['arm']]=math.sqrt(f*b)
    assert set(rows)==timed
    for key,cell in rows.items():
        h,v,b,k,w,n=key
        assert sorted(cell)==list(range(8))
        x=list(cell.values())
        assert all(''.join(sorted(o))=='ABCD' for o in x)
        # Use the compiled architecture, not the board name, for score eligibility.
        targets={int(k)for k in re.findall(r"for 'sm_([0-9]+)[af]?'",log)}
        assert len(targets)==1,targets
        sm=next(iter(targets))
        changed=bool(80<=sm<89 and w*h//v<=32)
        row=dict(part=part,gpu=path.name,sm=sm,h=h,kv=v,batch=b,kind=k,width=w,keys=n,splits=seen[key],striped=int(changed))
        row.update({a:med(o[a]for o in x)for a in 'ABCD'})
        for a,b in [('A','B'),('A','C'),('A','D'),('B','D'),('C','D')]:
            row[b+'vs'+a]=med(o[a]/o[b]for o in x)
        row['DvsABC']=med(min(o[y]for y in 'ABC')/o['D']for o in x)
        row['min_trial']=min(o['A']/o['D']for o in x)
        row['save_us']=med(o['A']-o['D']for o in x)
        yield row
def write(rows):
    out=[]
    for row in rows:
        if not out:out.append(','.join(row))
        out.append(','.join(f'{v:.8f}'if isinstance(v,float)else str(v)for v in row.values()))
    return '\n'.join(out)+'\n'
def summaries(rows):
    ratios=[r['DvsA'] for r in rows]
    return (len(rows),sum(x>=1.05 for x in ratios),sum(x<1 for x in ratios),sum(x<.98 for x in ratios),min(ratios),gm(ratios))
def overview(rows):
    for p in (1,2,3,4):
        for gpu in sorted({r['gpu']for r in rows if r['part']==p}):
            sub=[r for r in rows if r['gpu']==gpu and r['part']==p]
            n,ok,bad,worse,lo,ratio=summaries(sub)
            print(p,gpu,n,ok,bad,worse,f'low={lo:.3f} gm={ratio:.3f} append={gm(x["BvsA"]for x in sub):.3f} score={gm(x["CvsA"]for x in sub):.3f}',file=sys.stderr)
            if p in (1,3):
                for w,b in [(1,1),(2,1),(3,1),(4,1),(4,4),(8,1)]:
                    a=[x for x in sub if x['width']==w and x['batch']==b and not x['kind']]
                    print(f' T{w} B{b}',*(f'{x["DvsA"]:.3f}'for x in a),f'8K+={gm(x["DvsA"]for x in a if x["keys"]>8192):.3f} savings={st.mean(x["save_us"]for x in a if x["keys"]>8192):.3f}',file=sys.stderr)
def gather():
    return [row for phase in ('confirm','other','native','served')for path in sorted((root/'samples'/phase).glob('RTX_*'))for row in check(path)]

if __name__=='__main__':
    data=gather()
    assert len(data)==107*len({x['gpu']for x in data})and data
    for group in ('confirm','served'):
        with tarfile.open(root/'kits'/(group+'.tgz'))as tf:
            files={m.name:tf.extractfile(m).read()for m in tf if m.isfile()}
            assert dict((l[66:],l[:64])for l in files['files.sha256'].decode().splitlines())=={n:sha(b)for n,b in files.items()if n!='files.sha256'}
        for d in (root/'samples'/group).glob('RTX_*'):
            assert (d/'test.rc').read_text().strip()=='0'
    for k in sorted(set(r['gpu']for r in data)):
        rows=[r for r in data if r['gpu']==k]
        for tag,sub in [('all',rows),('stripes',[r for r in rows if r['striped']]),('batch',[r for r in rows if r['part']==4])]:
            print(k,tag,summaries(sub),gm(r['A'] for r in sub),gm(r['D']for r in sub),file=sys.stderr)
    print('pooled',summaries(data),file=sys.stderr)
    print(write(data),end='')
