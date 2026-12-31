from pathlib import Path
import csv,re,sys,collections,statistics,math
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(('kit','card','arm','pattern','T','jobs','nodes','pairs','stock_us','candidate_us','speedup','p10','p90','wins','seed'))
for file in sorted((root/'raw').glob('*/*/run.csv')):
    kit,card=file.parts[-3:-1]
    label,arms={'live2':('live','DFHLMNOPQRS'),'warp':('warp','DFHUVWXYZ'),'overlay':('overlay','BUVLMNO')}[kit]
    log=file.with_name('test.log').read_text()
    if 'PASS '+label not in log:raise ValueError((kit,card,'failed'))
    checks=re.findall('cases=(\\d+) checks=(\\d+) mismatches=(\\d+)',log)
    if not all(c=='0' for _,_,c in checks) or ('56',str(56*len(arms)),'0') not in checks:raise ValueError('checks')
    if kit!='live2'and checks.count(('24',str(24*len(arms)),'0'))!=4:raise ValueError('partial wave checks')
    hist=re.findall(r'^T=(\d+) jobs=(\d+) hist ([\d ]+)$',log,re.MULTILINE)
    assert len(hist)==21
    order={}
    for i,(t,jobs,bins) in enumerate(hist):
        v=list(map(int,bins.split()))
        assert len(v)==8 and sum(v)==int(jobs)and sum((j+1)*n for j,n in enumerate(v))==8*int(t)
        order[('scatter','skew48','repeat')[i//7],int(t)]=int(jobs)
    groups=collections.defaultdict(list)
    for r in csv.DictReader(file.open()):
        assert (r['fmt'],r['h'],r['f'],r['warm'],r['base'],r['real'])==('3','2048','512','0','A','1')
        pattern={('0','0'):'scatter',('0','48'):'skew48',('1','0'):'repeat'}[r['hot'],r['skew']]
        t=int(r['t'])
        assert order[pattern,t]==int(r['jobs'])and r['arm'] in arms and t in (5,6,8,12,16,24,32)
        a=(float(r['a1_us'])+float(r['a2_us']))*.5
        b=(float(r['b1_us'])+float(r['b2_us']))*.5
        assert min(a,b)>0
        vals=groups[r['arm'],pattern,t,r['jobs'],r['nodes'],r['seed']]
        assert len(vals)==int(r['sample'])
        vals.append((a,b,a/b))
    if len(groups)!=len(arms)*21:raise ValueError((kit,card,'missing cells'))
    for (*cols,seed),vals in sorted(groups.items()):
        if len(vals)!=7:raise ValueError((kit,card,cols,'incomplete'))
        a,b,v=zip(*vals)
        p=statistics.quantiles(v,n=10,method='inclusive')
        writer.writerow([kit,card,*cols,len(a),*['%.6f'%x for x in (statistics.median(a),statistics.median(b),statistics.median(v),p[0],p[-1])],sum(x>1 for x in v),seed])
