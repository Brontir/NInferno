from pathlib import Path
import csv,sys,statistics as st,collections
root=Path(__file__).parent
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(('kit','card','model','T','hot','arm','pairs','stock_us','candidate_us','speedup','p10','p90','wins','seed'))
for card,sm,pdl in [('RTX_3090','86',0),('RTX_4090','89',0),('RTX_5090','120a',1)]:
    folder=root/'raw'/card
    log=(folder/'test.log').read_text()
    if 'PASS 32 byte comparisons, stable CPU slots and exact ties' not in log:raise ValueError('failed byte test')
    if f'PASS rt32 {sm} 40 170914' not in log:raise ValueError('incomplete run')
    groups=collections.defaultdict(list)
    for r in csv.DictReader((folder/'run.csv').open()):
        assert (r['model'],r['h'],r['e'],r['nodes'],r['arm'],r['seed'],int(r['pdl']))==('qwen','2048','256','32','P','170914',pdl)
        t,hot,n,rev=(int(r[x]) for x in ('t','hot','sample','reverse'))
        assert t in (3,4) and hot in (0,1) and n==len(groups[t,hot]) and rev==(n+1)%2
        a=(float(r['a1_us'])+float(r['a2_us']))*.5
        b=(float(r['b1_us'])+float(r['b2_us']))*.5
        assert min(a,b)>0
        groups[t,hot].append((a,b,a/b))
    if len(groups)!=4:raise ValueError('missing cells')
    for (t,hot),vals in sorted(groups.items()):
        if len(vals)!=40:raise ValueError((card,t,hot,'incomplete'))
        a,b,v=zip(*vals)
        p=st.quantiles(v,n=10,method='inclusive')
        writer.writerow(['chain3',card,'qwen',t,hot,'P',len(a),*['%.6f'%x for x in (st.median(a),st.median(b),st.median(v),p[0],p[-1])],sum(x>1 for x in v),170914])
