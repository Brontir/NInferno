from pathlib import Path
import sys,csv,statistics as st,collections
root=Path(__file__).parent
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(('kit','card','model','T','hot','arm','pairs','stock_us','candidate_us','speedup','p10','p90','wins','seed'))
for file in sorted((root/'raw').glob('*/*/run.csv')):
    kit,card=file.parts[-3:-1]
    log=file.with_name('test.log').read_text()
    if kit=='check':
        if 'PASS standalone and FP64 oracle' not in log:raise ValueError('scoped oracle failed')
        continue
    count=32 if kit=='chain2' else 1280
    if f'PASS {count} byte comparisons, stable CPU slots and exact ties' not in log:raise ValueError('failed byte test')
    if 'PASS rt32 ' not in log:raise ValueError('not completed')
    groups=collections.defaultdict(list)
    for r in csv.DictReader(file.open()):
        a=(float(r['a1_us'])+float(r['a2_us']))*.5
        b=(float(r['b1_us'])+float(r['b2_us']))*.5
        assert min(a,b)>0
        groups[r['model'],r['t'],r['hot'],r['arm'],r['seed']].append((a,b,a/b))
    if len(groups)!={'pilot':40,'stripes':40,'hold':32,'chain2':4}[kit]:raise ValueError('missing cells')
    for (*cols,seed),vals in sorted(groups.items()):
        n={'pilot':16,'stripes':16,'hold':24,'chain2':40}[kit]
        if len(vals)!=n:raise ValueError((kit,card,cols,'incomplete'))
        a,b,v=zip(*vals)
        p=st.quantiles(v,n=10,method='inclusive')
        out.writerow([kit,card,*cols,len(a),*['%.6f'%x for x in (st.median(a),st.median(b),st.median(v),p[0],p[-1])],sum(x>1 for x in v),seed])
