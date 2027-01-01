#!/usr/bin/env python3
"""Regenerate all ABBA cells from complete exported CUDA-event logs."""
import csv,math,re,sys
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean as gm
root=Path(__file__).parent
rows={}
checks={}
fmt=lambda x:format(x,'.8f')
expected={'folded':{'H'}}
def bundle(kind,gpu,d):
    assert kind=='folded'
    log=(d/'test.log').read_text()
    assert int((d/'test.rc').read_text())==0
    assert 'FAIL' not in log and 'MISMATCH' not in log
    assert 'PASS prompt T=35 slots=32 parts=1 rows=1152 gate+half+up words=967680 route=iq_prompt_up' in log
    assert 'PASS prompt T=67 slots=64 parts=2 rows=1152 gate+half+up words=1852416 route=iq_prompt_up' in log
    for name in ('master.inc','prompt.inc','baseline.inc','src/ops/moe/moe_gemm_ggml_iq3xxs_frag.cu','src/ops/moe/moe_iq_prompt_up.cuh','src/ops/moe/moe_step_tile.cuh'):
        assert f'{name}: OK' in log
    sums=re.findall(r'cases=(\d+) checks=(\d+) mismatches=(\d+)',log)
    assert sums and all(b=='0' for _,_,b in sums)
    assert len(sums)==(8 if kind in ('confirm','certified','folded')else 5), (gpu,sums)
    if kind in ('certified','folded'):
        helpers=0 if 'sm=120' in log else 2
        for f in (1152,128):
            for reloc in (0,1):
                assert f'PASS route: 1 exact match, 10 controls, helpers={helpers}, E=128 K=2304 rows={f} relocated={reloc}' in log
    if kind=='folded':
        for sha in ('ee345d2a3a5e07dc0bc75e8b3ab5eee285b99ea0d8735a7961e629449a3f3db6','53b3847dce67e0ea80db001d3e279d20869d30e55965f5717cca51ca27ad11df','b4674738cfa5710c7b2eaee71e7044d8af4ff71a63c125980e4a8b65175b6a7f'):
            assert sha in log,(gpu,sha)
    checks[kind,gpu]=sum(int(c)for _,c,_ in sums)
    g=defaultdict(dict)
    for r in csv.DictReader(open(d/'run.csv',newline='')):
        assert (r['real'],r['fmt'],r['h'],r['f'],r['base'],r['warm'])==('ink','0','2304','1152','A','0')
        assert r['layout']in ('plain','relocated') and int(r['hot']) in (0,1) and int(r['skew']) in (0,30)
        t,hot,skew,seed,j=map(int,(r['t'],r['hot'],r['skew'],r['seed'],r['sample']))
        case='relocated' if r['layout']=='relocated'else 'repeat'if hot else 'skew'if skew else 'scatter'
        tag=case,t,seed,r['arm']
        assert j not in g[tag]
        us=lambda z:(float(r[z+'1_us'])+float(r[z+'2_us']))*.5
        a,b=us('a'),us('b')
        assert a>0 and b>0 and math.isfinite(a+b)
        g[tag][j]=(a,b)
    seeds={k[2]for k in g}
    assert len(seeds)==1
    seed=next(iter(seeds))
    ts=[1,2,3,4,6,8,12,16,32]if kind in ('confirm','certified','folded')else [1,3,4,8,16]
    routes=['scatter','skew','repeat']+(['relocated']if kind in ('confirm','certified','folded')else [])
    assert set(g)=={(route,t,seed,arm)for t in ts for route in routes for arm in (expected[kind]if route!='relocated'else ['H'])}
    for (case,t,seed,arm),v in sorted(g.items()):
        n=len(v)
        assert n==9 and seed==64911 and sorted(v)==list(range(n))
        a,b=zip(*v.values())
        r=[x/y for x,y in v.values()]
        rows[kind,gpu,seed,case,t,arm]=(n,median(a),median(b),median(r),sum(q>1 for q in r),median(abs(x-median(r))for x in r))
for d in sorted((root/'raw').glob('*/*')):
    if d.is_dir():bundle(d.parent.name,d.name,d)
assert rows
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('step device seed routing t arm samples A_us B_us speedup wins ratio_mad'.split())
for tag,(n,a,b,ratio,w,m) in sorted(rows.items()):
    out.writerow([*tag,n,fmt(a),fmt(b),fmt(ratio),w,fmt(m)])
for k,gpu in sorted(checks):
    arms=sorted(expected[k])
    for arm in arms:
        bycell={(case,t):v for (step,board,seed,case,t,c),v in rows.items() if step==k and board==gpu and c==arm}
        ratios=[v[3]for tag,v in bycell.items() if tag[0]!='relocated']
        v34=[v for tag,v in bycell.items() if tag[0]!='relocated'and tag[1]in(3,4)]
        med34=median(v[1]for v in v34),median(v[2]for v in v34)
        print(k,gpu,arm,'cells',len(ratios),'GM %.4f 3-4 %.4f min %.4f med34 %.2f->%.2f us' %(gm(ratios),gm(v[3]for v in v34),min(ratios),*med34),'over5',sum(x>=1.05 for x in ratios),file=sys.stderr)
        if k in ('certified','folded'):
            rel=gm(v[3]for tag,v in bycell.items()if tag[0]=='relocated')
            cells=[v for tag,v in bycell.items()if tag[0]!='relocated']
            print('details',k,gpu,'GM %.3f -> %.3f us, T3/4 %.3f -> %.3f us, relocated %.4fx, worst MAD %.5f, wins %d/%d'%(gm(v[1] for v in cells),gm(v[2]for v in cells),gm(v[1]for v in v34),gm(v[2]for v in v34),rel,max(v[5]for v in cells),sum(v[4]for v in cells),sum(v[0]for v in cells)),file=sys.stderr)
print('BF16 comparisons',sum(checks.values()),checks,file=sys.stderr)
