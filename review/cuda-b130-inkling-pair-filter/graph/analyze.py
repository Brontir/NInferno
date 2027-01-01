from pathlib import Path
import csv,sys,collections
def count(p):
    rows=collections.defaultdict(collections.Counter)
    for exact,n,i,gx,gy,gz,bx,by,bz,name in csv.reader(Path(p).open()):
        c=rows[int(exact),int(n)]
        c['all']+=1
        for k in ['expert_filter_kernel','combine_pairs_kernel','conv_kernel','moe_gemm_kernel','step_tile_kernel']:
            if k in name:c[k]+=1
    return rows
a,b=map(count,sys.argv[1:3])
print('exact,t,base,new,saved,old_pairs,new_pairs,old_conv,new_conv,fused')
ok=True
for k in sorted(a):
    x,y=a[k],b[k]
    n=x['all']-y['all']
    c=y['expert_filter_kernel']
    print(*k,x['all'],y['all'],n,x['combine_pairs_kernel'],y['combine_pairs_kernel'],x['conv_kernel'],y['conv_kernel'],c,sep=',')
    ok &= n==c==x['combine_pairs_kernel']-y['combine_pairs_kernel']==x['conv_kernel']-y['conv_kernel']
assert a.keys()==b.keys()=={(e,t)for e in (0,1)for t in range(1,9)}
assert ok
