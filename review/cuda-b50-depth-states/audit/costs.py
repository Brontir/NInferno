from audit_live import read
from pathlib import Path
import csv
with open('control.csv','w',newline='')as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow('arch arm kernels bytes'.split())
 for arch,tag in [(86,'86'),(89,'89'),(120,'')]:
  s=read('cpe'+tag+'rep.obj')
  out='depth_mix_out_kernel'
  def control(u,exact):
    return out+f'_liveILi{u}ELb{int(exact)}EE'
  def sums(u):return {'depth_mix_sums_kernelILi'+str(u)+f'ELi{q}EE'for q in (1,4)}
  base={out}|sums(12)|sums(6)
  h=base|sums(2)|sums(4)|{control(u,False)for u in (2,4,6)}
  t=h-{control(4,False)}|sums(3)|sums(5)|{control(u,True)for u in (2,3,4,5)}
  for arm,keys in [('A',base),('H',h),('T',t)]:
   w.writerow([arch,arm,len(keys),sum(len(s[k])for k in keys)])
