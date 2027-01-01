from collections import Counter
states=1
counts=Counter()
for i,layer in enumerate(list(range(6))+list(range(6,18))*3+list(range(18,24))):
 if layer==6:states=2
 if i>=18 and i<42:counts[2,4]+=1
 if layer!=0:counts[states,3 if layer%6==5 else 1]+=1
 if layer%6==0:states+=1
 counts[states,1]+=1
counts[states,1]+=1
print(counts,sum(counts.values()),sum(v*s*q for (s,q),v in counts.items()))
