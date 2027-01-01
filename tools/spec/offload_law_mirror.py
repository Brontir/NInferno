#!/usr/bin/env python3
"""The expert offload's miss price (src/spec/offload_price.cpp, #1570) on the synthetic Qwen4-like
pair tests/test_spec_offload_price.cpp prices: prints the one-request gains at three cache fractions
and the joint verify's gains at four requests, the numbers the test expects. Rerun it after any
change to the law's constants and copy its output into the test (never type them by hand)."""
import math
# src/spec/moe_spread.h moe_call_spread
def spread(used, E, rows, C): p=used/E; n=C*max(1,rows)**0.77; a=0.82; b=a*(1/p-1); L=math.lgamma; return (1-math.exp(L(b+n)-L(b)+L(a+b)-L(a+b+n)))/p
SHARE,POWER,GROWTH,DRAFTER,ADDED,ADDEDGROWTH=0.463,2.62,0.474,2.48,1.406,0.219 # src/spec/offload_price.h kOffloadMisses, kOffloadMissAdded, kOffloadMissAddedGrowth
def share(c, C, added, times=1): return 0 if c>=1 else 1-math.exp(-times*C**GROWTH*SHARE*(-math.log(c))**POWER*((1-added)+added*ADDED*C**ADDEDGROWTH))
def callbytes(xb, E, used, rows, C, c, times=1): s=spread(used,E,rows,C); return xb/E*used*s*share(c,C,1-spread(used,E,1,C)/s,times)
T=dict(b=1.6e9,p=2.8e9,xb=21.15e9,xp=32.2e9,E=256,u=8); M=dict(xb=0.53e9,E=256,u=8)
plain=3.7e-3 # the test's plain step, in this card's seconds
def miss_s(k, C, c, link, drafted=None):
    d=k if drafted is None else drafted
    m=callbytes(T['xb'],T['E'],T['u'],1+d if k>0 else 1,C,c)
    if k>0: m+=k*callbytes(M['xb'],M['E'],M['u'],1,C,c,DRAFTER)
    return m/link
rows={0:(1,1),1:(1.75,1.15),2:(2.27,1.25),3:(2.59,1.35)}
for c in (0.416,0.9,1.0):
    steps={k:miss_s(k,1,c,25e9)/plain for k in rows}
    g={k:(rows[k][0]/(rows[k][1]+steps[k]))/(1/(1+steps[0])) for k in rows if k}
    print("c",c,"steps",{k:round(v,3) for k,v in steps.items()},"gains",{k:round(v,3) for k,v in g.items()})
# Joint scale at C4 (test numbers): scale' = r1/rc
pl=plain; js={1:0.85,2:0.80,3:0.75}; one={1:1.15,2:1.25,3:1.35}; pss=1.5; c=0.416
for k in (1,2,3):
    r1=(one[k]*pl+miss_s(k,1,c,25e9))/(pl+miss_s(0,1,c,25e9))
    rc=(one[k]/js[k]*pl*pss+miss_s(k,4,c,25e9))/(pl*pss+miss_s(0,4,c,25e9))
    tpr=10000/int(10000/rows[k][0])
    print("C4 k",k,"scale",round(r1/rc,3),"gain4",round(tpr/r1*(r1/rc),3))
