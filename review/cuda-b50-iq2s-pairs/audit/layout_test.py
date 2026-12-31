from itertools import product
for S,V,M,groups in product((False,True),(False,True),(False,True),range(1,17)):
    n=8*groups
    W=36 if S else 32
    dst_c=[-1]*(W*n)
    dst_h=[-1]*(4*n)
    dst_s=[-1]*n
    for p in range(n):
        g,r=p%groups,p//groups
        j=8*g+r if M else p
        for q in range(W):
            i=p*W+q
            if V:
                if S:
                    z=j&7
                    out=(j//8)*288 + (32*z+q if q<32 else 256+(16*((q-32)//2)+2*z+(q&1) if M else 4*z+q-32))
                else: out=32*j+(q&16)+8*(q&1)+((q&15)//2)
            else: out=i
            assert dst_c[out]==-1
            dst_c[out]=i
        dst_s[j]=p
        for i in range(4):
            t=32*g+16*(i//2)+2*r+(i&1) if M else 4*p+i
            dst_h[t]=4*p+i
    for row,k in product(range(8),range(0,groups*256,32)):
        h,b=(k>>7)&1,(k>>6)&1
        g=k>>8
        i=row*groups+g
        t=g
        z=row&7
        j=(8*t+z) if M else i
        sh=(16*t+8*h+z) if M else (2*i+h)
        assert dst_s[j]==i
        assert dst_h[2*sh:2*sh+2]==[4*i+2*h,4*i+2*h+1]
        if not V: continue
        if not S:
            sel=32*j+16*h+8*b
            assert dst_c[sel:sel+8]==[32*i+16*h+2*w+b for w in range(8)]
        else:
            lane=j&7
            cb=(j>>3)*288
            sel=cb+32*lane+16*h+8*b
            assert dst_c[sel:sel+8]==[36*i+16*h+8*b+w for w in range(8)]
            qh=8*h+lane if M else 2*lane+h
            assert dst_c[cb+256+2*qh:cb+256+2*qh+2]==[36*i+32+2*h,36*i+32+2*h+1]
print('PASS 2 formats x 4 variants x 16 K widths x 8 rows, all quarter steps and code, meta, scale references')
