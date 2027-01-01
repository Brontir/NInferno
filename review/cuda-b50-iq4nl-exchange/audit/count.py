from collections import Counter
import re,sys,subprocess
r=subprocess.Popen(['cuobjdump','--dump-sass',sys.argv[1]],stdout=subprocess.PIPE)
section=None
t={}
for b in r.stdout:
    x=b.decode()
    if 'Function : 'in x:
        x=x.split('Function : ',1)[1]
        section=None
        if '10iq4nl_rowsE'in x:section=sys.argv[2]
        elif '15moe_gemm_kernelINS1_7generic13Ggml32Decoder' in x:section='A'
        elif '10Iq4NlPairsELi4ELNS2_5StageE2ELb0E' in x:section='W'
        if section:
            assert section not in t
            t[section]=Counter()
    elif section:
        m=re.search(r'/\*[0-9a-f]{4,}\*/\s+(?:@!?[a-zA-Z0-9]+ )?([A-Z][\w.]*)\s',x)
        if m:t[section][m[1]]+=1
assert not r.wait() and set(t)=={'A','W',sys.argv[2]}
print('arm,opcode,static_count')
for k in sorted(t):
    for op,n in sorted(t[k].items()):print(k,op,n,sep=',')
