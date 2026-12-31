from collections import Counter
import re,sys,subprocess
for name in sys.argv[1:]:
    fn=None;data={}
    p=subprocess.Popen(['cuobjdump','-sass',name],stdout=subprocess.PIPE)
    for line in p.stdout:
        if b'Function :' in line:
            m=re.search(rb'causal_prompt_kernel.*?(StockCodec|Int8PromptCodec|Fp8PromptCodec)ELi\d+ELi\d+ELb([01])E.*?GeometryILi256ELi16ELi2',line)
            fn=(m[1].decode(),'parallel' if m[2]==b'1' else 'sweep') if m else None
            if fn:data[fn]=Counter()
        if fn:
            m=re.search(rb'/\*[0-9a-fA-F]+\*/\s+(?:@\S+\s+)?([A-Z0-9]+)',line)
            if m:data[fn][m[1].decode()]+=1
    assert p.wait()==0 and len(data)==4
    for k,t in sorted(data.items()):
        print(name,k,sum(t.values()),' '.join(x+'='+str(t[x]) for x in ('SHFL','REDUX','REDUXU','PRMT','SHF','LOP3','HMUL2','LDL','STL')))
