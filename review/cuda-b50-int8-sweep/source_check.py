"""Check both original trees, stock controls, unconditional comparison and tested guard."""
from pathlib import Path
import tempfile,hashlib,tarfile,sys,re,subprocess as sp
base={'guard_master':'97513f1a08a501c3010e311c90224093be2b6a60','guard_2437':'6a3f5211afb4ed2c7f1b57866138cbff82d4e831'}
repo=Path(sys.argv[1]).resolve(); assets=Path(__file__).parent.resolve()
codec='src/ops/softmax_attention/dense/causal_cache/int8/prompt_codec.cuh'
for kit,rev in base.items():
    def get(n):
        return sp.check_output(['git','show',rev+':'+n],cwd=repo).replace(b'\r\n',b'\n')
    with tarfile.open(assets/'kits'/(kit+'.tgz')) as f:
        files={x.name:f.extractfile(x).read() for x in f if x.isfile()}
    original=get(codec)
    stock=files['stock.cuh'].decode().replace('StockCodec','Int8PromptCodec').replace('stock_int8_','int8_')
    if stock.split()!=original.decode().split():raise RuntimeError('stock mismatch')
    b=files['pilot.cuh'].decode().replace('AllMaximumCodec','Int8PromptCodec').replace('all_int8_','int8_')
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/codec
        path.parent.mkdir(parents=True,exist_ok=True)
        for data,patch in [(original,kit+'-source.patch'),(b.encode(),'guard_master-follow.patch')]:
            path.write_bytes(data)
            sp.run(['git','apply',str(assets/patch)],cwd=d,check=True)
            result=path.read_bytes().replace(b'\r\n',b'\n')
            if result!=files[codec]:raise RuntimeError(('candidate differs',kit,patch))
        path.write_bytes(b.encode())
        sp.run(['git','apply','--include='+codec,str(assets/'follow-up.patch')],cwd=d,check=True)
        def tokens(src):return re.sub(br'//[^\r\n]*',b'',src).split()
        if tokens(path.read_bytes())!=tokens(files[codec]):raise RuntimeError('follow-up code differs')
    count=0
    for n,v in files.items():
        if not n.startswith(('include/','src/')) or n==codec:continue
        if get(n)!=v.replace(b'\r\n',b'\n'):raise RuntimeError(n)
        count+=1
    print(kit,rev,'stock, proposed, previous and',count,'unchanged tracked headers verified')
