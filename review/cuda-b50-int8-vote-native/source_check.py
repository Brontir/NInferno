"""Verify the standalone prompt replay against its parent source and supplied overlay."""
from pathlib import Path
import tempfile,hashlib,tarfile,sys,re,subprocess as sp
root=Path(sys.argv[1]).resolve(); assets=Path(__file__).parent.resolve()
base='6a3f5211afb4ed2c7f1b57866138cbff82d4e831'
def get(name):
    return sp.check_output(['git','show',base+':'+name],cwd=root).replace(b'\r\n',b'\n')
jar,=(assets/'kits').glob('*.tgz')
kind='fp8' if jar.stem=='final' else 'int8'
codec='src/ops/softmax_attention/dense/causal_cache/'+kind+'/prompt_codec.cuh'
with tarfile.open(jar) as f:
    files={k.name:f.extractfile(k).read() for k in f if k.isfile()}
old=get(codec)
name=kind.capitalize()+'PromptCodec'
stock=files['stock.cuh'].decode().replace('StockCodec',name).replace('stock_'+kind+'_',kind+'_').replace('stockFp8','kFp8')
if stock.split()!=old.decode().split():raise RuntimeError('stock source mismatch')
with tempfile.TemporaryDirectory() as d:
    code=Path(d)/codec
    code.parent.mkdir(parents=True,exist_ok=True)
    code.write_bytes(old)
    with tarfile.open(assets/'overlay.tgz') as f:
        sp.run(['git','apply','-'],input=f.extractfile('overlay.patch').read(),cwd=d,check=True)
    proposed=code.read_text('utf8')
    if kind=='fp8':
        gate=re.compile(r'^#if NINFERNO_SM120_BLOCK_SCALED_MMA\n(.*?)^#else\n(.*?)^#endif\n',re.M|re.S)
        if len(gate.findall(proposed))!=2:raise RuntimeError('FP8 guard count')
        original=gate.sub(lambda m:m.group(2),proposed)
        if original.split()!=old.decode().split():raise RuntimeError('fallback changed')
        proposed=gate.sub(lambda m:m.group(1),proposed)
    if proposed.split()!=files[codec].decode().split():raise RuntimeError('candidate source mismatch')
count=0
for n,b in files.items():
    if not n.startswith(('include/','src/')) or n==codec:continue
    if get(n)!=b.replace(b'\r\n',b'\n'):raise RuntimeError(n)
    count+=1
print(kind,'baseline, overlay and',count,'unchanged tracked headers verified')
