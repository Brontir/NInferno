"""Rebuild selected Down translation units and the three fixtures with one nvcc."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('base',type=Path,help='checkout of 1283a480a')
parser.add_argument('proposed',type=Path,help='checkout of the paired Down branch')
parser.add_argument('sm',choices=['86','89','120a'])
options=parser.parse_args()
sm=options.sm
flags=['nvcc','-std=c++20','-O3','-DNDEBUG','-lineinfo','-arch=sm_'+sm,
       '-DNINFERNO_BUILD_ARCH='+sm.rstrip('a'),'-DNINFERNO_BUILD_ARCH_LABEL="'+sm+'"',
       '-Xptxas=-v','-rdc=true','-c']
if sm.endswith('a'):
    flags+=['-DNINFERNO_BUILD_ARCH_SPECIFIC']
else:
    flags+=['-DNINFERNO_WITHOUT_NVFP4']
if os.name=='nt':
    flags+=['-Xcompiler=/Zc:preprocessor']
def build(tree,source,obj,generated):
    args=flags+['-I'+str(tree/'include'),'-I'+str(tree/'src'),'-I'+str(generated),str(tree/source),'-o',str(obj)]
    subprocess.run(args,stdout=sys.stderr,stderr=sys.stderr,check=True)
    return str(obj)
with tempfile.TemporaryDirectory() as td:
    work=Path(td)
    fixtures=[]
    for kit in ['wide','iq4xs','q4proof']:
        dest=work/kit
        with tarfile.open(root/'kits'/(kit+'.tgz'),'r:gz') as archive:
            checks=archive.extractfile('files.sha256').read().decode()
            for row in checks.splitlines():
                digest,name=row.split('  ')
                path=(dest/name).resolve()
                if not path.is_relative_to(dest.resolve()):
                    raise ValueError('invalid member')
                body=archive.extractfile(name).read()
                if hashlib.sha256(body).hexdigest()!=digest:
                    raise ValueError('kit modified')
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(body)
        fixtures.append(build(dest,'main.cu',work/(kit+'.obj'),dest/'generated'))
    command=[sys.executable,str(root/'sass.py'),'--kits',*fixtures]
    for phase,tree in [('base',options.base),('proposed',options.proposed)]:
        command.append('--'+phase)
        for unit in ['codebook','frag','superblock']:
            src='src/ops/moe/moe_w4a8_'+unit+'.cu'
            command.append(build(tree.resolve(),src,work/(phase+'_'+unit+'.obj'),work/'wide/generated'))
    subprocess.run(command,check=True)
