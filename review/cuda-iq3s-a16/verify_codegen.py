"""Compare every old instruction in the three IQ3 translation units. No GPU needed."""
import argparse,hashlib,tarfile,subprocess,re,tempfile,io
from pathlib import Path
BASE='fd72c85b115dd3a172ca97c30291f044d027d607'
HERE=Path(__file__).parent.resolve()
def key(k):
 # Ignore CUDA TU-local fingerprints and the added trailing Paired=true.
 if '_INTERNAL_' in k and 'ninferno3ops' in k:k=k[k.index('ninferno3ops'):]
 for name in ('iq3s_down','iq3xxs_down','iq3_gate_up'):
  if name in k:k=k[k.index(name):];break
 if 'iq3_gate_up' in k:
  if 'SignedBlock' in k:k='Gate_S_'+k[k.index('ELb',k.index('SignedBlock')):]
  else:k=k.replace('ELb0ELb1EEEvNS','ELb0EEEvNS').replace('ELb1ELb1EEEvNS','ELb1EEEvNS')
 return k
def parse(s):
 out={}
 for entry in s.split('Function : ')[1:]:
  k=key(entry.partition('\n')[0].strip())
  data=re.findall(r'/\* 0x([a-fA-F0-9]{16}) \*/',entry)
  assert data and k not in out,k
  out[k]=(len(data)//2,hashlib.sha256(''.join(data).encode()).hexdigest())
 assert out
 return out
def compare(before,after,kind,arch):
 changed=[k for k in before if before[k]!=after.get(k)]
 extra=sorted(set(after)-set(before))
 down=[k for k in before if k.startswith('iq3s_down')]
 print(kind,arch,len(before)-len(changed),'of',len(before),'prior functions identical,',len(extra),'added')
 if down:
  assert len(down)==2
  for k in down:print(k,before[k],after.get(k))
 assert not changed, changed[:5]
 if kind=='s':assert len(extra)==2 and all('Gate_S_' in k for k in extra),extra
 else:assert not extra,extra
def compile_at(root,kind,arch):
 o=root/'probe.o'
 a=arch.rstrip('a')
 args=['nvcc','-std=c++20','-O3','-DNDEBUG','-lineinfo','-arch=sm_'+arch,'-DNINFERNO_BUILD_ARCH='+a,'-DNINFERNO_BUILD_ARCH_LABEL="'+arch+'"','-DNINFERNO_WITHOUT_NVFP4' if a==arch else '-DNINFERNO_BUILD_ARCH_SPECIFIC','-Xptxas=-v','-Iinclude','-Isrc','-Igenerated','-rdc=true']
 if __import__('os').name=='nt':args.append('-Xcompiler=/Zc:preprocessor')
 subprocess.run(args+['-c','src/ops/moe/moe_gemm_ggml_iq3'+kind+'.cu','-o',o.name],check=True,cwd=root)
 return parse(subprocess.check_output(['cuobjdump','-sass',o.name],cwd=root).decode())
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--repo',type=Path,required=True,help='NInferno repository containing PR #2396 head')
 a.add_argument('--arch',nargs='+',choices=['86','89','120a'],default=['89'])
 opt=a.parse_args()
 with tempfile.TemporaryDirectory() as work:
  root=Path(work)
  # Extract only tracked source/header files, never a worktree or its local settings.
  payload=subprocess.check_output(['git','-C',str(opt.repo),'archive',BASE,'include','src'])
  for side in ['before','after']:
   target=root/side
   with tarfile.open(fileobj=io.BytesIO(payload)) as arc:
    for m in arc:
     if not m.isfile():continue
     f=target/m.name
     assert f.resolve().is_relative_to(target)
     f.parent.mkdir(parents=True,exist_ok=True)
     f.write_bytes(arc.extractfile(m).read())
   p=target/'generated/core/arch_registry_rows.inc'
   p.parent.mkdir(parents=True)
   with tarfile.open(HERE/'release.tgz') as arc:
    p.write_bytes(arc.extractfile('generated/core/arch_registry_rows.inc').read())
  subprocess.run(['git','-c','core.autocrlf=false','apply','--include=src/*',str(HERE/'iq3s_source.patch')],cwd=root/'after',check=True)
  for arch in opt.arch:
   for kind in ('s','xxs','xxs_frag'):
    compare(compile_at(root/'before',kind,arch),compile_at(root/'after',kind,arch),kind,arch)
if __name__=='__main__':main()
