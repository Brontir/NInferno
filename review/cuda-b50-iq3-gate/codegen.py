"""Verify old IQ3 functions are byte-identical across the proposed launch change."""
from pathlib import Path
import tempfile,hashlib,tarfile,subprocess,re,sys,concurrent.futures,os,argparse
BASE='9d6fd6d7e54cdea5f652d662ebcc8a2f867dbb47'
HERE=Path(__file__).parent.resolve()
def key(k):
 # Strip nvcc translation-unit fingerprints on anonymous/internal functions.
 if '_INTERNAL_' in k and 'ninferno3ops' in k:k=k[k.index('ninferno3ops'):]
 for name in ('iq3s_down','iq3xxs_down','iq3_gate_up'):
  if name in k:k=k[k.index(name):];break
 if 'iq3_gate_up' in k and 'SignedBlock' in k:k='Gate_S_'+k[k.index('ELb',k.index('SignedBlock')):]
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
 print(kind,arch,len(before)-len(changed),'of',len(before),'prior functions identical,',len(extra),'added,',sum(after[k][0]*16 for k in extra),'instruction bytes')
 if changed:print('Changed (first 3):', changed[:3])
 assert not changed
 if kind=='s': assert not extra
 else: assert len(extra)==2 and all('iq3_gate_up' in k and 'ELb0EEE' in k for k in extra),extra
def compile_at(root,kind,arch,side):
 obj=root/(kind+'-'+arch+'-'+side+'.o')
 n=arch.rstrip('a')
 args=['nvcc','-std=c++20','-O3','-DNDEBUG','-lineinfo','-arch=sm_'+arch,'-DNINFERNO_BUILD_ARCH='+n,'-DNINFERNO_BUILD_ARCH_LABEL="'+arch+'"','-DNINFERNO_WITHOUT_NVFP4' if n==arch else '-DNINFERNO_BUILD_ARCH_SPECIFIC','-Xptxas=-v','-I'+side,'-Iinclude','-Isrc','-Igenerated','-rdc=true']
 if os.name=='nt':args.append('-Xcompiler=/Zc:preprocessor')
 with obj.with_suffix('.log').open('wb') as log:
  subprocess.run(args+['-c','src/ops/moe/moe_gemm_ggml_iq3'+kind+'.cu','-o',obj.name],check=True,cwd=root,stdout=log,stderr=log)
 text=subprocess.check_output(['cuobjdump','-sass',obj.name],cwd=root).decode()
 obj.with_suffix('.sass').write_bytes(text.encode())
 return parse(text)
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--repo',type=Path,required=True,help='NInferno checkout containing PR #2404 head')
 a.add_argument('--arch',nargs='+',choices=['86','89','120a'],default=['89'])
 a.add_argument('--jobs',type=int,default=2)
 a.add_argument('--work',type=Path,required=True,help='new output directory')
 opt=a.parse_args()
 root=opt.work.resolve();root.mkdir()
 folder=HERE/'kits' if (HERE/'kits').is_dir() else HERE
 with tarfile.open(folder/'confirm.tgz') as arc:
  for m in arc:
   if not m.isfile() or not m.name.startswith(('include/','src/','generated/')):continue
   f=root/m.name; assert f.resolve().is_relative_to(root)
   f.parent.mkdir(parents=True,exist_ok=True)
   f.write_bytes(arc.extractfile(m).read())
 header=root/'before/ops/moe/moe_iq3_gate.cuh'
 header.parent.mkdir(parents=True)
 header.write_bytes(subprocess.check_output(['git','-C',str(opt.repo),'show',BASE+':src/ops/moe/moe_iq3_gate.cuh']))
 (root/'after').mkdir()
 with concurrent.futures.ThreadPoolExecutor(max_workers=opt.jobs) as pool:
  q={}
  for arch in opt.arch:
   for kind in ('s','xxs','xxs_frag'):
    q[kind,arch]=[pool.submit(compile_at,root,kind,arch,side) for side in ['before','after']]
  for (kind,arch),jobs in q.items():compare(*(job.result() for job in jobs),kind,arch)
if __name__=='__main__':main()
