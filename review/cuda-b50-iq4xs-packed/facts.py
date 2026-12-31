from pathlib import Path
import os,json,re,csv,sys
# Optional argument is a checkout. Otherwise run from this directory in the project.
repo=Path(sys.argv[1])if len(sys.argv)>1 else next(p for p in Path(__file__).resolve().parents if (p/'src/core/data/gpu_facts.json').is_file())
rows=json.loads((repo/'src/core/data/gpu_facts.json').read_text('utf-8'))['gpus']
header=(repo/'src/ops/generic/generic_gemm_internal.h').read_text('utf-8')
boundary=float(re.search(r'kRmmaLatencySwiGluBytes\s*=\s*([0-9.]+);',header)[1])
selected=['3060','3060 12GB (GA104)','3060 8GB (GA104)','3060 Lite Hash Rate','3080','3080 12GB','3080 Lite Hash Rate','3090','4080 SUPER','4090','5060 Ti','5070 Ti','5080','5090']
sys.stdout.reconfigure(newline='')
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['gpu','pci','sm','sms','boost_mhz','bus_bits','gbps_per_pin','dram_GB_s','min_GB_s','B_per_SM_clock','nominal_admitted'])
for lab in selected:
    name='GeForce RTX '+lab
    hit=[r for r in rows if r.get('name','').lower()==name.lower()]
    if not hit:print('no match',lab,file=sys.stderr)
    for r in hit:
        sms=r['sms'];mhz=r['boost_mhz'];bw=r['gbps']*r['bus_bits']/8
        target=boundary*sms*mhz*1e-3
        ratio=1000*bw/(sms*mhz)
        writer.writerow(['RTX '+lab,r['id'],r['cc'],sms,mhz,r['bus_bits'],r['gbps'],f'{bw:.3f}',f'{target:.3f}',f'{ratio:.3f}',int(ratio>=boundary and r['cc']>=80)])
