"""Recompute the reported kernel statistics with Python 3.10+ and no packages."""
import csv
import hashlib
from pathlib import Path
from statistics import median, geometric_mean as gm
from collections import defaultdict

root = Path(__file__).resolve().parent
def read(name):
    with (root/name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def summarize(title, values, n, over, losses=None, avg=gm):
    ge = sum(x >= 1.05 for x in values)
    bad = sum(x < 1 for x in values)
    assert len(values) == n and (over is None or ge == over), (title,len(values),ge)
    assert losses is None or bad == losses, (title,bad)
    print(f"{title}  n={n}  {avg.__name__}={avg(values):.6f}  >=1.05={ge}  <1={bad}  min={min(values):.6f}")

def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    check = root / 'SHA256SUMS'
    if check.exists():
        for line in check.read_text(encoding="utf-8").splitlines():
            digest, name = line.split('  ',1)
            assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name
        print("SHA256 verified")
    fp = read("analysis/fp682-ratios.csv")
    active = [r for r in fp if r['warps']=='2']
    assert len(fp)==770 and len({r['host'] for r in active})==5
    summarize("#2374 active/best", [float(r['all']) for r in active],684,684)
    summarize("#2374 active/stock",[float(r['oldgain']) for r in active],684,684)
    summarize("#2374 unchanged route/stock",[float(r['oldgain']) for r in fp if r['warps']=='8'],86,None)
    heat = [r for r in read('analysis/paired.csv') if r['mode']=='0' and r['assignments'] in ('32','64')]
    summarize("#2375 vs heat policy",[float(r['paired_median_a_over_b']) for r in heat],168,168)
    slots = [r for r in read('analysis/slot_pairs.csv') if r['phase']=='verify' and r['arm']=='V']
    for label, small, n, over, losses in [('large',False,165,165,0),('small',True,150,None,35)]:
        group = [r for r in slots if r['mode']=='0' and (int(r['slots'])<256)==small]
        assert len({r['gpu'] for r in group})==5
        summarize("#2379 "+label,[float(r['paired_median']) for r in group],n,over,losses)
    wave = read('analysis/wavehold.csv')
    assert len(wave)==1152
    selected=[r for r in wave if r['selected']=='1']
    summarize("#2164 vs faster",[float(r['vs_best']) for r in selected],456,334,1,median)
    summarize("#2164 vs dispatch",[float(r['vs_current']) for r in selected],456,None,avg=median)
    assert sum(sum(int(r[k]) for k in ('stock','short','packed')) for r in read('analysis/wavepub.csv'))==318
    graphs=sorted(root.glob('raw/*/*/chain/data.csv'))
    assert len(graphs)==2
    for p in graphs:
        assert (p.parent/'test.rc').read_text().strip()=='0'
        checks=(p.parent/'check.log').read_text()
        assert 'depth=83 seed=317111' in checks and checks.count('exact ok T=')==8
        data=defaultdict(lambda:defaultdict(dict))
        for r in read(p):
            x=data[r['T'],r['cache']][int(r['trial'])]
            assert r['label'] not in x
            x[r['label']]=float(r['us'])
        ratios=[]
        for cases in data.values():
            assert len(cases)==20 and all(set(c)=={'stock','up','down','both'} for c in cases.values())
            assert all(list(cases[i])==list(cases[i-1])[::-1] for i in range(1,20,2))
            ratios.append(median(c['stock'] for c in cases.values())/median(c['both'] for c in cases.values()))
        summarize('#2377+#2378 '+p.parent.parent.name,ratios,16,16,avg=median)
    calls = defaultdict(list)
    for r in active:
        calls[r['host'].split('-')[0].replace('_',' '),2374].append(float(r['all']))
    for r in heat:
        calls[r['gpu'],2375].append(float(r['paired_median_a_over_b']))
    for r in slots:
        if r['mode']=='0':
            calls[r['gpu'],2379 if int(r['slots'])>=256 else 17].append(float(r['paired_median']))
    for r in selected:
        calls[r['station'].replace('_',' '),2164].append(float(r['vs_best']))
    for key in sorted(calls):
        values=calls[key]
        average=median if key[1]==2164 else gm
        print("GPU",key[0],"2379-small" if key[1]==17 else key[1],len(values),round(average(values),5),sum(x>=1.05 for x in values),sum(x<1 for x in values))
    import recheck
    recheck.check_fp()
    recheck.check_heat()
    recheck.check_slots()
    recheck.check_wave()
    recheck.check_hc()

if __name__=="__main__":
    main()
