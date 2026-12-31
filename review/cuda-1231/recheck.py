"""Cross-check published medians against raw paired timing intervals."""
import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import subprocess
import sys

from wave_report import parse

ROOT = Path(__file__).resolve().parent

def files(pattern):
    return sorted(ROOT.glob('raw/*/*/' + pattern))

def rows(p):
    with (ROOT / p).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def same(x, y):
    assert isclose(float(x), float(y), rel_tol=2e-6, abs_tol=1e-8), (x, y)

def check_fp():
    keys = ('heads','mode','cols','batch','offset','warps','sms')
    def key(r):
        return tuple(int(r[k]) for k in keys)
    expected={(r['host'],key(r)):r for r in rows('analysis/fp682-ratios.csv')}
    assert len(expected)==770
    for p in files('fp/fp682.csv'):
        source=p.parents[1].name+'-'+p.parents[2].name
        groups=defaultdict(lambda:defaultdict(list))
        for r in rows(p):
            groups[key(r)][int(r['arm'])].append(float(r['us']))
        assert len(groups)==154
        for k,arms in groups.items():
            r=expected.pop((source,k))
            times={a:median(v) for a,v in arms.items()}
            for a,l in [(0,'old'),(1,'dyn'),(2,'fixed'),(4,'extra4')]:
                same(times[a],r[l])
            ctrl=min(times[0],times[2])
            if k[1]==0:
                ctrl=min(ctrl,times[3])
                same(times[3],r['page'])
            same(ctrl/times[1],r['all'])
            same(times[0]/times[1],r['oldgain'])
    assert not expected
    print('FP8 raw intervals match 770 rows')

def check_heat():
    measured=[]
    for p in files('heat/run.csv'):
        pairs=defaultdict(list)
        for r in rows(p):
            if r['first'] not in ('A','B'):
                continue
            t=[float(r['us'+str(i)]) for i in range(4)]
            a,b=t[0]+t[3],t[1]+t[2]
            if r['first']=='B':
                a,b=b,a
            pairs[int(r['mode']),int(r['A']),int(r['key'])].append(a/b)
        assert len(pairs)==95
        for (m,a,_),times in pairs.items():
            if m==0 and a in (32,64):
                measured.append(median(times))
    expected=[float(r['paired_median_a_over_b']) for r in rows('analysis/paired.csv')
              if r['mode']=='0' and r['assignments'] in ('32','64')]
    assert len(measured)==len(expected)==168
    for a,b in zip(sorted(measured), sorted(expected)):
        same(a,b)
    print('MoE placement raw quartets match 168 primary ratios')

def check_slots():
    matched=[]
    for p in files('confirm/run.csv'):
        groups=defaultdict(lambda:defaultdict(dict))
        for r in rows(p):
            if r['mode']!='0':
                continue
            trial=groups[int(r['key'])][int(r['sample'])]
            assert r['arm'] not in trial
            trial[r['arm']]=(float(r['us0'])+float(r['us1']))/2
        for group in groups.values():
            assert len(group)==11
            best=min('AB',key=lambda arm:median(t[arm] for t in group.values()))
            matched.append(median(t[best]/t['V'] for t in group.values()))
    expected=[float(r['paired_median']) for r in rows('analysis/slot_pairs.csv')
              if r['mode']=='0' and r['phase']=='verify' and r['arm']=='V']
    assert len(matched)==len(expected)==315
    for a,b in zip(sorted(matched),sorted(expected)):
        same(a,b)
    print('Slot ranking raw mirrored samples match 315 large and small graph ratios')

def check_wave():
    def key(r):
        return tuple(str(r[k]) for k in ('sms','hq','hv','b','t','gate','seed','uneven','cache'))
    expected={key(r):r for r in rows('analysis/wavehold.csv')}
    assert len(expected)==1152
    for p in files('wavehold/data.csv'):
        sms={'RTX_3090':82,'RTX_4090':128,'RTX_5090':170}[p.parents[1].name]
        for r in parse(p,sms):
            if r['arm']!='packedhead':
                continue
            v=expected.pop(key(r))
            for col in ('stock_us','packed_us','us','vs_best','vs_current'):
                same(v[col],r[col])
            count=int(r['b'])*int(r['hv'])
            take=128<=count<=2*sms and (int(r['gate'])==3 or r['current']=='packed')
            assert int(v['selected'])==int(take)
    assert not expected
    print('GDN raw trial timings and route match 1152 rows')

def check_hc():
    for kind in ('hd','hc'):
        count=0
        for p in files(kind+'/rank.csv'):
            data=defaultdict(lambda:defaultdict(list))
            def key(r):
                return r['hidden'],r['T'],r['cache']
            for row in rows(p.with_name('data.csv')):
                data[key(row)][row['label']].append(float(row['us']))
            for r in rows(p):
                values=data.pop(key(r))
                new=median(values.pop('paired' if kind=='hd' else 'final'))
                assert new>0 and isfinite(new)
                same(min(median(v) for v in values.values())/new,r['best_ratio'])
                count+=1
            assert not data
        assert count==(32 if kind=='hd' else 384)
        print('HC',kind,'raw launch medians match',count,'ratios')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    check_fp()
    check_heat()
    check_slots()
    check_wave()
    check_hc()
