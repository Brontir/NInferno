"""Inventory and measurement helpers for the offline lab shortlist tool."""
import csv
import math
import os
from pathlib import Path
import random
import re
import subprocess

SAMPLES = 7
FIELDS = ('format', 'policy', 'epilogue', 'n', 'k', 't')
LAYOUTS = {'bf16': 'contiguous_le_v1', 'q8': 'row_split_k128_v1',
           'mxfp4': 'block_scale_k32_e8m0_v1',
           **dict.fromkeys('q4k q5k'.split(), 'ggml_blocks_v1'),
           **dict.fromkeys(('q6k q3k q2k q40 q41 q50 q51 iq4xs iq4nl iq3s iq3xxs '
                            'iq2xxs iq2xs iq2s iq1s iq1m').split(), 'ggml_planes_v1')}
ROUTE = re.compile(r'rmma\.m\d+\.n\d+\.w\d+x\d+(?:\.c\d+)?|r8\.w\d+r\d+|ggml_vec(?:\.mma)?')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def projection(name, t):
    m = re.fullmatch(r'routes\.(\w+) (a16only|allowa8|allowa4) (add|store|swiglu) '
                     r'(\d+)x(\d+) of (\d+) (\w+) (speed|invariant)( planes\+[\d,]+)?', name)
    check(m, 'bad startup key')
    fmt, act, ep, n, k, rows, layout, mode, offsets = m.groups()
    n, k, rows = int(n), int(k), int(rows)
    check(0 < n <= 2**24 and 0 < k <= 2**24, 'bad projection dimensions')
    if mode != 'speed' or act == 'allowa4':
        return None, 'unsupported policy or profile'
    if offsets or rows != n*(2 if ep == 'swiglu' else 1):
        return None, 'offset planes or sliced parent'
    if LAYOUTS.get(fmt) != layout:
        return None, 'unsupported format or storage layout'
    # Bound the preliminary --shapes sweep as well as native --measure-only.
    if rows*k*(2 if fmt == 'bf16' else 1.1) > 2**31:
        return None, 'weight may exceed 2 GiB'
    return (fmt, 'a8' if act == 'allowa8' else 'a16', ep, n, k, t), None


def eligible(key, name, cc):
    # candidate_speed_width (relative_selector.cpp) at T=1,4. The sweep
    # already checks compiled tiles, GGML layout, device and codec admission.
    fmt, policy, _, _, k, t = key
    if not ROUTE.fullmatch(name):
        check(name.startswith(('w4a8.', 'w4a8ws.')), 'unexpected sweep family')
        return False
    if name.startswith('rmma.'):
        return True
    if policy != 'a8':
        return False
    if name.startswith('ggml_vec') or (t == 4 and fmt not in ('q3k','q2k')):
        return True
    # R8: decode uses shared memory. T4 can prequantize except on Q2_K/Q3_K.
    grid = {'iq3xxs':256, 'iq3s':512, 'iq2xxs':512, 'iq2xs':1024,
            'iq2s':2048, 'iq1s':2048, 'iq1m':2048}.get(fmt, 0)
    extra = 4*grid+4 if cc < 80 and grid else 0
    return t*(k//32)*(40 if fmt in ('q4k','q5k','q41','q51') else 36)+extra <= 49152


def grouped_measurements(lines):
    """Keep probes for each native problem together before reversing an order."""
    problems = {}
    for line in lines:
        # route-tune groups by format, policy, epilogue, N and K.
        problems.setdefault(line[:5], []).append(line)
    return [line for probes in problems.values() for line in probes]


class Lab:
    def __init__(self, exe, out, temp, board):
        self.cmd = [str(exe)] + ([] if exe.name == 'ninferno_route_tune' else ['route-tune'])
        self.out, self.tmp, self.board = out, temp, board
        self.runs, self.device, self.protocols = set(), None, {}
        self.env = {k:os.environ[k] for k in ('PATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES')
                    if k in os.environ}
        self.env.update(HOME=str(temp), TMPDIR=str(temp), XDG_CACHE_HOME=str(temp),
                        HF_HUB_OFFLINE='1', LC_ALL='C')

    def run(self, label, lines, keys, sweep=()):
        request, response = self.out/(label+'.txt'), self.tmp/(label+'.csv')
        request.write_text(''.join(' '.join(map(str,row))+'\n' for row in lines))
        args = (['--shapes', request, '--out', '/dev/null', '--decode-only', '1',
                 '--points', sweep[0], '--a8-candidates', sweep[1]] if sweep else
                ['--measure-only', request])
        samples = 1 if sweep else SAMPLES
        cmd = self.cmd + args + ['--routes-out',response,'--samples',str(samples),
                                  '--graph','0' if sweep else '1','--rotate','0' if sweep else '1']
        proc = subprocess.run(cmd, cwd=self.tmp, env=self.env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, text=True, timeout=300)
        if proc.returncode:
            # Don't copy raw tuner logs (machine IDs and local paths) into results.
            msg = re.search(r'inadmissible measurement: [\w.]+ at T=\d+',proc.stderr)
            raise RuntimeError(f'{label} failed rc={proc.returncode}'+(' '+msg[0] if msg else ''))
        values, runs = {k:{} for k in keys}, set()
        with response.open(newline='') as f:
            reader = csv.DictReader(f,strict=True)
            check(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                  'bad CSV header')
            for row in reader:
                check(None not in row and None not in row.values(), 'malformed measurement row')
                key = (row['format'],row['compute'],row['epilogue'],int(row['n']),int(row['k']),int(row['T']))
                # An AllowA8 BF16 census is labelled a16 (no A8 codec).
                if sweep and sweep[1] == '1' and key[:2] == ('bf16','a16'):
                    key = ('bf16','a8',*key[2:])
                name, run, device = row['route'], row['run'], row['device']
                check(key in values and name not in values[key], 'extra or repeated projection/route')
                check(run and int(row['samples']) == samples and int(row['pci_device_id'],0) == self.board['pci_id']
                      and device.split()[0] == f"{self.board['chip']}:{self.board['sms']}sm"
                      and (self.device is None or device == self.device), 'sample count or GPU mismatch')
                runs.add(run)
                self.device = device
                if sweep:
                    values[key][name] = None  # intentionally never read census times or rankings
                    continue
                us = float(row['median_us'])
                proto, calls = row['protocol'], int(row['calls'])
                check(math.isfinite(us) and us > 0 and
                      ((proto == 'graph' and calls > 1) or (proto == 'flushed' and calls == 1))
                      and self.protocols.setdefault(key,(proto,calls)) == (proto,calls),
                      'invalid price or mixed protocols')
                values[key][name] = us
        check(len(runs)==1 and not runs & self.runs and all(values.values()),
              'missing case or reused run')
        self.runs.update(runs)
        return values

    def measure(self,candidates,index):
        lines = [(*key,n) for key in sorted(candidates) for n in candidates[key]]
        random.Random(18122026).shuffle(lines)
        lines = grouped_measurements(lines)
        if index == 2:
            lines.reverse()
        vals = self.run(f'pass{index}',lines,candidates)
        check(all(set(vals[k]) == set(names) for k,names in candidates.items()),
              'missing or unexpected measured route')
        return vals
