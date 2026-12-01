"""The die's DRAM read ceiling per architecture from the reference rowprobe runs (runs/rowprobe_<arch>.txt): the most
GB/s of any point of the run over the card's nominal bus (gpu_facts.json bus_bits x gbps / 8), to 4 places. The
route analyzer holds these numbers as kDramCeiling (src/ops/generic/route_analyzer.cpp); runs/rowprobe_<arch>_<card>.txt
are other cards of an architecture, transfer checks the price does not read.

    python3 tools/bench/rowprobe/ceilings.py           # print the ceilings
    python3 tools/bench/rowprobe/ceilings.py --check   # exit 1 where kDramCeiling differs from the runs"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = os.path.join(ROOT, 'tools', 'bench', 'rowprobe', 'runs')
ANALYZER = os.path.join(ROOT, 'src', 'ops', 'generic', 'route_analyzer.cpp')


def gpus():
    with open(os.path.join(ROOT, 'src', 'core', 'data', 'gpu_facts.json'), encoding='utf-8') as f:
        out = {}
        for row in json.load(f)['gpus']:
            out.setdefault(str(row.get('name', '')).replace('GeForce ', ''), row)
        return out


def ceiling(path, rows):
    """One rowprobe run -> (card, most GB/s of any point, the card's nominal bus GB/s, their ratio to 4 places). The
    card is the run's first line (nvidia-smi's name, then its clocks)."""
    with open(path, encoding='utf-8') as f:
        lines = f.read().splitlines()
    if not lines or lines[-1].strip() != 'RPDONE':
        raise ValueError('%s: not a finished rowprobe run (no RPDONE)' % path)
    card = lines[0].split(',')[0].strip()
    row = rows.get(card.replace('NVIDIA ', '').replace('GeForce ', ''))
    if row is None:
        raise ValueError('%s: card %r is not in gpu_facts' % (path, card))
    best = max((float(ln.split()[7]) for ln in lines[1:] if ln[:1].isdigit() and len(ln.split()) == 8), default=0.0)
    if not best > 0:
        raise ValueError('%s: no measured point' % path)
    bus = float(row['bus_bits']) * float(row['gbps']) / 8.0
    return card, best, bus, round(best / bus, 4)


def ceilings():
    rows, out = gpus(), {}
    for fn in sorted(os.listdir(RUNS)):
        m = re.fullmatch(r'rowprobe_(\d+a?)\.txt', fn)
        if m:
            out[m.group(1)] = ceiling(os.path.join(RUNS, fn), rows)
    return out


def held():
    """kDramCeiling of route_analyzer.cpp: {arch: ceiling}."""
    with open(ANALYZER, encoding='utf-8') as f:
        text = f.read()
    body = re.search(r'kDramCeiling\[\]\s*=\s*\{(.*?)\};', text, re.S)
    return {a: float(v) for a, v in re.findall(r'\{"(\d+a?)",\s*([0-9.]+)\}', body.group(1))} if body else {}


def main():
    got = ceilings()
    for arch, (card, best, bus, c) in sorted(got.items()):
        print('%-5s %-28s %8.1f GB/s of %8.1f: %.4f' % (arch, card, best, bus, c))
    if '--check' in sys.argv[1:]:
        have = held()
        want = {a: v[3] for a, v in got.items()}
        if have != want:
            print('route_analyzer.cpp kDramCeiling %s differs from the runs %s' % (have, want))
            sys.exit(1)
        print('kDramCeiling equals the runs')


if __name__ == '__main__':
    main()
