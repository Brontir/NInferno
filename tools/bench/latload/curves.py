"""The loaded DRAM latency of each die, from the latload probe runs (runs/latload_<chip>.txt; latload.cu): the ns a
dependent load waits while other SMs stream at a share of the bus. The rows a die's facts hold are the probe's load
levels up to the first that reaches the die's read ceiling (the share stops rising there; past it the wait grows with
the streamers, Little's law, which the round law prices by the ceiling itself). Each level is the mean of the run's
repeats; the rows are written as measured, in the order of the load (a die whose latency dips under load keeps the
dip). The route analyzer's round law reads them (#1291 step 3) from src/core/data/dram_latency_facts.json.

    python3 tools/bench/latload/curves.py           # rewrite the facts file from the runs
    python3 tools/bench/latload/curves.py --check   # exit 1 where the file differs from the runs"""
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = os.path.join(ROOT, 'tools', 'bench', 'latload', 'runs')
OUT = os.path.join(ROOT, 'src', 'core', 'data', 'dram_latency_facts.json')
ROW = re.compile(r'^streamers (\d+) stream_gbs (\d+) dram_share ([0-9.]+) chase_ns_hop ([0-9.]+)$')
PLATEAU = 0.005  # a level within this share of the run's highest is at the ceiling


def curve(path):
    """(card, [[share, ns], ...]): one run's levels up to the first at the ceiling."""
    with open(path, encoding='utf-8') as f:
        lines = f.read().splitlines()
    if not lines or not lines[0].startswith('gpu ') or lines[-1].strip() != 'LATDONE':
        raise ValueError('%s: not a finished latload run (gpu line, LATDONE)' % path)
    card = re.match(r'gpu (.*?) sms ', lines[0]).group(1).replace('NVIDIA ', '')
    levels = defaultdict(list)
    for ln in lines[1:]:
        m = ROW.match(ln.strip())
        if m:
            levels[int(m.group(1))].append((float(m.group(3)), float(m.group(4))))
    if 0 not in levels:
        raise ValueError('%s: no unloaded level' % path)
    rows = []
    for n in sorted(levels):
        share = sum(s for s, _ in levels[n]) / len(levels[n])
        ns = sum(t for _, t in levels[n]) / len(levels[n])
        rows.append([round(share, 3), round(ns, 1)])
    top = max(s for s, _ in rows)
    out = []
    for share, ns in rows:
        out.append([share, ns])
        if share >= top - PLATEAU:
            break
    return card, out


def facts():
    chips = {}
    for fn in sorted(os.listdir(RUNS)):
        m = re.fullmatch(r'latload_([a-z]+\d+)\.txt', fn)
        if m:
            card, rows = curve(os.path.join(RUNS, fn))
            chips[m.group(1)] = {'card': card, 'rows': rows}
    return {'schema': 1,
            'note': 'Loaded DRAM latency per die: [share of the bus a stream holds, ns a dependent load waits], '
                    'tools/bench/latload/curves.py from the latload probe runs; do not edit by hand.',
            'chips': chips}


def render(doc):
    head = {k: doc[k] for k in ('schema', 'note')}
    lines = ['{', '  "schema": %d,' % head['schema'], '  "note": %s,' % json.dumps(head['note']), '  "chips": {']
    items = list(doc['chips'].items())
    for i, (chip, c) in enumerate(items):
        lines.append('    %s: {"card": %s, "rows": %s}%s' % (json.dumps(chip), json.dumps(c['card']),
                                                          json.dumps(c['rows']), ',' if i + 1 < len(items) else ''))
    lines += ['  }', '}']
    return '\n'.join(lines) + '\n'


def main():
    text = render(facts())
    if '--check' in sys.argv[1:]:
        try:
            with open(OUT, encoding='utf-8') as f:
                have = f.read()
        except OSError:
            have = ''
        if have != text:
            print('%s differs from the runs: run tools/bench/latload/curves.py' % OUT)
            sys.exit(1)
        print('dram_latency_facts.json equals the runs')
        return
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
