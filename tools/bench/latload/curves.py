"""The loaded DRAM latency of each die, from the latload probe runs (runs/latload_<chip>.txt; latload.cu): the ns a
dependent load waits while other SMs stream at a share of the bus. The rows a die's facts hold are the probe's load
levels up to the first that reaches the die's read ceiling (the share stops rising there; past it the wait grows with
the streamers, Little's law, which the round law prices by the ceiling itself). Each level is the mean of the run's
repeats; the rows are written as measured, in the order of the load (a die whose latency dips under load keeps the
dip). The route analyzer's round law reads them (#1291 step 3) from src/core/data/dram_latency_facts.json.

Each die with a lineprobe run (tools/bench/lineprobe/runs/lineprobe_<chip>.txt, lineprobe.cu's full grid) also gets its
visit curve: the rate when a weight row is visited b bytes at a time, b = 32 / 64 / 128 (the frag32 layout, F 1 / 2 / 4
loads of 32 B of a row a warp, 4 or 8 warps on K, 3 or 4 CTAs a SM: the median of those runs over the die's best run512
rate). The die serves a visit as whole line transactions, so a CTA that asks a few bytes of a row at a time gets that
share of its bus (#1291).

    python3 tools/bench/latload/curves.py           # rewrite the facts file from the runs
    python3 tools/bench/latload/curves.py --check   # exit 1 where the file differs from the runs"""
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = os.path.join(ROOT, 'tools', 'bench', 'latload', 'runs')
LINE_RUNS = os.path.join(ROOT, 'tools', 'bench', 'lineprobe', 'runs')
LINE_ROW = re.compile(r'^row (\S+) (\d+) (\d+) (\d+) (\d+) ([0-9.]+) ([0-9.]+)$')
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


def visit(path):
    """[[32, f], [64, f], [128, f]]: one lineprobe run's frag32 medians (F 1 / 2 / 4, WK 4 / 8, CPS 3 / 4, the whole die)
    over its best run512 rate."""
    with open(path, encoding='utf-8') as f:
        lines = f.read().splitlines()
    if not lines or not lines[0].startswith('device ') or lines[-1].strip() != 'KSDONE':
        raise ValueError('%s: not a finished lineprobe run (device line, KSDONE)' % path)
    sms = int(re.search(r' sms (\d+) ', lines[0]).group(1))
    frag, peak = {}, 0.0
    for ln in lines[1:]:
        m = LINE_ROW.match(ln.strip())
        if not m or int(m.group(5)) != sms:
            continue
        name, wk, cps, F, gbps = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(6))
        if name == 'run512':
            peak = max(peak, gbps)
        elif name == 'frag32' and wk in (4, 8) and cps in (3, 4) and F in (1, 2, 4):
            frag.setdefault(F, []).append(gbps)
    if peak <= 0 or sorted(frag) != [1, 2, 4] or any(len(v) != 4 for v in frag.values()):
        raise ValueError('%s: not the full grid (run512 rows, frag32 F 1 / 2 / 4 at WK 4 / 8 x CPS 3 / 4)' % path)
    out = []
    for F in (1, 2, 4):
        v = sorted(frag[F])
        med = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
        out.append([32 * F, round(min(1.0, med / peak), 3)])
    return out


def facts():
    chips = {}
    for fn in sorted(os.listdir(RUNS)):
        m = re.fullmatch(r'latload_([a-z]+\d+)\.txt', fn)
        if m:
            card, rows = curve(os.path.join(RUNS, fn))
            chips[m.group(1)] = {'card': card, 'rows': rows}
    for fn in sorted(os.listdir(LINE_RUNS)) if os.path.isdir(LINE_RUNS) else []:
        m = re.fullmatch(r'lineprobe_([a-z]+\d+)\.txt', fn)
        if m and m.group(1) in chips:
            chips[m.group(1)]['visit'] = visit(os.path.join(LINE_RUNS, fn))
    return {'schema': 1,
            'note': 'Loaded DRAM latency per die: [share of the bus a stream holds, ns a dependent load waits]; '
                    'visit: [bytes of a row visited at once, share of the full-line rate] (lineprobe); '
                    'tools/bench/latload/curves.py from the probe runs; do not edit by hand.',
            'chips': chips}


def render(doc):
    head = {k: doc[k] for k in ('schema', 'note')}
    lines = ['{', '  "schema": %d,' % head['schema'], '  "note": %s,' % json.dumps(head['note']), '  "chips": {']
    items = list(doc['chips'].items())
    for i, (chip, c) in enumerate(items):
        extra = ', "visit": %s' % json.dumps(c['visit']) if 'visit' in c else ''
        lines.append('    %s: {"card": %s, "rows": %s%s}%s' % (json.dumps(chip), json.dumps(c['card']),
                                                            json.dumps(c['rows']), extra,
                                                            ',' if i + 1 < len(items) else ''))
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
