#!/usr/bin/env python3
"""Replay the normalized window results, including the pressure retest."""
import json
import re
from pathlib import Path
from report import group, summarize

root = Path(__file__).resolve().parent


def show(label, rows):
    if not rows:
        return
    n, old, _, new, paired, strict, good, losses, floor = group(rows)
    print(f'{label:24} {old:8.3f} {new:8.3f} {paired:7.3f} {strict:7.3f}'
          f' {good:5d}/{n:<5d} {losses:5d} {floor:7.3f}')


def load(stage):
    path = root / stage
    stats = json.loads((path / 'checks.json').read_text())
    for csv in sorted((path / 'raw').glob('*.csv')):
        device = stats[csv.stem]['device']
        sms = int(re.search(r'\bsms (\d+)', device).group(1))
        for row in summarize(csv):
            if row['arm'] != 'D' or not row['work'].startswith('active'):
                continue
            e, w, d = map(int, re.fullmatch(r'activeE(\d+)_w(\d+)_d(\d+)', row['work']).groups())
            big = e > 256 and int(row['k']) * int(row['rows']) > 1024 * sms
            row.update(big=big, risk=big and w >= 32 and d == 0)
            yield row


if __name__ == '__main__':
    data = {stage: list(load(stage)) for stage in ('confirm', 'retest')}
    ranks = {r['k'] for r in data['retest'] if r['risk'] and r['strict'] < 0.95}
    gate = len(ranks) >= 2
    print('Retest ranks below 0.95x in the pressure subset', sorted(ranks))
    print('Additional pressure guard', gate)
    print('Label                      Old us   New us  Paired  Strict    >=1.05x     <1x   Floor')
    for stage, rows in data.items():
        print(stage)
        show('All active', rows)
        show('Pressure subset', [r for r in rows if r['risk']])
        show('All high-pressure tiles', [r for r in rows if r['big']])
        kept = [r for r in rows if not gate or not r['big']]
        for gpu in sorted({r['gpu'] for r in kept}):
            show(gpu, [r for r in kept if r['gpu'] == gpu])
        show('Selected', kept)

