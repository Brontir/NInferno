from pathlib import Path
from statistics import median, geometric_mean
from collections import defaultdict
import csv

for folder in ('2830','2833'):
    base = Path(__file__).resolve().parent / folder
    primary = set((base/'primary.txt').read_text().splitlines())
    pooled = []
    for path in sorted(base.glob('RTX_*.csv')):
        cells = defaultdict(list)
        with path.open() as stream:
            for record in csv.DictReader(stream):
                if record['case'] in primary:
                    cells[record['case']].append(record)
        assert set(cells) == primary
        results = []
        for rows in cells.values():
            assert sorted(int(r['pair']) for r in rows) == list(range(15))
            assert all(int(r['seed']) == 91837 for r in rows)
            a = median(float(r['before_us']) for r in rows)
            b = median(float(r['after_us']) for r in rows)
            pair = median(float(r['before_us']) / float(r['after_us']) for r in rows)
            strict = median(min(float(r['before_first']), float(r['before_second'])) /
                            float(r['after_us']) for r in rows)
            results.append((a,b,pair,strict))
        def report(name, nums):
            a,b,paired,strict = zip(*nums)
            print(folder, name, *(round(geometric_mean(x),3) for x in (a,b,paired,strict)),
                  sum(x >= 1.05 for x in strict), len(nums), sum(x < 1 for x in strict),
                  round(min(strict),3))
        report(path.stem, results)
        pooled.extend(results)
    report('All', pooled)
