import csv
import sys
from pathlib import Path
from summarize import summarize

with Path(__file__).with_name('results.csv').open() as stream:
    rows = [dict(r,primary='0',regime=r['case'].split('_')[2]+'-column')
            for r in csv.DictReader(stream) if r['case'].split('_')[3]=='0']
summary = summarize(rows)
writer = csv.DictWriter(sys.stdout, fieldnames=summary[0].keys(), lineterminator="\n")
writer.writeheader()
writer.writerows(summary)
