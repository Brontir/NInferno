from pathlib import Path
import csv
import sys
import statistics as st
from collections import defaultdict

root=Path(__file__).resolve().parent
def read(name):
    with open(root/name, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))

errors=read("errors.csv")
results=read("results.csv")
timings=defaultdict(list)
for row in results:
    timings[row["gpu"],row["case"]].append(row)
out=csv.writer(sys.stdout, lineterminator="\n")
out.writerow(("gpu","support","draws","old_errors","new_errors","upper_ids",
              "before_us","after_us","time_ratio"))
for gpu in sorted(set(r['gpu'] for r in errors)):
    for wide in (False,True):
        cases=[r for r in errors if r["gpu"]==gpu and
               (int(r["case"].split("_")[-1])>32)==wide]
        assert len(cases)==(15 if wide else 16)
        counts=[sum(int(r[key]) for r in cases)
                for key in ["draws","old_errors","new_errors","upper_ids"]]
        values=[]
        for key in ("before_us","after_us"):
            values.append(st.geometric_mean(st.median(float(p[key])
                 for p in timings[gpu,r["case"]]) for r in cases))
        out.writerow([gpu, "33-64" if wide else "1-32",*counts,
                      *(f"{v:.4f}" for v in [*values,values[1]/values[0]])])
