# Non-RDC supplement for INT8 QSA row launcher

The raw sample directories contain run.csv and test.log. The
included source kits run on Linux with nvcc and a host C++20
compiler. Use the explicit trial counts and seeds below. The
source check expects #2438 at aab735245 including the original
git objects. Analysis scripts use Python 3.9+ and the standard
library. Run from this directory. Tests used CUDA 12.8 with
-lineinfo enabled and -rdc=false for the non-RDC object library.

```sh
python3 manifest.py
python3 source_check.py /path/to/checkout
python3 verify.py >reproduced.csv
diff -u cells.csv reproduced.csv
python3 analysis.py
python3 rank_check.py
python3 report.py >reproduced.md
diff -u results.md reproduced.md
sm=120a
mkdir balance
tar -xzf kits/balance.tgz -C balance
(cd balance && bash run.sh "$sm" 9 30293 >run.csv 2>test.log)
```

To verify that the build option and its manifest entry were the
only changes, pass a directory of corresponding original tarballs
to manifest.py. Use the same names as in kits/. The included
checks.log records this comparison. The raw CPU and GPU setup
is outside graph timings. Each trial averages both arm orders.
Reruns will vary with clock rates and host load.

Use sm=86 on RTX 30, sm=89 on RTX 40 and sm=120a on RTX 50.

A and B use full production launchers. Each of the nine trials
combines two adjacent passes in reversed order and each pass
averages both traversals. Outputs, local scratch and guards are
checked outside timings. The three long mask codes 0, 5 and 6
mean uniform, partly clustered and correlated selections. Timing
starts from populated KV and completed index selection. Rotation
uses up to ten sets of pages per graph. The layers column records
the actual count for each cell.
