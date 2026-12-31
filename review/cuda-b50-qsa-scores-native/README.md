# Non-RDC supplement for QSA scores on sm_120a

The raw sample directories contain run.csv and test.log. The
included source kits run on Linux with nvcc and a host C++20
compiler. Use the explicit trial counts and seeds below. The
source check expects #2422 at 4df80a018 including the original
git objects. Analysis scripts use Python 3.9+ and the standard
library. Run from this directory. Tests used CUDA 12.8 with
-lineinfo enabled and -rdc=false for the non-RDC object library.

```sh
python3 manifest.py
python3 source_check.py /path/to/checkout
python3 verify.py >reproduced.csv
diff -u cells.csv reproduced.csv
python3 price.py >reproduced-price.csv
diff -u price.csv reproduced-price.csv
python3 report.py >reproduced.md
diff -u results.md reproduced.md
# Optional disassembly using nvcc and cuobjdump
python3 compare.py /path/to/checkout kits/strict.tgz 120a 86 89
sm=120a
mkdir strict
tar -xzf kits/strict.tgz -C strict
(cd strict && bash run.sh "$sm" 11 17837 >run.csv 2>test.log)
mkdir valid
tar -xzf kits/valid.tgz -C valid
(cd valid && bash run.sh "$sm" 21 22783 >run.csv 2>test.log)
```

To verify that the build option and its manifest entry were the
only changes, pass a directory of corresponding original tarballs
to manifest.py. Use the same names as in kits/. The included
checks.log records this comparison. The raw CPU and GPU setup
is outside graph timings. Each trial averages both arm orders.
Reruns will vary with clock rates and host load.

The strict and valid suites exercise the enabled branch on sm_120a.
The valid graph has non-null column counts and ten distinct sets
of queries and keys. The strict graph uses rotating pages, plus
warm controls. Both verify ragged rows, offsets, ties, full score
workspace and top-512 masks outside timing. Alternate kernels
are allowed different final FP32 rounding. F must match the old
dispatch in all scores and bitmap checks. The disassembly script
compiles the guarded translation unit and compares all emitted
score kernels with this kit on sm_120a or stock on sm_86 and
sm_89. Its local log used CUDA 13.4.59.
