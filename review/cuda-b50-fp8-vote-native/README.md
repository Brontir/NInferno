# Non-RDC supplement for FP8 prompt on #2437

The raw sample directories contain run.csv and test.log. The
included source kits run on Linux with nvcc and a host C++20
compiler. Use the explicit trial counts and seeds below. The
source check expects #2437 at 6a3f5211a including the original
git objects. Analysis scripts use Python 3.9+ and the standard
library. Run from this directory. Tests used CUDA 12.8 with
-lineinfo enabled and -rdc=false for the non-RDC object library.

```sh
python3 manifest.py
tar xzf overlay.tgz
python3 source_check.py /path/to/checkout
python3 verify.py >reproduced.csv
diff -u cells.csv reproduced.csv
python3 report.py >reproduced.md
diff -u results.md reproduced.md
# Optional disassembly using nvcc and cuobjdump
python3 compare.py /path/to/checkout 120a 86 89
sm=120a
mkdir final
tar -xzf kits/final.tgz -C final
(cd final && bash run.sh "$sm" 9 22857 >run.csv 2>test.log)
```

To verify that the build option and its manifest entry were the
only changes, pass a directory of corresponding original tarballs
to manifest.py. Use the same names as in kits/. The included
checks.log records this comparison. The raw CPU and GPU setup
is outside graph timings. Each trial averages both arm orders.
Reruns will vary with clock rates and host load.

Use sm=86 on RTX 30, sm=89 on RTX 40 and sm=120a on RTX 50.

The original kit name was fp8.tgz.
The supplied overlay.patch applies to #2437 in an otherwise
unchanged tree. The source check compares renamed stock,
whitespace-normalized overlay and unchanged headers. B is an
experimental control. The stronger ratio uses the faster of A
or B per trial. Each trial shuffles the arms then reverses them.
The cached and append labels refer to the metadata layout.
KV append itself is outside the graph.

The replay forces the FP8 overlay on any target. The patch guards
both changes on NINFERNO_SM120_BLOCK_SCALED_MMA. Use the sm_120a
rows to assess the enabled implementation. The optional compare.py
compiles all prompt CTAs with the gated overlay and with stock
or the enabled version, then compares instruction words.
