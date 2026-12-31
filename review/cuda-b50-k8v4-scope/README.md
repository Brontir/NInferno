# K8V4 scope check for the follow-up to c26657fbe

On the first draft the shared conversion loop changed generated
instructions on some FP8 and masked-QSA instantiations. The
follow-up restores the original conversion expression for row-scaled
FP8 V. On the 32-key schedule it also removes the unnecessary
device-class lookup and makes the old launch directly. Both choices
are compile-time.

Run with the revised PR checked out and the original timed live kit.
The checkout needs local git objects for c4a603922 and c26657fbe.

```sh
python3 verify_routes.py /path/to/checkout /path/to/kits/live.tgz 86 89 120a 75
```

The script compiles production translation units as relocatable
device code with nvcc and compares every cuobjdump SASS code word
of the tiled kernels matched by full symbol name. The FP8, masked
QSA and sm_75 rows compare against c4a603922. The K8V4 rows for
sm_86, sm_89 and sm_120a compare against c26657fbe, checking those
sources against the original timing kit ignoring whitespace. No GPU
or weights are needed. The local comparison used CUDA 13.4.59.
Compiler-specific results do not prove machine-code identity under a
different compiler, including the CUDA 12.8 used for device timing.

The earlier source_check.py, if used, checks the original timed
headers. This addendum handles the follow-up, including the restored
fallback code that differs from those files.
