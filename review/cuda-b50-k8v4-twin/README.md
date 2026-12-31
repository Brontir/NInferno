# K8V4 workers on short prompts

The source kits need no checkpoints or external services. Use Python
3.9+ from this directory. The supplied candidate checkout needs git
object 6a3f5211afb4ed2c7f1b57866138cbff82d4e831 for source comparison.

```sh
python3 source_check.py /path/to/checkout
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
python3 analysis.py
python3 crossover.py
python3 variants.py
python3 widths.py
python3 resources.py >resources-recomputed.csv
tar xzf compat.tgz
python3 compat/check.py /path/to/checkout
python3 preserved0.py kits/twin0.tgz /path/to/checkout 89 120a 86
```

The optional last step uses nvcc and cuobjdump to compare all seven
old 24/4 FP8, BF16 and K8V4 CTA instruction streams for each target.
The included preserved0.log is from a local compile, CUDA 13.4.59.
Measurements used CUDA 12.8 with -lineinfo enabled. The primary
recheck matches the attention object's -rdc=false mode. The
in-tree regression case can be run with the built binary.

```sh
ninferno_softmax_attention_test --prefill-shapes-only --kv-dtype k8v4
```

On Linux with CUDA and g++, extract the source tarballs in separate
directories. Use the **explicit seeds below**. The worker archives'
shell defaults differ from the actual seeds in the records.

```sh
for kit in few workers dispatch cross gate twin joint twin0 joint0; do
    mkdir "$kit"
    tar -xzf "kits/$kit.tgz" -C "$kit"
done
sm=120a  # 89 for Ada, 86 for Ampere
(cd few && bash run.sh "$sm" 5 92831 >run.csv 2>test.log)
(cd workers && bash run.sh "$sm" 9 56333 >run.csv 2>test.log)
(cd dispatch && KIT_PART=1 bash run.sh "$sm" 9 78533 >run.csv 2>test.log)
(cd dispatch && KIT_PART=2 bash run.sh "$sm" 9 78533 >run2.csv 2>test2.log)
(cd cross && KIT_PART=1 bash run.sh 86 9 12919 >run.csv 2>test.log)
(cd gate && bash run.sh "$sm" 9 21367 >run.csv 2>test.log)
(cd twin && KIT_PART=1 bash run.sh "$sm" 9 27471 >run.csv 2>test.log)
(cd twin && KIT_PART=2 bash run.sh "$sm" 9 27471 >run2.csv 2>test2.log)
(cd joint && KIT_PART=1 bash run.sh 86 9 75617 >run.csv 2>test.log)
(cd twin0 && KIT_PART=1 bash run.sh "$sm" 9 27471 >run.csv 2>test.log)
(cd twin0 && KIT_PART=2 bash run.sh "$sm" 9 27471 >run2.csv 2>test2.log)
(cd joint0 && KIT_PART=1 bash run.sh 86 9 75617 >run.csv 2>test.log)
g++ -std=c++20 -O2 -DNINFERNO_BUILD_ARCH=120 -Itwin0/src -Itwin0/include -I"$CUDA_HOME/include" boundary.cpp -o boundary
./boundary
g++ -std=c++20 -O2 -DNINFERNO_BUILD_ARCH=120 -Iworkers/src -Iworkers/include -I"$CUDA_HOME/include" guard.cpp -o guard
./guard
```

The boundary check covers 8/2, 16/2, 16/4 and 24/4 for the new in-tree test.
The last host check deliberately uses the **workers** kit. It tests
the rejected scheduling change, reporting 23 changed schedules in
1,843,200. The production variant in **twin0** leaves the scheduler
untouched. KIT_PART=1 covers 16/2 and 24/4. KIT_PART=2 covers 16/4
and 8/2. KIT_PART=0 runs both. Put a new file pair in
results/twin0/DEVICE/ as run.csv and test.log and run
`python3 verify.py results`. Keep different geometry runs apart.

The primary release evidence uses **twin0** and **joint0**.
A is always the previous 64-row tile, B the same with a bank
permutation. CUDA Graphs time the full launcher and merge on shuffled
synthetic pages. No model or serving run. Comparisons include guarded
BF16 output in every phase and workspace byte comparison after few.
Each trial averages a random ordering and its reverse. Ratios compare
to A or the faster of A and B in that trial. Cell results are medians,
aggregate ratios and times are geometric means over the cells.

- **few** forces the alternative grid even where too many CTAs are
  needed. C is 64 query rows over eight staging warps, D 32/2,
  E 32/4, F 32/8, G 16/4, H 16/8 and I 64/8 with bank permutation.
  The worker_grid and route columns report the **16-row** admission
  counterfactual for comparing H against all other candidates.
- **workers** attempts admission through the host scheduler. C is
  16/8 workers on the admitted path and A outside. D uses the bank
  permutation on both paths. This scheduling change is rejected.
- **dispatch** uses the 16/8 candidate in C after scheduling. The
  worker path uses the bank permutation. Its fallback is A unchanged.
  The old_launch.cuh control has only its function name changed.
- **cross** applies the same test to an independent Ampere E4M3
  conversion patch in all arms. The other code is identical, with
  a fresh seed. Source verification prints the FP8 header SHA-256.
- **gate** forces the alternative grid. C is 16/8 banked, D 32/2
  ordinary, E 32/4 banked, F 32/8 banked, G 64/8 banked. As in
  the first pilot, the route label answers where a 16-row grid
  fits. The analysis compares the 32-row alternatives on those
  same shapes and also reports 32-row coverage beyond those shapes.
- **twin** uses the proposed 32/8 kernel through production dispatch
  in C. The route and worker_grid columns reflect the actual 32-row
  admission. Only this variant is in the submitted implementation.
- **joint** is the same test with #2444 in all arms. The conversion
  and common timing harness are checked by source_check.py.

crossover.py compares candidate policies on the same forced gate
replay. Count each of 50 test points once per board and use stock
outside the worker guard. The resulting sum of microseconds saved
is for selecting one worker size on this grid, without assumptions
about how often the corresponding prompts occur in use.

- **twin0** and **joint0** run with -rdc=false for the non-RDC
  attention library. All earlier standalone measurements used
  -rdc=true. These confirmations preserve the source, seed and
  timings protocol. Analyze the flags separately.

variants.py reports per-pair contrasts for the forced gate experiment
and crossover.py reports the fixed-grid policy comparison.
compat/ has an optional resolution against the BF16/FP8
short-prompt kernel in #2446. The supplied snapshot includes the
original exploratory documentation of the relocatable build. Use pair-after-twin.patch for adding the pair
on top of the workers or twin-after-pair.patch for adding worker
source on top of the pair. The latter also needs workers-docs.patch
to reproduce the worker proposal log. The verifier applies the
patches in disposable git indexes and compares trees. This check
concerns source integration only. No timing of the combined BF16,
FP8 and K8V4 overlay is claimed here. The Ampere conversion is
separate. Files in compat/ are for scratch checkouts of the stated
base. Newer commits may have different proposal logs.
