# Retest of the INT8 G64 prompt dispatch

Two independent source trees are tested. The guard_master kit uses
97513f1a08a501c3010e311c90224093be2b6a60. guard_2437 uses
6a3f5211afb4ed2c7f1b57866138cbff82d4e831. A is the respective
original. B includes both unrestricted magnitude reductions from
#2433. C is the proposed compile-time specialization. The fresh
seeds differ between the two bases. Both use -rdc=false and
-lineinfo with CUDA 12.8.

Use Python 3.9+ from this directory. The source verifier requires
a local repository containing both git objects. It compares all
tracked inputs, the canonicalized A/B control source and the actual
tested candidate obtained by either composing the guard over
the existing reductions or applying the complete source patch
to the base. The final proposed comment names the empirical
crossover without attributing it to a particular resource. The
archived diagnostic patch retains the earlier hypothesis.
The final follow-up.patch also updates the forecast and results
against #2433 at f3531645b. source_check.py compares the code
of that follow-up with both tested versions excluding comments
and whitespace. The scheduling cost model changed in #2437. Four
8/2 cases with 2,048 queries and keys therefore use different CTAs
between the bases. All three arms of each case share one schedule.

```sh
python3 manifest.py
tar xzf patches.tgz
python3 source_check.py /path/to/checkout
python3 verify.py >reproduced.csv
diff -u cells.csv reproduced.csv
python3 report.py >reproduced.md
diff -u results.md reproduced.md
```

On Linux with nvcc and g++ extract each kit separately. Use sm=86
for RTX 30, 89 for RTX 40 and 120a for RTX 50.

```sh
sm=89
mkdir guard_master guard_2437
tar -xzf kits/guard_master.tgz -C guard_master
tar -xzf kits/guard_2437.tgz -C guard_2437
(cd guard_master && bash run.sh "$sm" 9 46727 >run.csv 2>test.log)
(cd guard_2437 && bash run.sh "$sm" 9 46187 >run.csv 2>test.log)
python3 guard_compare.py kits/guard_master.tgz 86 89 120a
python3 guard_compare.py kits/guard_2437.tgz 86 89 120a
```

The two optional comparison commands use nvcc and cuobjdump.
For all four head pairs the script compares CTA instruction words
against A on anchored sweeps before sm_120 and B everywhere else.
Local comparison logs use CUDA 13.4.59.

The prompt fixtures use generated data with random page maps,
16/2, 24/4, 8/2 and 16/4 head counts, and non-null and null metadata.
Each geometry has 42 timings and eight extra checks. Append in
the mode column refers to metadata, with KV already populated.
Graphs include the original sweep, parallel and merge schedule.
Each paired trial averages the results from a shuffled arm order
and that order in reverse. The reported ratios are geometric means
of per-cell paired medians. A mixed cell runs both CTA kinds. The
original and unrestricted controls are alternatives for the same
base. Timing differences between the two source trees are outside
this comparison.
