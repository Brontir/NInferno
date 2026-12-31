# Ampere QK and query conversion replay

Run the Python scripts with Python 3.9 or later from this directory.
The source checks require a checkout of the candidate with the git
object 6a3f5211afb4ed2c7f1b57866138cbff82d4e831. The supplied kits
are self-contained and use no checkpoints or external services.

```sh
python3 source_check.py /path/to/checkout
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
python3 analysis.py
python3 preserved.py kits/release.tgz 89 120a
```

The optional last step uses nvcc and cuobjdump to compare all 16
preexisting FP8 and K8V4 CTA instruction streams for a target. The
included preserved.log is from a local compile, CUDA 13.4.59.
Measurements used CUDA 12.8. No non-Ampere GPU timing in this set.

Run on Linux with an Ampere GPU, CUDA and g++. Extract each kit
into its own empty directory. Retain the explicit seeds.

```sh
for kit in pilot compact release; do
    mkdir "$kit"
    tar -xzf "kits/$kit.tgz" -C "$kit"
done
(cd pilot && bash run.sh 86 5 74129 >run.csv 2>test.log)
(cd compact && bash run.sh 86 5 93967 >run.csv 2>test.log)
(cd release && KIT_PART=1 bash run.sh 86 9 91337 >run.csv 2>test.log)
(cd release && KIT_PART=2 bash run.sh 86 9 91337 >run2.csv 2>test2.log)
```

KIT_PART=1 covers 24/4 and 16/2, KIT_PART=2 covers 16/4 and
8/2, and KIT_PART=0 runs both together. Save one pair of files as
run.csv and test.log in results/release/DEVICE/ and rerun
`python3 verify.py results`. The output checks require the right
shape list, launch sizes, trials, seeds, arms, finite times,
same schedules and the full exactness PASS markers.

A is always #2437 at 6a3f5211a. B overlays #2434 on it. In pilot,
C is signed QK, D both, E/F C/D with adjacent x4 key loads. In
compact, C is signed QK, D the query encoder, E both and F both
plus #2434. Release C is the actual production checkout including
both changes without #2434. F and K in the kv column stand for
FP8 and K8V4. Scratch is initialized identically before each call,
including unoccupied space. Timing excludes host setup and H2D
copies. CUDA Graphs replay the prompt stage including its merge.

Each trial uses random order then its reverse, averaging the two
timings per arm. Pairwise ratios compare to A or the smaller of
A and B in that trial. Cell results are medians, aggregate ratios
and aggregate times are geometric means. Distinct KIT_PART suites
on RTX 3080 have separate directories. Short widths exercise the
fast prefill profile. Direct decode may select other paths.
