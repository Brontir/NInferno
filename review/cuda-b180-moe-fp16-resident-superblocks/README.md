# Prepare resident FP16 expert gate inputs one warp per superblock

Use a clean checkout of NInferno at **4f786813b44c4d2a890b03721daef0129a9a54c7** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages include checks against the baseline and a sampled finite
reference on CPU. Poison, padding and canary checks run before timing.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 5 4301 > repeated-screen.csv
bash unconditional/build.sh "$sm" "$repo" 11 93371 > repeated-unconditional.csv
bash inplace/build.sh "$sm" "$repo" 11 87331 > repeated-inplace.csv
bash twoplanes/build.sh "$sm" "$repo" 11 37909 > repeated-twoplanes.csv
bash confirm/build.sh "$sm" "$repo" 11 28873 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 86, 89 or 120a.
The report script recomputes cells.csv in each folder from raw/*.csv. The reproduction
commands write separate files and leave the archived data unchanged. The screen and
confirmation used different seeds. checks.json records CUDA version and last check per
successful recording. Every measured regression is included in the exported cells.

Each sample compares two CUDA graphs in ABBA or BAAB order. The sample time of
each side is the mean of its two event times per launch. The paired speedup is
the median of the per-sample ratios. The absolute comparison divides the fastest
control median by the candidate median. Controls include the pooled stock side
and an independent identical repeat R. The strict ratio takes the lower of the
paired and absolute ratios. The table gives geometric means over shapes. All
timings use generated BF16 data. These are isolated kernel timings.

The screen includes vector loads with cross-lane exchange (V) and direct reads (D).
The unconditional comparison applies D for every width. Inplace limits the launch to
large rows whose input and output fit together in L2, while allowing aliasing. Twoplanes
also keeps Down on its original path. Confirm includes the scale bytes and a margin of
one activation buffer. F records the original path compared with itself wherever the
new dispatch is disabled. None of those control cells count towards the reported gain.
Each raw file includes the exact row count, width, alias flag and seed.

H is Q5_K, K Q4_K fragment order, T Q3_K, X IQ3_XXS fragment, S IQ2_S fragment, I IQ3_S,
N NVFP4 with a padded tail. Orders N, H and K run below SM90. These are layout probes.
Other eligibility tests such as the weight formats available in a particular build still
apply. Aliased Down inputs are reset before every graph and run once. Separate copies
use four launches in the screen and eight afterwards. Reset is outside the timing.
The host reference uses a per-order layout formula independent of the kernel index,
a binary exponent computed from the finite BF16 row and an FP16 reference conversion.
