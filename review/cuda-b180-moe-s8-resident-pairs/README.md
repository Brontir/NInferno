# Form resident W4A8 expert codes and sums in lane pairs

Use a clean checkout of NInferno at **4f786813b44c4d2a890b03721daef0129a9a54c7** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages include checks against the baseline and a sampled finite
reference on CPU. Poison, padding and canary checks run before timing.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash first/build.sh "$sm" "$repo" 5 4301 > repeated-first.csv
bash screen/build.sh "$sm" "$repo" 7 83901 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 81779 > repeated-confirm.csv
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

W and S are independent forced warp and flat single-thread kernels. Both count in
the fastest control median. The first screen includes Q and E for four and eight lanes.
The second screen compares direct integer I to byte extraction after a power-of-two
shift on one, two or four lanes (U, D, Q). Confirmation keeps I only over the full
occupancy and cache-fit guard. F denotes replaying stock on the fallback. No F timings
count towards the claim. The finite scalar reference takes each group maximum, rounds
and clamps signed codes individually and sums them before multiplying by the scale.
Guard and poison runs include nonfinite BF16 and every output plane.
