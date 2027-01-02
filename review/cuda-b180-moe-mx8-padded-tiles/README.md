# Pack resident padded MXFP8 expert inputs in three-warp tiles

Use a clean checkout of NInferno at **4f786813b44c4d2a890b03721daef0129a9a54c7** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages include checks against the baseline and a sampled finite
reference on CPU. Poison, padding and canary checks run before timing.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=120a
bash screen/build.sh "$sm" "$repo" 5 4321 > repeated-screen.csv
bash quads/build.sh "$sm" "$repo" 11 93373 > repeated-quads.csv
bash repeat/build.sh "$sm" "$repo" 17 81801 > repeated-repeat.csv
bash waves/build.sh "$sm" "$repo" 11 49887 > repeated-waves.csv
bash confirm/build.sh "$sm" "$repo" 13 68973 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 120a only.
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

The original screen and first confirmation included both A4x2 and MXFP8.
Only MXFP8 in the ordinary value order (MX) is changed here. The interleaved XW
screen lost and retains its prior implementation. W is the existing warp pack and
counts in the fastest control. Q and E use four or eight lanes. The repeat includes
points around the 5080 losses. The occupancy comparison uses 16, 24 and 32 blocks
per CTA (U, T, Q), and two lanes per group (D). The final run compares just T in the
selected regime, F elsewhere. Identical shapes are pooled in each CSV. The finite
scalar reference independently enumerates E4M3 levels with ties to even. Every output
byte and scale, zero padded slots and guard regions are checked against the baseline.
