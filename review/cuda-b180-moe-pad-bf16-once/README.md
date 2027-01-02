# Copy a padded expert input and fill its tail in one launch

Use a clean checkout of NInferno at **4f786813b44c4d2a890b03721daef0129a9a54c7** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 9 25013 > repeated-screen.csv
bash first/build.sh "$sm" "$repo" 13 15373 > repeated-first.csv
bash wider/build.sh "$sm" "$repo" 13 15373 > repeated-wider.csv
bash repeat/build.sh "$sm" "$repo" 17 99317 > repeated-repeat.csv
bash confirm/build.sh "$sm" "$repo" 13 69713 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 75, 86, 89 or 120a.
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

Each stock and repeat graph contains a device-to-device 2D copy followed by a
2D memset for each call. The candidate runs a single kernel. Q uses 128 threads
and V uses 256. F replays stock on offset addresses or beyond L2. Width k includes the
padding, whose size is encoded in the format column. Rows are input tokens.
The graph holds 1–24 calls according to the shape. Run ninferno_moe_test
--part layers from a build containing the patch for integration.
