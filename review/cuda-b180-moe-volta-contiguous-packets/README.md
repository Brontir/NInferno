# Convert contiguous Volta MoE activations in eight-value packets

Use a clean checkout of NInferno at **4f786813b44c4d2a890b03721daef0129a9a54c7** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages include checks against the baseline and a sampled finite
reference on CPU. Poison, padding and canary checks run before timing.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=70
bash screen/build.sh "$sm" "$repo" 9 53197 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 13 11173 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 70 with CUDA 12.8 on V100, other targets for portability.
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

The V100 is the only production target in these measurements. Runs on other
cards are direct calls to the same preparation kernel, outside their normal route.
Q uses four-value packets and V uses eight. Only the contiguous (flat) V path
is in the patch. F replays stock on padded and strided rows. Rows are token counts.
The grid cap remains at 4096 CTAs. Timings use one to sixteen calls per replay.
Run ninferno_moe_test --part layers from a build containing the patch for integration.
