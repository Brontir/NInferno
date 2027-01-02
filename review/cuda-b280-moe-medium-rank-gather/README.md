# Expose four-feature MoE gathers through eight wide warps per SM

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 37501 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 9 78623 > repeated-confirm.csv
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

K in the CSV is hidden width, rows the token count. The format
records top rank count and flags f. Bit zero enables residual, f2–3
have a shared expert, f4–5 add a shared gate. Confirmation requests
programmatic dependent launch with residual enabled, subject to the
normal hardware check. There is no preceding producer in the probe.

Each case compares all output bytes and guard regions to the stock
launch. A CPU check of finite cases accumulates each rank in order
with FP32 FMA, adds the optional gated term and residual and rounds
to BF16. It covers the first 8193 outputs, every 337th and last
1024, or the whole output where smaller. Untimed checks include
nonfinite inputs, optional paths and a non-power-of-two width.
The graph contains 2–64 gathers. For a residual the starting value
is reset before replay. Consecutive launches within a replay may
accumulate residuals again. Correctness uses a single invocation.
