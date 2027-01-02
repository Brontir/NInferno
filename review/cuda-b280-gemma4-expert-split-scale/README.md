# Share a split reciprocal for Gemma 4 A4 expert encoding

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=120a
bash screen/build.sh "$sm" "$repo" 7 98053 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 77617 > repeated-confirm.csv
bash long/build.sh "$sm" "$repo" 9 42133 > repeated-long.csv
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

Format kind0 assigns each token to eight experts at a random
rank offset. kind1 uses the same eight IDs and kind2 draws from a
small interval. The columns are in expert order. K is the hidden
width 2816 and rows the number of input tokens, eight columns each.
The timed region starts after routing. It omits the grouped GEMM,
model loading and inference. Only SM120a uses this A4 path.

In confirmation and long-slice testing, W and S are extra controls
using pack_a4_group in place of quantize_nvfp4_k16 with 256 and
128 launched threads. The strict comparison includes both. D is the
128-thread split-inverse candidate. In the first screen B used the
dense routine, D, F and H were 256, 128 and 64 split-inverse threads.
In the long sweep F and H use 176 threads per assignment with split
and dense math respectively, I uses 96 threads. The independent stock
repeat is R throughout. A repeated board suffix means another trial.

All output code and scale bytes, including poison cases, match stock.
The CPU independently finds the nearest finite E4M3 and E2M1 levels
with ties to even on every third group in sampled assignments. The
halfway kernel also checks both signs, exact midpoint and eight
adjacent FP32 values on either side of every E2M1 boundary, plus
signed zero, for every positive finite E4M3 divisor. The 31752
quotients must agree with scalar division bitwise. Confirmation
cycles every raw BF16 input pattern, including NaNs and infinities,
through an untimed poison check. Buffers are guarded.
