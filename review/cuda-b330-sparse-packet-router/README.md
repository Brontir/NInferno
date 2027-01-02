# Use an eight-stage warp for short sparse prefill logits

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 11 70559 > repeated-screen.csv
bash wider/build.sh "$sm" "$repo" 11 27539 > repeated-wider.csv
bash confirm/build.sh "$sm" "$repo" 15 63477 > repeated-confirm.csv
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

Sixteen launches per graph. In the first screen B/D/V use K32
and 4/8/6 stages. In the wider screen B/C use K64 and 4/8 stages,
D/V use K128 and 4/6 stages. For the confirmation D dispatches
the chosen K32 variant or the original kernel. A and R always
use the deployed MMA grid for the width. Labels n1, n2, n3
identify the stock 16×32, 16×64 and 96×64 paths respectively.
Rows gives the token count. K is always 2048.

Compare all 257 FP32 scores per token with the stock bytes and
verify the three padding sentinels in each row and both external
guards. The independent CPU check uses signed dyadic operands
through 4/16 in steps of 1/16 at T=1,8,13,16,19,32,41. Every
partial sum is exact in FP32. Inputs and weights are generated
and reused. Selection, projection and model latency are excluded.
