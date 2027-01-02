# Overlap three input packets in the Gemma 4 split router

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 11 95859 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 13 83579 > repeated-confirm.csv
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

Twelve launches per graph. Input, router and per-channel FP32
scales are generated and reused. Screen B/D/V have three, four
and five weight slots. D in confirmation selects the proposed
dispatcher. A and R use the stock code. Rows gives the number
of tokens. K is always 2816 with 128 experts and two splits.

Compare the two FP32 partial logits for every expert and both
partial sums of squares for every token byte for byte with stock.
Check guards and also test T=1,8,13,16,19,32,41 independently.
For this CPU reference, BF16 values are signed multiples of 1/16
through 2/16. Scale by 1+1/256 to exercise a nonzero residual.
The dyadic products and partial sums fit exactly in FP32.
Selection, expert projection, graph dependencies with adjacent
operators and model latency are outside the comparison.
