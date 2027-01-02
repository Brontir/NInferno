# Fold sparse routed reduction into the shared Q8 projection

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 59229 > repeated-screen.csv
bash scale/build.sh "$sm" "$repo" 9 59103 > repeated-scale.csv
bash width/build.sh "$sm" "$repo" 15 23619 > repeated-width.csv
bash confirm/build.sh "$sm" "$repo" 13 67253 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 86, 89 or 120a.
The report script recomputes cells.csv in each folder from raw/*.csv. The reproduction
commands write separate files and leave the archived data unchanged. The screen and
confirmation used different seeds. checks.json records CUDA version and last check per
successful recording. Every measured regression is included in the exported cells.

Each sample compares two CUDA graphs in ABBA or BAAB order. The sample time of
each side is the mean of its two event times per residual update. The paired speedup is
the median of the per-sample ratios. The absolute comparison divides the fastest
control median by the candidate median. Controls include the pooled stock side
and an independent identical repeat R. The strict ratio takes the lower of the
paired and absolute ratios. The table gives geometric means over shapes. All
timings use generated BF16 data. These are isolated stage timings.

Each graph contains eight residual updates, either eight
reduction / projection pairs or eight fused kernels. Restore
residuals by device copy before timing each graph. Validate
one application separately. K is 512, rows is the token count.
Suffix zero shuffles every index, suffix one uses rank-major
slots. B/D/V in the first screen use 1/2/4 warps and 3/3/4
raw stages. The scale screen tests 1/2/1 warps with 4/4/6 stages.
D in the width sweep fuses through 32 tokens. D in confirmation
adds the cap on warp tiles. The independent CPU reference follows
the rank-ordered FP32 fused multiply-add chain and compares the
final BF16 residual update byte for byte.

Both this change and its sibling for the shared gate / up include
the same new sparse_moe_q8_warp.cuh byte for byte. Either patch
can stand alone. Keep a single file and include when integrating
both. The two use different K, output layouts, launches and
validation. Neither result includes the other operator.

Across the probes, the weights are generated signed Q8 codes
with dyadic FP16 group scales (2^-9, 2^-8 or 2^-7). Require
stock-identical BF16 bytes for dense inputs and check both output
guards. The separate CPU reference uses activations with eight
designated dyadic positions per token so both the BF16 weight
conversion and MMA sums are exact. Results cover warm repeated
weights. They do not predict cold-cache or full-model latency.
