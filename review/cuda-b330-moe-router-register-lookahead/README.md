# Prefetch both BF16 router operands before each MMA turn

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 51413 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 35539 > repeated-confirm.csv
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

Twelve launches per graph. W is the existing register MMA
schedule the caller uses with the staged router disabled. Include
W in the fastest control median. B/C/D/V in screening use 4/4/8/2
steps per turn and 1/2/1/1 warps per CTA respectively. D in
confirmation is the new launch_router_staged dispatcher. A and R
use the original dispatcher. Each arm writes only FP32 logits.

K is the hidden width, rows gives the token count. The label
records the number of eight-column tiles per warp in the staged
control (n1 or n2), expert count e and input profile p. Zero is
contiguous with no bias. One and two add eight padding elements
per activation row and use BF16 or FP32 bias respectively. Enable
PDL for those profiles on SM90 and newer. Timing uses reused,
generated weights and inputs, without a concurrent dependent grid.
Compare the entire FP32 output plane to stock including on dense
inputs. Check sentinels. An independent CPU calculation uses
dyadic weights and inputs with exact products, partial sums and
biases. Exercise partial token packets and incomplete expert groups.
Selection, packing and the expert layers are outside this timing.
