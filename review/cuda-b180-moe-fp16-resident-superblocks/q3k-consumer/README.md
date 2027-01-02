## Follow-up with the Q3_K consumer

The previous operator measurement isolates the preparation. I also compared the
two-node CUDA graph from that copy through the grouped Q3_K GateUp, including the
SwiGLU store. It uses 256 experts, top eight, 2,048 input channels and 512 output
channels. The generated inputs use uniform and skewed assignments, 43–2,048 tokens
and a unit projection with known BF16 output. All activation words, scales, guards
and every BF16 output agreed.

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12.8.93 | 795.794 | 794.049 | 1.000x | 0.998x | 0/8 | 5 | 0.989x |
| RTX 3090 | 12.8.93 | 375.126 | 372.984 | 1.002x | 0.999x | 0/18 | 8 | 0.969x |
| RTX 4070 Ti | 12.8.93 | 581.612 | 580.611 | 1.001x | 1.000x | 0/22 | 9 | 0.997x |
| RTX 4090 | 12.8.93 | 322.541 | 321.772 | 1.001x | 1.000x | 0/22 | 9 | 0.995x |
| RTX 5080 | 12.8.93 | 369.291 | 367.920 | 1.004x | 1.001x | 0/22 | 6 | 0.987x |
| Pooled | | 427.376 | 426.017 | 1.002x | 1.000x | 0/92 | 37 | 0.969x |

This table covers 92 cells on the new path. For the other 18 cells
the predicate uses the old kernel. The paired fallback mean was
1.000x. The matrix stage dominates this pair. Treat the speedup reported
above as specific to preparation. I also tried writing short-job epilogues directly
from registers with the prior copy. That alternative gave 0.981x and was
discarded.

Each sample compares two CUDA graphs in ABBA or BAAB order. The sample time of
each side is the mean of its two event times per launch. The paired speedup is
the median of the per-sample ratios. The absolute comparison divides the fastest
control median by the candidate median. Controls include the pooled stock side
and an independent identical repeat R. The strict ratio takes the lower of the
paired and absolute ratios. The table gives geometric means over shapes. All
timings use generated BF16 data. Times here cover both kernels.

Run from this directory. Set repo to the absolute path of a clean NInferno checkout
at 4f786813b44c4d2a890b03721daef0129a9a54c7. Set sm to 86, 89 or 120a for the current GPU.

```bash
bash linked/build.sh "$sm" "$repo" 9 53077 > repeated-linked.csv
python3 report.py
```

D is the new preparation followed by the same Q3_K consumer. F is the identical
fallback. V is the rejected register-store exploration on top of the original
copy. The control A and its repeat R are the original pair. All runs use nine
samples and one graph replay per event pair. The scalar host oracle checks the
activation layout and powers, and a single nonzero input with unit weights checks
the entire activated output. Seed and scope are reported in linked/raw/*.csv.
The script regenerates cells.csv from these timings. This is supplementary evidence.
