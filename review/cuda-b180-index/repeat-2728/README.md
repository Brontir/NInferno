# Mandatory full projection after the shared cost moved in #2719

This independent confirmation uses base 36be89edc7d2e0a05d171eadd04c75107dd9653e and head a7c63dade34f0612b0f5c5d38d6a08ebc0d4c88a. Both source checksums are pinned. The harness is identical to the one in the original proposal. The new base uses kLoneHeadRow (1.5) from head_copy_price.h. The changed device code differs from the original proposal only in this include and constant name.

| GPU | Group | Stock µs | Patch µs | Paired × | Strict × | ≥1.05× | <1× | Floor × |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled | all | 2952.293 | 2040.598 | 1.447 | 1.445 | 96/96 | 0 | 1.382 |
| Pooled | common | 1157.976 | 1165.025 | 0.994 | 0.992 | 5/96 | 77 | 0.879 |
| Pooled | mask | 2952.102 | 2042.814 | 1.445 | 1.444 | 96/96 | 0 | 1.381 |
| Pooled | primary | 2952.198 | 2041.706 | 1.446 | 1.445 | 192/192 | 0 | 1.381 |
| RTX 3070 | primary | 5375.624 | 3680.422 | 1.461 | 1.459 | 48/48 | 0 | 1.381 |
| RTX 4070 Ti | primary | 4447.640 | 3133.364 | 1.419 | 1.419 | 48/48 | 0 | 1.390 |
| RTX 5080 | primary | 2382.241 | 1666.077 | 1.430 | 1.429 | 48/48 | 0 | 1.385 |
| RTX 5090 | primary | 1333.636 | 904.417 | 1.474 | 1.473 | 48/48 | 0 | 1.399 |
| Pooled | rest | 2023.250 | 2023.093 | 1.000 | 0.999 | 0/16 | 14 | 0.999 |

Primary combines full-logit and mask calls. Common and rest are controls. The strict ratio compares the faster stock visit in each pair with the candidate mean. The floor is the minimum of the per-case median strict ratios. Compare the controls when evaluating traffic with few mandatory projections. No full model was run.

Use a checkout at the updated head plus its history. Replace 89 with 86 for Ampere or 120a for Blackwell. Results CSV adds the GPU, toolkit and scenario labels to the timed rows.

    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv
