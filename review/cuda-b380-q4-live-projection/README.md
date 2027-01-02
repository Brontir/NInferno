# project only the live Qwen4 sparse index queries

## Qwen4 indexer query projection near the dense boundary

A prefill over INT8-group64 keys can switch from dense causal attention
to sparse selection partway through a sequence. When even one row
needs selection, ordinary projection multiplies all 2,048 hidden values
against 512 output rows on every token. Only the sparse tails ever
reach scoring. An attended batch can have several such tails.

Project 1–64 live columns in up to eight spans on SM120. Each warp
gathers up to eight columns in registers and runs a 16×8 BF16 MMA
tile along the same 2,048-wide reduction as the staged kernel. Other
blocks of the same launch fill discarded columns with zero. This
leaves the full query plane defined for unchanged downstream readers.
The key projection and all live normalization remain intact.

The guard requires a contiguous 512×2,048 BF16 indexer and a prefill
route with staged summation order. It excludes the invariant profile,
MTP, active sequence batches, holes and chunks outside 1,024–4,096.
A fully dense batch keeps its existing shortcut. This is independent
of the proposal to skip normalization of unused query rows. The
optional reconciliation patch includes the existing all-pools bypass.

## RTX 5090 · CUDA 12.8

Measure the query projection alone, including inactive fill. The
controller already has each attended row's dense count. Device times
exclude construction of the argument and host dispatch. Inputs are
generated BF16 values with real indexer weights. Each width gets a
separate warmup and five graph pilots per stock schedule, then the
fastest median selects the comparator for both timing modes. The
build log lists the ten staged and ten single-K-warp register
schedules per width. The screen uses five pairs. Confirmation changes
seed and repeats eleven pairs, including the stock schedule sweep.

| Set | Cases | Before µs | After µs | Paired | Strict | ≥1.05× | <1× | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen | 580 | 34.168 | 7.394 | 4.622× | 4.619× | 580 | 0 | 2.546× |
| All target | 580 | 34.736 | 7.603 | 4.569× | 4.566× | 580 | 0 | 2.495× |
| graph | 290 | 34.629 | 7.505 | 4.613× | 4.610× | 290 | 0 | 2.534× |
| eager | 290 | 34.843 | 7.701 | 4.524× | 4.522× | 290 | 0 | 2.495× |
| Single | 112 | 28.775 | 7.373 | 3.903× | 3.900× | 112 | 0 | 2.495× |
| Joint | 468 | 36.337 | 7.659 | 4.744× | 4.741× | 468 | 0 | 2.496× |
| 1024 tokens | 74 | 20.142 | 7.202 | 2.795× | 2.794× | 74 | 0 | 2.495× |
| 1535 tokens | 74 | 28.472 | 7.401 | 3.847× | 3.843× | 74 | 0 | 3.226× |
| 1792 tokens | 74 | 31.108 | 7.461 | 4.170× | 4.166× | 74 | 0 | 3.575× |
| 2048 tokens | 74 | 33.065 | 7.527 | 4.392× | 4.390× | 74 | 0 | 3.893× |
| 2052 tokens | 74 | 33.055 | 7.526 | 4.391× | 4.389× | 74 | 0 | 3.901× |
| 2115 tokens | 54 | 33.170 | 7.645 | 4.339× | 4.335× | 54 | 0 | 3.885× |
| 3072 tokens | 52 | 47.852 | 7.898 | 6.061× | 6.056× | 52 | 0 | 4.765× |
| 4095 tokens | 52 | 59.713 | 8.101 | 7.371× | 7.368× | 52 | 0 | 6.616× |
| 4096 tokens | 52 | 59.722 | 8.098 | 7.374× | 7.372× | 52 | 0 | 6.651× |
| Controls | 148 | 19.090 | 7.091 | 2.692× | 2.691× | 148 | 0 | 2.296× |

Every live BF16 result matched all twenty full projections byte for
byte. Inactive columns were zero and output canaries were intact.
Cases vary the live tail from 1 to 64 and use one, two, four or eight
spans. A single sequence cannot contribute more than 2,051 dense
rows. The sweep excludes any greater per-span prefix. Controls at 512
and 768 tokens do not enable dispatch. The added host-side test
covers one-hot row gathers, gaps, an overlapping range and oversized
requests. The three touched translation units compiled locally with
MSVC and nvcc.

### Weight provenance

The [Unsloth Qwen4-35B-A3B GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda)
header identifies Apache-2.0. Bytes 81,241,952 through 83,339,103
inclusive in shard one hold `blk.11.indexer.q_proj.weight`.
UD-IQ3_XXS and UD-Q4_K_M have identical bytes there, counted once.
The reproduction script range-reads both and checks the common
SHA-256 digest
`b35c1264bc81d843e56bb00c9013c34aa46938f12b478efd02531158c9b5dece`.
No weight payload is committed.

The two time columns are geometric means across cases. Each case takes
the median of per-pair average times. Paired speedup takes the median of
the per-pair ratios then their geometric mean across cases. Strict uses
the lower of that median ratio and the ratio of the two medians in each
case. The loss and hit counts and floor use the strict estimate.
Eager calls include the effect of host issue rate. Captured measurements
repeat the submitted operation 16 times in a stream graph.
The harness uses real GGUF weight bytes and generated activations. It does
not establish model throughput or quality. Neither the full model nor
the CTest suite was run.


## Reproduce

Use CUDA 12.8 on an RTX 5090. In each stage directory execute the script with
`bash run.sh > repeat.csv`. The stage's original data is in `timings.csv`.
`samples` lists each order followed by the four measured times in microseconds.
A denotes stock and B denotes the variant. Inputs stay fixed for that case.
Each stage also carries its frozen proposal patch, compiler log and CUDA source.
The adjacent `post.patch` is a review alternative against the combined tree of
#2949 through #2992 on top of aeca5ceaa, tree 1beebd910f68d8f491498d5907a24a073bb74369.
Apply only one integration variant.
