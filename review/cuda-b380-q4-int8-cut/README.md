# skip discarded Qwen4 index queries at the INT8 prefill cut

## QSA prefill across the dense boundary

With INT8-G64 KV, one prefill segment may use dense attention up to
rank 2,050 and the sparse selector beyond it. The model still normalizes
and rotates every index query before taking the suffix. This is separate
from all-dense preparation and #2950. Every key is needed because a
pool can straddle the cut.

Allow a one-sequence, unpadded query suffix and issue four pools per CTA
plus one CTA per remaining query. The query projection, arena sizes, all
key arithmetic and all positions stay in their original places. The
new model dispatch needs at least 1,024 rows, a strict cut and a dense
fraction of at least 7/8. No other branch changes policy.

## RTX 5090 · CUDA 12.8

This times the index preparation kernel. Forecast 1.7–4×. The
confirmation falls below the prediction in eager execution. The
four-pool screen won, then a different seed and host run used 11
pairs per cell. The screen used five. Included widths through 2,304,
both one and three position axes, shuffled physical pages, unfinished
pools, short controls and denser sparse tails.

| Set | Cases | Before µs | After µs | Paired | Strict | ≥1.05× | <1× | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen, 1 pools per CTA | 148 | 3.335 | 1.824 | 1.829× | 1.827× | 148 | 0 | 1.356× |
| Screen, 4 pools per CTA | 148 | 3.335 | 1.739 | 1.918× | 1.916× | 148 | 0 | 1.432× |
| All target | 148 | 3.483 | 2.304 | 1.512× | 1.511× | 128 | 10 | 0.992× |
| graph | 74 | 3.386 | 1.754 | 1.931× | 1.930× | 74 | 0 | 1.505× |
| eager | 74 | 3.584 | 3.027 | 1.184× | 1.183× | 54 | 10 | 0.992× |
| Out of band | 100 | 3.144 | 2.360 | 1.333× | 1.331× | 68 | 17 | 0.983× |

All consumed FP32 queries and the entire BF16 pool allocation matched
stock byte for byte. A canary checked the ignored query prefix. A
separate host FP64 reference checked the consumed values and the
written pools. The added C++ test resets the pool allocation to its
prior bytes and verifies a suffix against a complete call.

The experiment includes the pool helper refactor in #2984 and the
optional bitmap view in #2950, both inactive on this mixed path. On
aeca5ceaa the equivalent variant takes the same four pool warps with
the pool code inline. The evidence includes a companion patch for the
combined source. When carrying this past #2950, keep both optional
arguments and the existing all-pools branch. Local MSVC, nvcc and
C++ compilation passed on the combined source.

The two time columns are geometric means across cases. Each case takes
the median of per-pair average times. Paired speedup takes the median of
the per-pair ratios then their geometric mean across cases. Strict uses
the lower of that median ratio and the ratio of the two medians in each
case. The loss and hit counts and floor use the strict estimate.
Eager calls include the effect of host issue rate. Captured measurements
repeat the submitted operation 16 times in a stream graph.
Inputs are synthetic. These measurements do not establish end-to-end
model speed or quality. The CTest suite and real checkpoints were not run.


## Reproduce

Use CUDA 12.8 on an RTX 5090. In each stage directory execute the script with
`bash run.sh > repeat.csv`. The stage's original data is in `timings.csv`.
`samples` lists each order followed by the four measured times in microseconds.
A denotes stock and B denotes the variant. Inputs stay fixed for that case.
Each stage also carries its frozen proposal patch, compiler log and CUDA source.
The adjacent `post.patch` is a review alternative against the combined tree of
#2949 through #2992 on top of aeca5ceaa, tree 1beebd910f68d8f491498d5907a24a073bb74369.
Apply only one integration variant.
