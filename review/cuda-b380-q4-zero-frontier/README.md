# settle a zero Qwen4 QSA cutoff at the histogram reset

## Qwen4 first selection word beyond the dense frontier

The selector normally clears the radix histogram and starts voting
positive scores. Count exact zero predicates at the reset barrier.
With at most 512 positive scores, all positives fit. The excess zeros
must be the last ones in pool order. A ballot per word, the total in
later words and the count in higher lanes give exactly that predicate.
Other rows continue into the existing radix selection.

The dispatch is limited to 513–544 pools, up to 32 rows in the score
tile across all sequences. The test extends the existing host partial
sort through both sides of the upper boundary. The runtime compares
actual pool scores. No probability threshold controls correctness.

## RTX 5090 · CUDA 12.8

This is secondary and conditional. On independent rectified scores
the first design had an extra CTA barrier and reached 1.258× in the
five-pair screen. Its all-positive controls lost 6–8%. The revision
uses the histogram reset barrier itself. An independent 11-pair
measurement shows that the graph gains dominate and that eager
execution is close to flat. Positive-only controls still lose about
3%. The original 1.25–2.5× prediction was optimistic. Please evaluate
the zero fraction of real score rows before enabling this widely.

| Set | Cases | Before µs | After µs | Paired | Strict | ≥1.05× | <1× | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All target | 240 | 2.216 | 2.007 | 1.105× | 1.103× | 95 | 50 | 0.925× |
| graph | 120 | 1.720 | 1.415 | 1.216× | 1.215× | 95 | 6 | 0.925× |
| eager | 120 | 2.857 | 2.846 | 1.004× | 1.002× | 0 | 44 | 0.988× |
| All zero | 60 | 2.203 | 1.939 | 1.136× | 1.135× | 30 | 8 | 0.993× |
| 511 positives | 60 | 2.204 | 1.948 | 1.132× | 1.130× | 30 | 10 | 0.979× |
| 512 positives | 60 | 2.122 | 1.936 | 1.095× | 1.095× | 30 | 6 | 0.993× |
| 513 positives | 60 | 2.648 | 2.727 | 0.971× | 0.970× | 0 | 54 | 0.935× |
| Smooth positive | 60 | 2.263 | 2.332 | 0.971× | 0.970× | 0 | 43 | 0.921× |
| Repeated sparse | 60 | 2.212 | 1.950 | 1.135× | 1.133× | 30 | 7 | 0.991× |
| All equal positive | 60 | 2.641 | 2.719 | 0.972× | 0.971× | 0 | 54 | 0.940× |
| Subnormals | 60 | 2.208 | 1.953 | 1.130× | 1.129× | 30 | 16 | 0.983× |
| All profiles | 720 | 2.275 | 2.110 | 1.078× | 1.077× | 245 | 248 | 0.921× |

Input scores for the primary test are the sum of four independent
rectified Gaussians. The additional profiles deliberately exercise
the cutoff, ties, padding and an unsuccessful early test. All words,
including the incomplete pool, matched an independent host partial
sort. The timing scope starts with scores in device memory and ends
after the bitmap, excluding score production and attention. Both
versions were extracted from the same register selector on aeca5ceaa,
including the already published unrelated pool preparation changes.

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
