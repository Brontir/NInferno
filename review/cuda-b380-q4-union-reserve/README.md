# build the Qwen4 BF16 and FP8 sparse union once per group

## Reuse the ordered QSA union across heads and splits

The sparse BF16 and FP8 kernel scans the entire group bitmap once in
every split CTA, even the CTAs that find no work. As the context gets
longer, the union stays bounded but those repeated scans keep growing.

On SM120 with 16 query heads, one sequence of 1–8 rows, 128–512 Ki
maximum visible keys and at least 130 reserved splits, build the ordered
union once. Store triples of logical block, physical page and row mask
in the first guaranteed idle split of the FP32 partial plane and stream
the triples in the existing attention kernel. Keep the original merge,
split boundaries, accumulation order and cache formats.

Each live row contributes at most 513 pools. With one or two live rows,
the maximum is ceil(2 × 513 / 8) = 129 splits. With three through eight,
the existing split rule takes at least four tiles per split, again at
most 129. Split 129, numbered from zero, is never read. Each row gives
4,096 words there for at most 1,539 words of metadata. The dispatch
requires a single group and keeps the original allocation and stride.
Invariant and INT8-G64 routes stay unchanged.

## RTX 5090 · CUDA 12.8

Timing starts with cache blocks and query tensors in the basis expected
by the sparse kernel. Both sides include the gated merge. The new
time includes building the list, and neither side includes prior
selection, FP8 query rotation or the KV append. The five-pair screen
tested through 256 Ki and found some losses at 64 Ki. The production
band was fixed at 128–512 Ki before the eleven-pair confirmation.
Short controls are forced through both alternatives in the harness.

| Set | Cases | Before µs | After µs | Paired | Strict | ≥1.05× | <1× | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen ≥65,535 | 352 | 27.861 | 21.099 | 1.320× | 1.320× | 288 | 13 | 0.940× |
| All target | 528 | 46.010 | 22.313 | 2.062× | 2.061× | 528 | 0 | 1.075× |
| graph | 264 | 45.686 | 21.975 | 2.079× | 2.079× | 264 | 0 | 1.080× |
| eager | 264 | 46.336 | 22.656 | 2.045× | 2.044× | 264 | 0 | 1.075× |
| bf16 | 264 | 45.334 | 21.369 | 2.122× | 2.121× | 264 | 0 | 1.097× |
| fp8 | 264 | 46.696 | 23.299 | 2.004× | 2.003× | 264 | 0 | 1.075× |
| Independent | 192 | 50.642 | 26.405 | 1.918× | 1.917× | 192 | 0 | 1.075× |
| 384 shared | 168 | 44.442 | 20.865 | 2.130× | 2.129× | 168 | 0 | 1.097× |
| Identical complete | 168 | 42.687 | 19.685 | 2.169× | 2.168× | 168 | 0 | 1.099× |
| 65535 keys control | 88 | 21.636 | 20.715 | 1.045× | 1.044× | 37 | 14 | 0.939× |
| 65536 keys control | 88 | 22.418 | 20.728 | 1.082× | 1.081× | 58 | 2 | 0.970× |
| 131071 keys control | 88 | 24.954 | 21.117 | 1.182× | 1.181× | 86 | 0 | 1.045× |
| 131072 keys | 88 | 26.210 | 21.296 | 1.231× | 1.230× | 88 | 0 | 1.077× |
| 131073 keys | 88 | 26.228 | 21.325 | 1.230× | 1.229× | 88 | 0 | 1.075× |
| 196613 keys | 88 | 34.571 | 21.639 | 1.598× | 1.597× | 88 | 0 | 1.244× |
| 262144 keys | 88 | 47.725 | 22.237 | 2.146× | 2.145× | 88 | 0 | 1.473× |
| 393216 keys | 88 | 76.989 | 23.087 | 3.335× | 3.334× | 88 | 0 | 1.758× |
| 524288 keys | 88 | 108.637 | 24.462 | 4.441× | 4.440× | 88 | 0 | 2.099× |

Random synthetic caches and selections include shuffled physical pages,
all widths 1–8, equal and differing live rows and partial final pools.
Full gated BF16 outputs must be finite and bit-identical. The union
counts and every packed triple also match the host union. Timing uses
the full 256-split plan. Untimed checks exercise 130, 131 and 170
reserved splits and partial or completely inactive groups. The
production tests add gated BF16 and FP8 rows at the low boundary.

These results depend on the effective split budget. A smaller arena
keeps the previous implementation. The largest contexts are stress
cases for some model quantizations, especially BF16 KV. The BF16
masked prefill route is separate. Local NVCC and C++ compilation
passed for the modified translation units.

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
