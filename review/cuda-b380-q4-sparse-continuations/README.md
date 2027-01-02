# batch Qwen4 INT8 sparse attention for short joint continuations

## Qwen4 joint text prefill · one sparse call for several continuations

The model packs the projected rows and then serializes the following
six operations per sequence. Each already understands a batch axis.

1. Prepare index queries and pool keys.
2. Score pooled keys.
3. Select pools and preserve the causal partial pool.
4. Append INT8-G64 KV.
5. Compute partial attention.
6. Merge the splits in order and apply the gate.

For Qwen4-35B-A3B geometry on SM120, group four to eight equal-width
continuations of one to four tokens each, all beyond the dense cut.
Require contiguous table-row IDs in the packed view, single-axis RoPE,
no padding and fewer than 16,384 visible keys. The histories may differ.
The guard keeps other cases on the per-sequence loop. The largest score
plane is 32 × 4,095 floats. The existing prefill plan reserves the
same total row count, including INT8 row partials.

This only helps joint prompt calls that meet these guards, including
the existing requirement of resident PLE for this path. A single chat,
MTP, unequal widths and ordinary decode do not use this change.

## RTX 5090 · CUDA 12.8

Timed the six operations starting with device-resident projected
inputs. The baseline uses six launches for every client with that
client's own context length. The alternative uses six launches in
total with the longest history setting the envelope. Neither side
includes the projections, CPU dispatch checks, prompt scheduling,
commit or other layers. The harness launches the production kernels
directly. The screen used five ABBA/BAAB pairs. Confirmation changed
the seed and used eleven pairs in a separate process.

| Set | Cases | Before µs | After µs | Paired | Strict | ≥1.05× | <1× | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen | 640 | 78.321 | 18.251 | 4.292× | 4.291× | 640 | 0 | 2.732× |
| All target | 640 | 89.518 | 19.038 | 4.702× | 4.700× | 640 | 0 | 2.738× |
| graph | 320 | 76.363 | 17.863 | 4.275× | 4.274× | 320 | 0 | 2.738× |
| eager | 320 | 104.940 | 20.290 | 5.172× | 5.168× | 320 | 0 | 3.392× |
| 2 clients (control) | 128 | 30.836 | 15.924 | 1.936× | 1.935× | 128 | 0 | 1.773× |
| 3 clients (control) | 128 | 46.085 | 16.431 | 2.805× | 2.803× | 128 | 0 | 2.340× |
| 4 clients | 128 | 61.303 | 17.161 | 3.573× | 3.571× | 128 | 0 | 2.738× |
| 5 clients | 128 | 76.812 | 17.639 | 4.356× | 4.353× | 128 | 0 | 3.315× |
| 6 clients | 128 | 92.053 | 19.140 | 4.810× | 4.808× | 128 | 0 | 3.311× |
| 7 clients | 128 | 107.612 | 20.208 | 5.324× | 5.322× | 128 | 0 | 3.571× |
| 8 clients | 128 | 123.240 | 21.359 | 5.770× | 5.768× | 128 | 0 | 3.921× |
| Unequal histories | 320 | 89.397 | 19.004 | 4.704× | 4.702× | 320 | 0 | 2.738× |

The test grid covers every width in range, 2–8 clients, eight
visible-key limits from 2,055 through 16,383, shuffled physical pages
and table IDs, independent RoPE offsets and mixed or equal starting
lengths. The 2–3 client controls stay outside the dispatch.

For correctness, each old call saved its own intermediate scratch.
All queries, used scores, entire pools, KV bytes and scales and finite
gated outputs matched byte for byte. Both mask layouts also matched
an independent host partial sort, including ties and the causal tail.
Timed serialized calls reuse scratch. Added G64 test cases at both
width limits with eight different histories. Local MSVC/nvcc compilation
of the edited model and test translation units passed.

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
