# project only live Qwen4 HC prompt endings and retain every carry

## Qwen4 live prompt head with one to eight finalizers

An unfinished prompt can bypass the head entirely in #3003. The last
chunk still has to produce logits. A single prompt consumes its last
mixed column. A joint call consumes exactly the terminal columns of
the clients that finalize. Every token still needs the BF16 carry.

The Q8 head uses the INT8 HC form whose per-column arithmetic stays
the same across widths. Pack the requested residual, block and inject
inputs in extra blocks of the full carry export. Run that existing HC
form at the compact width and scatter mixed rows back to their
original addresses. A single reader uses a contiguous slice instead,
so it needs neither packing nor scatter.

The model guard requires SM120, 512–4,096 tokens, no feature tap,
four streams of width 2,048, FP16 Combine and Q8 head matrices. The
new operation uses less than 1 MiB of the existing full-width mix
scratch. It leaves verify, ordinary decode and full-precision
residuals alone. With #3003 the no-reader shortcut runs first.
On master alone single-sequence prefill conservatively keeps its
last column even if the request has not finished.

## RTX 5090 · CUDA 12.8

The baseline is the complete Q8 HC head plus full residual export.
The candidate includes the full carry, compact HC and applicable
pack and scatter. This excludes the trunk and subsequent vocabulary
projection. The five-pair screen and independent eleven-pair
confirmation use different seeds. Both include ten target widths,
all reader counts 1–8, and smaller controls at 64, 128, 255 and 511
tokens. Absolute latency varies across runs, so both results follow.

| Set | Cases | Before µs | After µs | Paired | Strict | ≥1.05× | <1× | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen | 160 | 110.833 | 27.258 | 4.066× | 4.064× | 160 | 0 | 2.864× |
| All target | 160 | 165.597 | 37.525 | 4.413× | 4.411× | 160 | 0 | 3.339× |
| graph | 80 | 164.873 | 36.916 | 4.466× | 4.464× | 80 | 0 | 3.455× |
| eager | 80 | 166.324 | 38.145 | 4.360× | 4.359× | 80 | 0 | 3.339× |
| 1 live | 20 | 165.605 | 35.097 | 4.717× | 4.716× | 20 | 0 | 3.610× |
| 2 live | 20 | 165.579 | 36.875 | 4.490× | 4.488× | 20 | 0 | 3.558× |
| 4 live | 20 | 165.547 | 36.929 | 4.483× | 4.481× | 20 | 0 | 3.562× |
| 8 live | 20 | 165.594 | 38.742 | 4.275× | 4.274× | 20 | 0 | 3.339× |
| Controls | 64 | 33.814 | 15.821 | 2.137× | 2.136× | 64 | 0 | 1.266× |

For every case, every requested output byte matched the full Q8 mix.
Unrequested columns and trailing canaries stayed intact. The carry
matched the baseline and a separate scalar device calculation of the
approximate sigmoid, fused update, FP16 round-trip and BF16 conversion.
The host test adds a one-column slice and eight ragged endpoints with
both edges at 513 tokens. Local MSVC and nvcc compilation passed for
the three edited translation units.

### Weight provenance

The [Unsloth Qwen4-35B-A3B GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda)
header identifies Apache-2.0. Bytes 355,370,080 through 359,859,295
of shard one contain the Q8 down, FP32 norm and Q8 up. UD-IQ3_XXS
and UD-Q4_K_M have identical bytes there, counted once. The reproduction
script range-reads both and checks the common SHA-256 digest
`35498d1a1d80f3d1c39343ced7da1ac674966c8f31b63ccfcf680c865a6cf6ae`.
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
