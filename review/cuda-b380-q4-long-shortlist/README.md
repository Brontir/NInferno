# shortlist long Qwen4 QSA rows before exact top-512 selection

## Exact top 512 for long Qwen4 score rows

The existing selector uses one CTA per row and streams the score buffer
above 16,384 pools. For a small number of long rows most of the SMs are
idle. On SM120, try a parallel first pass for 65,536–262,143 complete
pools and at most eight rows per score tile across all sequences.

* Each sector of 4,096 pools votes into 128 bins using the unpublished
  mask as temporary storage. A final short sector joins its predecessor.
* Compute the bin containing rank 512, the number of scores at or above
  it and each sector's prefix. Binning is monotone. Saturation can
  increase the number of candidates but cannot lose a winner.
* At most 1,024 candidates are gathered in original index order. Resolve
  their original FP32 values and ties by the existing radix selector.
  Scatter into the full bitmap and add the correct causal tail.
  If the boundary bin is too large, stream all scores with that selector.

The score and output layouts stay the same. This costs three more
launches and no additional caller storage. The production integration
uses the one-key streaming specialization for this list and leaves all
register-only and full-width dispatches separate.

## RTX 5090 · CUDA 12.8

The primary grid starts at device-resident score rows and ends at the
full mask. Its stock comparator is the current long-row
`qsa_select_kernel<16>`. The generated scores sum four independent
rectified Gaussians. The five-pair screen and both eleven-pair
confirmations used the same grid. The two confirmations repeat the
same new seed on two runs. All target below combines the two runs,
224 cases each. Host issue rate matters for the four-launch alternative.

| Set | Cases | Before µs | After µs | Paired | Strict | ≥1.05× | <1× | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen | 224 | 41.258 | 11.024 | 3.742× | 3.741× | 224 | 0 | 2.205× |
| Confirmation A | 224 | 41.416 | 14.108 | 2.936× | 2.935× | 224 | 0 | 1.508× |
| Confirmation B | 224 | 38.989 | 11.074 | 3.522× | 3.520× | 224 | 0 | 2.077× |
| All target | 448 | 40.184 | 12.499 | 3.215× | 3.214× | 448 | 0 | 1.508× |
| graph | 224 | 39.751 | 10.959 | 3.627× | 3.626× | 224 | 0 | 2.193× |
| eager | 224 | 40.622 | 14.256 | 2.850× | 2.848× | 224 | 0 | 1.508× |
| Single ≤512 Ki | 204 | 29.049 | 11.572 | 2.510× | 2.509× | 204 | 0 | 1.508× |
| Single 256 Ki | 12 | 28.777 | 10.971 | 2.625× | 2.622× | 12 | 0 | 1.508× |
| Single 384 Ki | 12 | 33.904 | 11.729 | 2.890× | 2.889× | 12 | 0 | 1.987× |
| Single 512 Ki | 12 | 43.904 | 12.077 | 3.634× | 3.634× | 12 | 0 | 2.304× |
| All zero | 28 | 32.977 | 33.864 | 0.974× | 0.973× | 5 | 17 | 0.806× |
| Repeated 23 | 28 | 67.302 | 53.614 | 1.255× | 1.255× | 28 | 0 | 1.100× |
| Small scale | 28 | 38.647 | 32.817 | 1.178× | 1.177× | 24 | 3 | 0.928× |
| Repeated sparse | 28 | 69.005 | 55.038 | 1.254× | 1.254× | 28 | 0 | 1.105× |
| 1,024 equal high | 28 | 64.213 | 12.454 | 5.156× | 5.155× | 28 | 0 | 2.230× |
| 1,025 equal high | 28 | 64.142 | 50.284 | 1.276× | 1.275× | 28 | 0 | 1.105× |
| Subnormals | 28 | 67.458 | 53.470 | 1.262× | 1.261× | 28 | 0 | 1.100× |

The complete grid includes stress cases up to 1,048,575 keys and a
four-client configuration. These are isolated operator shapes. On
Qwen4-35B-A3B with 11 QSA layers, INT8-G64 codes, scales and pooled keys
alone need approximately 3.01 GiB for 256 Ki tokens and 6.02 GiB
for 512 Ki tokens. Weights, execution buffers and non-QSA state are
additional. The single-stream ≤512 Ki subset reaches 2.509×. The
all-zero fallback loses 2.7% in aggregate, with a larger loss on its
slowest case. This patch cannot guarantee a gain on concentrated rows.

### Check with the actual QSA score kernel

Single stream, widths 1, 4 and 8, shuffled physical pages, normalized
Gaussian queries and BF16 pooled keys. Additional controls shrink the
keys to 0.02 or add a shared random direction before normalization.
The chain includes score production and selection while excluding
projections and attention. Eleven ABBA/BAAB pairs per case.

| Set | Cases | Before µs | After µs | Paired | Strict | ≥1.05× | <1× | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normalized select | 18 | 32.893 | 10.125 | 3.247× | 3.245× | 18 | 0 | 2.324× |
| Normalized score+select | 18 | 41.374 | 18.638 | 2.220× | 2.219× | 18 | 0 | 1.827× |
| Low scale select | 18 | 33.957 | 29.415 | 1.154× | 1.154× | 17 | 0 | 1.044× |
| Low scale score+select | 18 | 42.425 | 37.889 | 1.120× | 1.119× | 15 | 0 | 1.028× |
| Correlated select | 18 | 38.081 | 27.313 | 1.395× | 1.394× | 16 | 2 | 0.981× |
| Correlated score+select | 18 | 46.566 | 36.303 | 1.283× | 1.282× | 15 | 2 | 0.981× |
| 256 Ki select | 6 | 25.468 | 9.573 | 2.659× | 2.658× | 6 | 0 | 2.324× |
| 256 Ki score+select | 6 | 31.853 | 16.048 | 1.985× | 1.983× | 6 | 0 | 1.827× |
| 384 Ki select | 6 | 32.832 | 10.313 | 3.184× | 3.181× | 6 | 0 | 2.732× |
| 384 Ki score+select | 6 | 41.852 | 19.206 | 2.179× | 2.178× | 6 | 0 | 1.887× |
| 512 Ki select | 6 | 42.565 | 10.515 | 4.045× | 4.043× | 6 | 0 | 3.441× |
| 512 Ki score+select | 6 | 53.129 | 21.007 | 2.529× | 2.528× | 6 | 0 | 2.149× |

Every consumed score in the chain agreed across both arms. Every
selector output word matched the current implementation and a host
partial sort. The suite also checks padded rows, short live prefixes,
all four tail sizes, repeated scores and the exact list overflow.
The production test extends the existing tiled selector test with
1,024 and 1,025 large tied scores straddling a sector boundary.
Local compilation of the modified CUDA and C++ units passed.

### Shared-memory correctness

The original 262,143-pool trial stopped at the stock launch. Both
kernels report 144 static bytes and a 49,008-byte default dynamic
limit on this device. The last row size requests 49,152 dynamic bytes.
Opt into the larger limit on both sides, including stock streaming
dispatch. The old check only opted in above 49,152 bytes. All tables
use complete reruns with the opt-in and explicit kernel error checks.
A separate score harness initially omitted the required table row
pointer. Its rerun supplies row zero and checks all active scores.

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
