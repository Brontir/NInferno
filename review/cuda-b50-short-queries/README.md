# Short causal prompt experiments for #2410

The timing unit is one call of the grouped prompt launcher, including the original reduction and merge. The public BF16 and FP8 launch functions are invoked by arm B of the final kits. The other arms use scoped launchers with the same scheduling and workspace inputs. No weights, network requests or host profiling data are required.

## Run an offline audit

Use Python 3.10+ and coreutils inside this directory.

~~~sh
sha256sum -c SHA256SUMS
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
~~~

The verifier checks kit hashes, per-kit inventories, device and seed labels, shapes, original key-block counts, one-wave eligibility, audit totals, finite event times, arm presence and every round. A fresh GPU run is needed to reproduce the actual kernel checks.

## Reproduce both final comparisons

The kits include the needed CUDA headers and test fixtures. The measurements used Linux with CUDA 12.8.93, Bash, sha256sum and a supported GPU. Change 89 to 86 for RTX 3090 or to 120a for RTX 5080 or 5090. Each launch uses four geometries and compiles multiple controls, so allow a few minutes on slower CPUs.

~~~sh
mkdir bf16 fp8
tar xzf kits/proofb.tgz -C bf16
tar xzf kits/proof8.tgz -C fp8
(cd bf16 && bash run.sh 89 9 62047 >run.csv 2>test.log)
(cd fp8 && bash run.sh 89 9 62043 >run.csv 2>test.log)
~~~

The packets start from #2437 at 6a3f5211afb4ed2c7f1b57866138cbff82d4e831. The BF16 cache holds BF16 keys and FP16 values. The FP8 cache holds row-scaled E4M3 keys and values. The harness generates deterministic finite BF16 queries and cache rows and shuffles the page mapping. It supplies a small arena and current-device glue. Here the visible capacity is exactly the prefix plus the call width. A larger declared capacity in a session can change the block count and the admission decision. No KV append, host batching, model execution or end-to-end throughput is measured.

### Final kits

| Kit | Arm | Definition |
| --- | --- | --- |
| proofb | A | Original #2437 BF16 schedule and kernel |
| proofb | B | Public bf16_kv_prompt with this patch |
| proofb | C | Original BF16 whole codec on forced 32-row CTAs |
| proofb | D | Final BF16 specialization alongside the other branches' hooks |
| proof8 | A | Original #2437 FP8 schedule and kernel |
| proof8 | B | Public fp8_kv_prompt with this patch |
| proof8 | C | #2437 plus the SM120 conversion from #2434, Ampere conversion and K8V4 workers |
| proof8 | D | C with this patch integrated |
| proof8 | E | C with ordinary 32-row CTAs forced on parallel launches |

The CUDA event duration per graph is divided by four invocations for at most 4,096 visible keys, or by two invocations otherwise. Workspace, graph setup and upload are outside timing. Two launch warmups precede nine rounds of a shuffled order and its reverse. Every arm produces a pair of event times per round. Each arm's time is the median of those pair means. A ratio is the median of same-round A-to-arm ratios. The best comparator maximizes that ratio against A among the controls, including A itself at 1. For BF16 the controls are A and C, and for FP8 A, C and E. The resulting vs_best is the median of direct best-control-to-arm ratios. For the integrated FP8 arm, vs_baseline specifically uses C, isolating the incremental effect after the earlier FP8 work. Geometric means give each device, head pair, width, prefix and metadata mode equal weight. No sample is filtered on timing.

The 32-row launch has four physical warps, two per sixteen query rows. It reuses the live codec for QK and PV. BF16 and FP8 with two FP16 sums exchange packed halves and add upper plus lower in FP32. FP8 with a single FP32 sum instead exchanges two sets of four score columns after the full reduction over 256 dimensions. Each warp retains half the independent PV dimensions, repeats softmax and stores a separate half of the same row. Only the first warp publishes statistics. A CTA shares 8 KiB for the exchange. Its dynamic total is 88 KiB for BF16 and 48 KiB plus 256 bytes for FP8.

For each parallel launch, admission requires a compatible tile and

~~~text
ceil((query_heads / kv_heads) * remaining_queries / 32) * kv_heads * launch_blocks <= SMs.
~~~

BF16 additionally needs the existing whole-tile few-row path. The schedule, sweep boundary, block cuts, command count, partial layouts and merge stay unchanged. For example, 16/4 heads and width 17 after 2,048 keys give 36 CTAs instead of 24. At width 64 after 8,192 keys even the RTX 5090 has fewer than the required 288 SMs. Fallback samples are retained separately in cells.csv. They must be assessed against the same deployed path, because a forced smaller grid can differ from either implementation's automatic policy.

### Byte checks

The comparison checks all output bytes, including any inactive positions and the sign of zero, plus the entire scratch buffer and its guards. The harness compares complete buffers byte for byte against the original code. The original active outputs must be finite and no output can retain its sentinel. The final kits use head counts 16/4, 16/2, 24/4 and 8/2. For each geometry there are 24 timed cells and 53 untimed audits.

- Mode 0 passes valid-count and table-row pointers. Mode 1 passes neither. Widths 17, 33, 64 and 96 cover prefixes 0, 527, 2048, 4089 and 8192 for mode 0, and widths 17 and 64 at 2048 and 8192 for mode 1.
- The audits include 4 through 513 columns with tails, the specific width 513, valid 510, prefix 6789 case, signed-zero values and no valid rows, the two sides of a 36-SM boundary and a workspace limited to three partial blocks. The last forces launches in chunks when the planner admits them.
- proofb checks A against B, C and D on all calls. proof8 checks A against B, C and D on all calls and against E on timed ones. Inputs for the wider pilots and the proof use different seeds.

### Earlier experiments

Each earlier kit runs as above with its own seed and round count. They have separate arm mappings. The raw CSV and compiler/test output for every completed packet are in samples by phase and device.

| Kit | Rounds | Seed | Contents |
| --- | ---: | ---: | --- |
| pilot | 7 | 51101 | BF16 original A, ordinary 32-row B, 64-row pairs C/D and 32-row E, with F/G converting keys once. D through G issue the next keys at the exchange barrier. |
| share | 7 | 51103 | BF16 original A, ordinary 32-row B, prior E as C. D/E use shared queries and 128/64-bit stores, F/G issue the next keys early. |
| fp8 | 7 | 51105 | Original A, #2434 as B, ordinary 32-row C, pairs D/E late/early and F paired 64-row. |
| proof | 9 | 62041 | BF16 before factoring the common exchange. A original, B public, C ordinary 32-row, D earlier register-query pair. |

The FP8 prediction also considered 16-row CTAs. The screen measured 32 and 64 rows only. A 16-row variant remains untested. The pilot rejected doubling work on all 64-row CTAs. More warps per CTA alone could slow a short call, and 32-row CTAs dispatched past a full wave could lose more than 30%. The selected shared-query method reuses existing load and MMA functions. Early copies and register-held queries did not show a consistent advantage. Eligibility follows hardware capacity and list size alone.

## Reproduce the integrated sources

In a fresh checkout of #2437 at the exact commit above, apply the following patches in order. The first is a code-only snapshot of the other branches for these tests. It uses the K8V4 16-row, eight-warp variant with one active query warp and seven staging warps. A later 32-row variant is outside this comparison. The second applies this change over that snapshot with the K8V4 overlap resolved. The two-patch procedure replaces applying the standalone PR diff.

~~~sh
tempdir=$(mktemp -d)
tar -xzf /path/to/evidence/kits/overlays.tgz -C "$tempdir"
git apply --index "$tempdir/overlays.patch"
git write-tree
# 877841439fd6462c6e547931e69553bfc57a4ea6
git apply --index "$tempdir/pair-after-overlays.patch"
git write-tree
# 1bb936e70b987e0658c8739b32b1f5f432791a97
git diff --cached --check
~~~

All five combined prompt_launch.cu translation units compiled for sm_120a on Windows with CUDA 13.4.59. The added repository tests in tests/ops/softmax_attention/causal_cache.cpp passed C++ host syntax checking only. GPU tests are the included focused executables. They verify the public prompt functions and the overlay's internal launchers. Separate tests of K8V4 performance belong to its own branch.
