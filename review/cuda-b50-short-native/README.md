# Short causal prompt experiments for #2410

These two kits recompile the final BF16 and FP8 tests using -rdc=false for every arm, matching ninferno_ops_non_rdc in src/ops/softmax_attention/sources.cmake. Compared with the archived proofb and proof8, only build.sh and files.sha256 changed. They reuse the 16-row K8V4 snapshot from the original overlays archive.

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
tar xzf kits/fullb.tgz -C bf16
tar xzf kits/full8.tgz -C fp8
(cd bf16 && bash run.sh 89 9 62047 >run.csv 2>test.log)
(cd fp8 && bash run.sh 89 9 62043 >run.csv 2>test.log)
~~~

The packets start from #2437 at 6a3f5211afb4ed2c7f1b57866138cbff82d4e831. The BF16 cache holds BF16 keys and FP16 values. The FP8 cache holds row-scaled E4M3 keys and values. The harness generates deterministic finite BF16 queries and cache rows and shuffles the page mapping. It supplies a small arena and current-device glue. Here the visible capacity is exactly the prefix plus the call width. A larger declared capacity in a session can change the block count and the admission decision. No KV append, host batching, model execution or end-to-end throughput is measured.

### Final kits

| Kit | Arm | Definition |
| --- | --- | --- |
| fullb | A | Original #2437 BF16 schedule and kernel |
| fullb | B | Public bf16_kv_prompt with this patch |
| fullb | C | Original BF16 whole codec on forced 32-row CTAs |
| fullb | D | Final BF16 specialization alongside the other branches' hooks |
| full8 | A | Original #2437 FP8 schedule and kernel |
| full8 | B | Public fp8_kv_prompt with this patch |
| full8 | C | #2437 plus the SM120 conversion from #2434, Ampere conversion and K8V4 workers |
| full8 | D | C with this patch integrated |
| full8 | E | C with ordinary 32-row CTAs forced on parallel launches |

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
- fullb checks A against B, C and D on all calls. full8 checks A against B, C and D on all calls and against E on timed ones. The seeds are identical to the earlier RDC confirmation.
