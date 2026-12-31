# IQ2_S fragment R8 GateUp, negative controls

These two experiments test whether the same eight-slot call should specialize in its CTA by the number of live assignments, or change its fragment loader. Neither warrants a production change. Retain the simpler paired reduction with a staged codebook as the candidate from the main study. The original kernel A is the timing control here. All results are microbenchmarks. They do not measure chat throughput.

Use Linux CUDA 12.8.93, Python 3.10+ and public GGUF range access. The archives ship checksummed sources, with no model weights or executables. Use 86 for RTX 3090, 89 for RTX 4090, 120a for RTX 5080.

~~~sh
python3 verify.py > regenerated.csv
cmp cells.csv regenerated.csv
sm=89
for kit in live2 warp
do
  mkdir "$kit"
  tar xzf "$kit.tgz" -C "$kit"
  (cd "$kit" && bash run.sh "$sm" 7 17283 >run.csv 2>test.log)
done
~~~

Both archives fetch block 24 of unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XS at e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda. The two expert tensors are IQ2_S, with 256 experts, hidden width 2048 and intermediate width 512. The fragment permutation follows the converter. Activations and routes are synthetic. Each token uses 8 different experts. Scatter draws from all 256, skew48 from 48 and repeat from the same 8. In timed runs, consecutive graph nodes read disjoint sets of expert weights when the bank allows, with the same job lengths. The repeated-expert case concentrates assignments and does not imply a resident bank. Each cell has seven pairs of alternating ABBA/BAAB event timings. Medians report microseconds per launch. Speedup is the median of paired A/candidate ratios. P10 and P90 are interpolated sample percentiles. Each test checks the red zones and all output bytes against A. A separate CPU loop checks six sample rows of each slot within a BF16 tolerance. Check mode also tests sparse expert IDs, relocated planes, bias/interleaved rows, activation choices and a delayed PDL plan producer on SM120a. Timed runs use direct weights, dense physical IDs and no producer.

## Live job length

On the scatter seed, the T5/6/8 job counts were 38/45/59. Of these, 36/42/54 held one token. All others held two. The original kernel reserves room for four staged activation rows but copies only live rows. It retains a runtime-indexed accumulator tail up to eight slots. Could short jobs avoid the eight-slot kernel footprint?

* D uses two staged activation rows and a register tail. F also pairs the reduction across the same row warp. H uses one staged row with pairing. These are shared controls in both studies.
* L and M keep the original capacity and shared allocation while handling count-one jobs (L) or count-one and count-two jobs (M) through narrow inlined bodies. N and O bypass activation staging on the short branch. P, Q and R apply the same split logic to F, with direct activation on the short branch only in R. S reads all activation columns directly without a width split.
* Live job counts are read only after the plan dependency and total-job check. A one-row staging helper for T1 usually assumes token zero. This assumption fails when the row belongs to one expert of a wider call. The study adds a Packed template flag so single-row jobs read packed_token even when the row count is one. The prototype lacking this correction was excluded before timing this experiment.

The strongest short split R gave the following geometric means of cell speedups across T5/6/8 and T12/16/24/32 respectively. On the 4090 the wider scatter slice is effectively flat. These candidates do not justify another set of inlined kernel bodies given the simpler alternative in the main study.

| GPU | Scatter short | Scatter longer | Skew short | Skew longer |
|---|---:|---:|---:|---:|
| RTX 3090 | 1.1487 | 1.1479 | 1.1981 | 1.2102 |
| RTX 4090 | 1.0215 | 0.9945 | 1.0489 | 1.1097 |
| RTX 5080 | 1.0793 | 1.0404 | 1.1018 | 1.1257 |

## Cooperative fragment loads

U replaces four sparse halfword loads with two word loads and one lane exchange. V uses one uint2 and two lane exchanges. W/X repeat these changes over F, Y/Z over H. Groups of four active lanes own one 32-byte stripe. A full IQ2_S superblock contains eight contiguous active lanes. The exchange mask is exactly the active quad. The harness requires aligned direct and relocated planes and 32 lanes per row. Four additional synthetic tests cover 1792, 2304, 2560 and 2816 input channels with 131 output rows, so the final wave has 24, 8, 16 or 24 active lanes, and the final CTA has one idle row warp.

The gather path was slower even though its load instructions were wider. The following ratios are for scatter T5/6/8. None of the combinations justified further work on this loader.

| GPU | A/U speedup | A/V speedup |
|---|---:|---:|
| RTX 3090 | 0.8594 | 0.8333 |
| RTX 4090 | 0.8883 | 0.8753 |
| RTX 5080 | 0.8109 | 0.8005 |

The complete data include hot and adverse cases. Each GPU passed 616 byte comparisons on the real live2 check, 504 on the real warp check and another 864 on synthetic partial-wave shapes, plus byte comparisons on each timed regime. No untested path is recommended for deployment.
